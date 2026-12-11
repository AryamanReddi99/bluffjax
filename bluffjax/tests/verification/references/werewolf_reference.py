"""Plain-Python reference implementation of the Werewolf environment in rules.md.

Written for line-by-line review against rules.md, not for speed. No JAX, and no
hidden randomness: everything rules.md draws at random is either passed to
`reset_from_deal` (the deal, the first speaker, the werewolf order) or goes
through a `chooser` callable (tie-breaks).

Conventions
-----------
* Role ids follow the observation's role one-hot order (rules.md, Observation 1):
  VILLAGER = 0, WEREWOLF = 1, DOCTOR = 2, SEER = 3.
* Team ids for `winner_team`: TEAM_HUMANS = 0 (villager team: villagers, doctor,
  seer), TEAM_WEREWOLVES = 1, and NO_WINNER = -1 while the game runs.
* Player indices inside this class are absolute seats 0..n-1. Actions and
  observations use relative indices: relative j from player p is absolute
  (p + j) % n.
* `rewards` returned by `step` are indexed by absolute seat.

Chooser
-------
`chooser(kind, options) -> int` returns one element of `options`. It is called
only when there is a real tie (len(options) >= 2); `options` are absolute seat
indices sorted ascending. Kinds:
* "attack_tiebreak": werewolf picks tied for most picks at night resolution.
* "vote_tiebreak":   players tied for most votes at vote resolution.
"""

import numpy as np

VILLAGER, WEREWOLF, DOCTOR, SEER = 0, 1, 2, 3
NUM_ROLES = 4

PHASE_NIGHT, PHASE_CLAIM, PHASE_ACCUSE_1, PHASE_ACCUSE_2, PHASE_VOTE = 0, 1, 2, 3, 4
NUM_PHASES = 5
DAY_PHASES = (PHASE_CLAIM, PHASE_ACCUSE_1, PHASE_ACCUSE_2, PHASE_VOTE)

TEAM_HUMANS, TEAM_WEREWOLVES, NO_WINNER = 0, 1, -1

WIN_REWARD = 10.0
LOSE_REWARD = -10.0

# Claim kinds stored per claimer: (kind, absolute target or None).
CLAIM_DOCTOR = "doctor"
CLAIM_SEER_WOLF = "seer_wolf"          # "I am the seer and target is a werewolf"
CLAIM_SEER_NOT_WOLF = "seer_not_wolf"  # "I am the seer and target is not a werewolf"


class WerewolfReference:
    def __init__(self, num_agents=8, num_werewolves=2, chooser=None):
        n, k = num_agents, num_werewolves
        # rules.md: needs num_werewolves >= 1 and 2 * num_werewolves < num_agents.
        if k < 1 or 2 * k >= n:
            raise ValueError("need num_werewolves >= 1 and 2 * num_werewolves < num_agents")
        self.n = n
        self.num_werewolves = k
        self.num_villagers = n - 2 - k
        self.chooser = chooser

        self.action_dim = 3 * n + 2
        self.obs_dim = 9 + 6 * n + 5 * n * n
        self.horizon = (n - 2) * (2 * n + k + 8)

        # Action layout (rules.md, Actions).
        self.A_CLAIM_WOLF = n          # n + j
        self.A_CLAIM_NOT_WOLF = 2 * n  # 2n + j
        self.A_CLAIM_DOCTOR = 3 * n
        self.A_NOOP = 3 * n + 1

        self.roles = None

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, roles, start_info):
        """roles: length-n role ids. start_info: dict with
        "first_speaker": absolute seat drawn as the first day's (nominal) first speaker;
        "werewolf_order": the werewolves' absolute seats in their night order.
        """
        n = self.n
        roles = [int(r) for r in roles]
        if len(roles) != n:
            raise ValueError("roles must have length num_agents")
        if (roles.count(WEREWOLF) != self.num_werewolves or roles.count(DOCTOR) != 1
                or roles.count(SEER) != 1 or roles.count(VILLAGER) != self.num_villagers):
            raise ValueError("roles do not match the configuration")
        wolf_order = [int(w) for w in start_info["werewolf_order"]]
        if sorted(wolf_order) != [p for p in range(n) if roles[p] == WEREWOLF]:
            raise ValueError("werewolf_order must be an ordering of the werewolves")
        first_speaker = int(start_info["first_speaker"])
        if not 0 <= first_speaker < n:
            raise ValueError("first_speaker out of range")

        self.roles = roles
        self.alive = [True] * n
        self.night_order = [roles.index(DOCTOR), roles.index(SEER)] + wolf_order
        self.drawn_first_speaker = first_speaker
        self.day_first_speaker = None  # actual first speaker of the latest day
        self.day_count = 0

        self.seer_results = [0] * n            # +1 werewolf, -1 human, 0 unchecked
        self.claims = [None] * n               # latest claim per claimer
        self.accusations = np.zeros((2, n, n), dtype=np.int64)  # [round, accuser, accused]
        self.last_votes = np.zeros((n, n), dtype=np.int64)      # [voter, voted]

        self.done = False
        self.winner_team = NO_WINNER
        self.num_steps = 0

        self._start_night()

    # ------------------------------------------------------------- helpers

    def _abs(self, player, j):
        """Absolute seat of the player j seats after `player`."""
        return (player + j) % self.n

    def _rel(self, observer, target):
        """Relative index of absolute seat `target` as seen from `observer`."""
        return (target - observer) % self.n

    def _is_human(self, p):
        return self.roles[p] != WEREWOLF

    def _living_wolves(self):
        return sum(1 for p in range(self.n) if self.alive[p] and self.roles[p] == WEREWOLF)

    def _living_humans(self):
        return sum(1 for p in range(self.n) if self.alive[p] and self._is_human(p))

    def _choose(self, kind, options, chooser):
        options = sorted(options)
        if len(options) == 1:
            return options[0]
        ch = chooser if chooser is not None else self.chooser
        if ch is None:
            raise RuntimeError(f"a tie ({kind}) needs a chooser")
        choice = int(ch(kind, list(options)))
        if choice not in options:
            raise ValueError(f"chooser returned {choice}, not one of {options}")
        return choice

    # ------------------------------------------------------------- phases

    def _start_night(self):
        self.phase = PHASE_NIGHT
        self.turn_order = [p for p in self.night_order if self.alive[p]]
        self.turn_pos = 0
        self.night_protect = None   # absolute seat the doctor protects
        self.night_attacks = []     # absolute seats the werewolves picked

    def _start_day(self):
        n = self.n
        if self.day_first_speaker is None:
            search_from = self.drawn_first_speaker
        else:
            search_from = (self.day_first_speaker + 1) % n
        first = None
        for d in range(n):
            p = (search_from + d) % n
            if self.alive[p]:
                first = p
                break
        self.day_first_speaker = first
        self.day_count += 1
        self.day_order = [(first + d) % n for d in range(n) if self.alive[(first + d) % n]]
        self.accusations[:] = 0  # cleared at the start of each day
        self.current_votes = {}  # voter -> voted, of the vote in progress
        self._start_day_phase(PHASE_CLAIM)

    def _start_day_phase(self, phase):
        self.phase = phase
        self.turn_order = list(self.day_order)
        self.turn_pos = 0

    def _check_winner(self):
        """rules.md, Winning: humans win if no werewolf alive; werewolves win if the
        living werewolves are at least as many as the living humans."""
        if self._living_wolves() == 0:
            return TEAM_HUMANS
        if self._living_wolves() >= self._living_humans():
            return TEAM_WEREWOLVES
        return NO_WINNER

    def _finish(self, winner):
        self.done = True
        self.winner_team = winner
        rewards = np.zeros(self.n, dtype=np.float32)
        for p in range(self.n):
            on_winning_team = (self.roles[p] == WEREWOLF) == (winner == TEAM_WEREWOLVES)
            rewards[p] = WIN_REWARD if on_winning_team else LOSE_REWARD
        return rewards

    # ------------------------------------------------------------- queries

    @property
    def absorbing(self):
        """Once the game is over the state is absorbing: steps change nothing and give 0."""
        return self.done

    def current_player(self):
        """Absolute seat of the player to act, or -1 once the game is over."""
        if self.done:
            return -1
        return self.turn_order[self.turn_pos]

    def legal_actions(self):
        n = self.n
        legal = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return legal
        p = self.current_player()
        others_alive = [j for j in range(1, n) if self.alive[self._abs(p, j)]]

        if self.phase == PHASE_NIGHT:
            role = self.roles[p]
            if role == DOCTOR:
                # any living player, itself included
                for j in range(n):
                    if self.alive[self._abs(p, j)]:
                        legal[j] = True
            elif role == SEER:
                for j in others_alive:
                    legal[j] = True
            elif role == WEREWOLF:
                # any living human
                for j in others_alive:
                    if self._is_human(self._abs(p, j)):
                        legal[j] = True
            else:
                raise AssertionError("villagers never act at night")
        elif self.phase == PHASE_CLAIM:
            for j in others_alive:
                legal[self.A_CLAIM_WOLF + j] = True
                legal[self.A_CLAIM_NOT_WOLF + j] = True
            legal[self.A_CLAIM_DOCTOR] = True
            legal[self.A_NOOP] = True
        elif self.phase in (PHASE_ACCUSE_1, PHASE_ACCUSE_2):
            for j in others_alive:
                legal[j] = True
            legal[self.A_NOOP] = True
        elif self.phase == PHASE_VOTE:
            for j in others_alive:
                legal[j] = True
        return legal

    def observation(self, observer=None):
        """float32 observation of `observer` (default: the player to act), per rules.md."""
        n = self.n
        if observer is None:
            if self.done:
                raise RuntimeError("game over: pass an observer explicitly")
            observer = self.current_player()
        o = observer

        def rel_to_abs(j):
            return self._abs(o, j)

        # 1. own role one-hot (4)
        role = np.zeros(NUM_ROLES, dtype=np.float32)
        role[self.roles[o]] = 1.0
        # 2. phase one-hot (5)
        phase = np.zeros(NUM_PHASES, dtype=np.float32)
        phase[self.phase] = 1.0
        # 3. living players (n)
        living = np.array([1.0 if self.alive[rel_to_abs(j)] else 0.0 for j in range(n)],
                          dtype=np.float32)
        # 4. werewolf teammates (n): the other werewolves (dead or alive), if o is a werewolf
        mates = np.zeros(n, dtype=np.float32)
        if self.roles[o] == WEREWOLF:
            for j in range(1, n):
                if self.roles[rel_to_abs(j)] == WEREWOLF:
                    mates[j] = 1.0
        # 5. seer results (n x 3, per player one-hot of [-1, 0, +1]), if o is the seer
        seer = np.zeros((n, 3), dtype=np.float32)
        if self.roles[o] == SEER:
            for j in range(n):
                seer[j, self.seer_results[rel_to_abs(j)] + 1] = 1.0
        # 6. latest claims (n x (2n + 1)) per claimer:
        #    [doctor claim, "t is a werewolf" one-hot (n), "t is not a werewolf" one-hot (n)]
        claims = np.zeros((n, 2 * n + 1), dtype=np.float32)
        for j in range(n):
            c = self.claims[rel_to_abs(j)]
            if c is None:
                continue
            kind, target = c
            if kind == CLAIM_DOCTOR:
                claims[j, 0] = 1.0
            elif kind == CLAIM_SEER_WOLF:
                claims[j, 1 + self._rel(o, target)] = 1.0
            elif kind == CLAIM_SEER_NOT_WOLF:
                claims[j, 1 + n + self._rel(o, target)] = 1.0
        # 7. accusations (2 x n x n) [round, accuser, accused]
        acc = np.zeros((2, n, n), dtype=np.float32)
        for r in range(2):
            for ja in range(n):
                for jb in range(n):
                    acc[r, ja, jb] = self.accusations[r, rel_to_abs(ja), rel_to_abs(jb)]
        # 8. last votes (n x n) [voter, voted]
        votes = np.zeros((n, n), dtype=np.float32)
        for ja in range(n):
            for jb in range(n):
                votes[ja, jb] = self.last_votes[rel_to_abs(ja), rel_to_abs(jb)]

        obs = np.concatenate([role, phase, living, mates, seer.ravel(), claims.ravel(),
                              acc.ravel(), votes.ravel()]).astype(np.float32)
        assert obs.shape == (self.obs_dim,)
        return obs

    # ------------------------------------------------------------- step

    def step(self, action, chooser=None):
        """Apply `action` (relative layout) for the player to act. Returns float32
        rewards indexed by absolute seat."""
        rewards = np.zeros(self.n, dtype=np.float32)
        if self.done:
            return rewards  # absorbing
        action = int(action)
        if not (0 <= action < self.action_dim) or not self.legal_actions()[action]:
            raise ValueError(f"illegal action {action} in phase {self.phase}")
        p = self.current_player()
        self.num_steps += 1

        if self.phase == PHASE_NIGHT:
            target = self._abs(p, action)
            role = self.roles[p]
            if role == DOCTOR:
                self.night_protect = target
            elif role == SEER:
                self.seer_results[target] = 1 if self.roles[target] == WEREWOLF else -1
            elif role == WEREWOLF:
                self.night_attacks.append(target)
            self.turn_pos += 1
            if self.turn_pos == len(self.turn_order):
                return self._resolve_night(chooser)
            return rewards

        if self.phase == PHASE_CLAIM:
            if self.A_CLAIM_WOLF <= action < self.A_CLAIM_WOLF + self.n:
                self.claims[p] = (CLAIM_SEER_WOLF, self._abs(p, action - self.A_CLAIM_WOLF))
            elif self.A_CLAIM_NOT_WOLF <= action < self.A_CLAIM_NOT_WOLF + self.n:
                self.claims[p] = (CLAIM_SEER_NOT_WOLF,
                                  self._abs(p, action - self.A_CLAIM_NOT_WOLF))
            elif action == self.A_CLAIM_DOCTOR:
                self.claims[p] = (CLAIM_DOCTOR, None)
            # A_NOOP: keep the previous claim
            self._advance_day(PHASE_ACCUSE_1)
            return rewards

        if self.phase in (PHASE_ACCUSE_1, PHASE_ACCUSE_2):
            if action != self.A_NOOP:
                r = 0 if self.phase == PHASE_ACCUSE_1 else 1
                self.accusations[r, p, self._abs(p, action)] = 1
            self._advance_day(PHASE_ACCUSE_2 if self.phase == PHASE_ACCUSE_1 else PHASE_VOTE)
            return rewards

        if self.phase == PHASE_VOTE:
            self.current_votes[p] = self._abs(p, action)
            self.turn_pos += 1
            if self.turn_pos == len(self.turn_order):
                return self._resolve_vote(chooser)
            return rewards

        raise AssertionError("unknown phase")

    def _advance_day(self, next_phase):
        self.turn_pos += 1
        if self.turn_pos == len(self.turn_order):
            self._start_day_phase(next_phase)

    def _resolve_night(self, chooser):
        counts = {}
        for t in self.night_attacks:
            counts[t] = counts.get(t, 0) + 1
        top = max(counts.values())
        victim = self._choose("attack_tiebreak", [t for t, c in counts.items() if c == top],
                              chooser)
        self.last_victim = victim
        self.last_saved = (victim == self.night_protect)
        if not self.last_saved:
            self.alive[victim] = False
        winner = self._check_winner()
        if winner != NO_WINNER:
            return self._finish(winner)
        self._start_day()
        return np.zeros(self.n, dtype=np.float32)

    def _resolve_vote(self, chooser):
        n = self.n
        counts = {}
        for voted in self.current_votes.values():
            counts[voted] = counts.get(voted, 0) + 1
        top = max(counts.values())
        eliminated = self._choose("vote_tiebreak", [t for t, c in counts.items() if c == top],
                                  chooser)
        self.alive[eliminated] = False
        self.last_eliminated = eliminated
        # The day's votes become public once the vote is over.
        self.last_votes = np.zeros((n, n), dtype=np.int64)
        for voter, voted in self.current_votes.items():
            self.last_votes[voter, voted] = 1
        self.current_votes = {}
        winner = self._check_winner()
        if winner != NO_WINNER:
            return self._finish(winner)
        self._start_night()
        return np.zeros(n, dtype=np.float32)
