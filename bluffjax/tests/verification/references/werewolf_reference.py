"""Plain-Python reference implementation of the Werewolf environment in rules.md.

Written from rules.md ("Environment Rules") alone, for line-by-line review
against it, not for speed. No JAX, and no hidden randomness: everything
rules.md draws at random is either passed to `reset_from_deal` (the deal and
the seat drawn at reset) or goes through a `chooser` callable (kill ties and
vote ties).

Conventions
-----------
* Role ids (rules.md, "Players and roles"): VILLAGER = 0, WEREWOLF = 1, SEER = 2.
* Phase ids (rules.md, "Phases"): PHASE_NIGHT = 0, PHASE_CLAIM = 1, PHASE_VOTE = 2.
* Team ids for `winner_team`: TEAM_HUMANS = 0 (villagers and the seer),
  TEAM_WEREWOLVES = 1, and NO_WINNER = -1 while the game runs.
* Player indices inside this class are absolute seats 0..n-1. Actions and
  observations use relative indices: relative j from player p is absolute
  (p + j) % n.
* `rewards` returned by `step` are indexed by absolute seat.

Chooser
-------
`chooser(kind, options) -> int` returns one element of `options`. It is called
only when there is a real tie (len(options) >= 2); `options` are absolute seat
indices sorted ascending. The kinds:
* "kill_tiebreak": players tied for most often named by the living werewolves
  at night resolution.
* "vote_tiebreak": players tied for most votes at vote resolution.

Choices rules.md does not make (see the class and method comments)
------------------------------------------------------------------
* Once the game is over, `phase` and `day` keep the values they had on the
  step that ended it, `current_player()` is -1 and `observation()` needs an
  explicit observer. The kill names of the night of that day index (all of
  them, the last werewolf's included, if a night ended the game) stay in the
  pack field.
* The pack field is laid out as the `n` "other werewolves" entries followed by
  the `n` "kill names" entries; a kill-names entry is a plain count.
"""

from typing import Callable

import numpy as np

VILLAGER, WEREWOLF, SEER = 0, 1, 2
NUM_ROLES = 3

PHASE_NIGHT, PHASE_CLAIM, PHASE_VOTE = 0, 1, 2
NUM_PHASES = 3

TEAM_HUMANS, TEAM_WEREWOLVES, NO_WINNER = 0, 1, -1

WIN_REWARD = 10.0
LOSE_REWARD = -10.0

# Seer results, per absolute seat.
UNCHECKED, CHECKED_NOT_WOLF, CHECKED_WOLF = 0, 1, 2

Chooser = Callable[[str, list[int]], int]


def episode_length(num_werewolves: int, num_humans: int) -> tuple[int, int, int]:
    """(num_days, num_nights, horizon) = L(W, H) of rules.md, Episode length, for
    `W` living werewolves and `H` living humans at the start of a night:

        L(W, H): steps = 1 + W; H = H - 1
                 if W >= H: return (days 0, nights 1, steps)
                 steps = steps + 1 + W + (W + H)
                 continue with L(W - 1, H) if W - 1 > 0,
                           and L(W, H - 1) if W < H - 1
                 return (1 + max days, 1 + max nights, steps + max steps)
                 (each maximum over the continuations, 0 if there is none)
    """
    w = num_werewolves
    # The night: the seer's turn and one turn per werewolf; it kills one human.
    steps = 1 + w
    h = num_humans - 1
    if w >= h:
        return 0, 1, steps
    # The day: the seer's claim turn, one claim turn per werewolf and one vote
    # per living player.
    steps += 1 + w + (w + h)
    continuations: list[tuple[int, int, int]] = []
    if w - 1 > 0:
        continuations.append(episode_length(w - 1, h))  # a werewolf was voted out
    if w < h - 1:
        continuations.append(episode_length(w, h - 1))  # a human was voted out
    max_days = max((c[0] for c in continuations), default=0)
    max_nights = max((c[1] for c in continuations), default=0)
    max_steps = max((c[2] for c in continuations), default=0)
    return 1 + max_days, 1 + max_nights, steps + max_steps


class WerewolfReference:
    def __init__(
        self,
        num_agents: int = 6,
        num_werewolves: int = 1,
        visible_votes: bool = False,
        reveal_roles: bool = False,
        chooser: Chooser | None = None,
    ) -> None:
        n = num_agents
        # rules.md, Players and roles: "A configuration needs num_werewolves >= 1
        # and num_agents >= 2 * num_werewolves + 2; otherwise the constructor
        # raises."
        if num_werewolves < 1:
            raise ValueError("need num_werewolves >= 1")
        if n < 2 * num_werewolves + 2:
            raise ValueError("need num_agents >= 2 * num_werewolves + 2")
        self.n = n
        self.num_werewolves = num_werewolves
        self.visible_votes = visible_votes
        self.reveal_roles = reveal_roles
        self.chooser = chooser

        # rules.md, Actions: m = num_agents - 1 other players, num_actions = 3m + 1.
        m = n - 1
        self.m = m
        self.action_dim = 3 * m + 1
        self.A_TARGET = 0            # 0 .. m-1:   target the player j + 1 seats on
        self.A_REPORT_WOLF = m       # m .. 2m-1:  report "player j + 1 seats on is a werewolf"
        self.A_REPORT_NOT_WOLF = 2 * m  # 2m .. 3m-1: report "... is not a werewolf"
        self.A_SILENT = 3 * m        # 3m: stay silent

        # rules.md, Episode length: "(num_days, num_nights, horizon) =
        # L(num_werewolves, num_agents - num_werewolves)".
        self.num_days, self.num_nights, self.horizon = episode_length(
            num_werewolves, n - num_werewolves
        )

        # rules.md, Observation: obs_dim = 6 + num_nights
        #   + n (num_days + num_nights - 1) + R + 2n + P + 2 n^2 num_days
        #   + n num_days + n^2 B, with R = 3n if reveal_roles and 0 otherwise,
        #   P = 2n if num_werewolves >= 2 and 0 otherwise, and B = num_days with
        #   visible votes and num_nights - 1 without.
        self.reveal_dim = NUM_ROLES * n if reveal_roles else 0
        self.pack_dim = 2 * n if num_werewolves >= 2 else 0
        self.num_ballot_days = self.num_days if visible_votes else self.num_nights - 1
        self.obs_dim = (
            NUM_ROLES
            + NUM_PHASES
            + self.num_nights
            + n * (self.num_days + self.num_nights - 1)
            + self.reveal_dim
            + 2 * n
            + self.pack_dim
            + 2 * n * n * self.num_days
            + n * self.num_days
            + n * n * self.num_ballot_days
        )

        self.roles: list[int] = []
        self.alive: list[bool] = []
        self.phase = PHASE_NIGHT
        self.day = 0
        self.done = False
        self.absorbing = False
        self.winner_team = NO_WINNER

    # ------------------------------------------------------------------ reset

    def reset_from_deal(self, roles: list[int], first_seat: int) -> None:
        """roles[i]: role id of absolute seat i. first_seat: the seat drawn at reset
        (rules.md, Turn order: "At reset a seat is drawn uniformly at random. It
        is the reference seat of night 0")."""
        n = self.n
        roles = [int(r) for r in roles]
        if len(roles) != n:
            raise ValueError("roles must have length num_agents")
        # rules.md: "exactly num_werewolves werewolves, 1 seer and
        # num_agents - num_werewolves - 1 villagers".
        if (
            roles.count(WEREWOLF) != self.num_werewolves
            or roles.count(SEER) != 1
            or roles.count(VILLAGER) != n - self.num_werewolves - 1
        ):
            raise ValueError(
                "roles must be num_werewolves werewolves, 1 seer and "
                "num_agents - num_werewolves - 1 villagers"
            )
        first_seat = int(first_seat)
        if not 0 <= first_seat < n:
            raise ValueError("first_seat out of range")

        self.roles = roles
        self.alive = [True] * n
        self.seer_seat = roles.index(SEER)
        # All werewolf seats, ascending. `wolf_seat` is the lowest of them (the
        # werewolf, with one werewolf).
        self.wolf_seats = [p for p in range(n) if roles[p] == WEREWOLF]
        self.wolf_seat = self.wolf_seats[0]
        self.drawn_first_seat = first_seat

        self.day = 0
        self.done = False
        self.absorbing = False
        self.winner_team = NO_WINNER
        self.num_steps = 0

        # The record of the game (absolute seats; -1 / None = "did not happen").
        self.killed_in_night = [-1] * n      # night index in which the seat was killed
        self.voted_out_on_day = [-1] * n     # day index on which the seat was voted out
        self.seer_results = [UNCHECKED] * n  # the seer's result for each seat
        # claims[d][claimer] = None (no report on day d) or (says_wolf, named seat)
        self.claims: list[list[tuple[bool, int] | None]] = [
            [None] * n for _ in range(self.num_days)
        ]
        # first_speakers[d] = first speaker of day d, or -1 if day d has not begun
        self.first_speakers = [-1] * self.num_days
        # ballots[d] = {voter: voted} of day d's completed vote, or None if not over
        self.ballots: list[dict[int, int] | None] = [None] * self.num_days
        # ballots of the vote in progress
        self.current_votes: dict[int, int] = {}
        # kill_names = {werewolf: named seat} of the night of the current day index
        self.kill_names: dict[int, int] = {}

        self._start_night()

    # ------------------------------------------------------------- helpers

    def _abs(self, player: int, j: int) -> int:
        """Absolute seat of the player j seats after `player`."""
        return (player + j) % self.n

    def _rel(self, observer: int, target: int) -> int:
        """Relative index of absolute seat `target` as seen from `observer`."""
        return (target - observer) % self.n

    def _first_living_at_or_after(self, seat: int) -> int:
        """First living player in seat order from `seat` (itself included)."""
        for k in range(self.n):
            p = (seat + k) % self.n
            if self.alive[p]:
                return p
        raise AssertionError("nobody is alive")

    def _living_from(self, first: int) -> list[int]:
        """All living players in seat order from seat `first` (itself included):
        "s, s + 1, ... going round the table in increasing index with
        wrap-around" (rules.md, Turn order)."""
        return [
            (first + k) % self.n for k in range(self.n) if self.alive[(first + k) % self.n]
        ]

    def _living_humans(self) -> int:
        return sum(1 for p in range(self.n) if self.alive[p] and self.roles[p] != WEREWOLF)

    def _living_werewolves(self) -> int:
        return sum(1 for p in range(self.n) if self.alive[p] and self.roles[p] == WEREWOLF)

    def _seer_can_check(self) -> list[int]:
        """rules.md, Seer (night): "any other living player it has not checked yet"."""
        return [
            p
            for p in range(self.n)
            if p != self.seer_seat and self.alive[p] and self.seer_results[p] == UNCHECKED
        ]

    def _choose(self, kind: str, options: list[int], chooser: Chooser | None) -> int:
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

    def _start_night(self) -> None:
        """rules.md, Phases: at night "the seer (if it is alive and has somebody to
        check), then every living werewolf, once, in seat order from the night's
        reference seat"."""
        self.phase = PHASE_NIGHT
        if self.day == 0:
            # "At reset a seat is drawn uniformly at random. It is the reference
            # seat of night 0"
            self.reference_seat = self.drawn_first_seat
        else:
            # "the reference seat of each later night is the seat after the
            # previous day's first speaker (the player who spoke first that day,
            # whether or not it is still alive)"
            self.reference_seat = (self.first_speakers[self.day - 1] + 1) % self.n

        self.turn_order = []
        if self.alive[self.seer_seat] and len(self._seer_can_check()) > 0:
            self.turn_order.append(self.seer_seat)
        living_wolves = [
            p for p in self._living_from(self.reference_seat) if self.roles[p] == WEREWOLF
        ]
        assert len(living_wolves) > 0  # the game is over once no werewolf is alive
        self.turn_order.extend(living_wolves)
        self.turn_pos = 0
        # The names of earlier nights are not shown (rules.md, Observation, the pack).
        self.kill_names = {}

    def _start_day(self) -> None:
        """rules.md, Turn order: "The first speaker of a day is the first living
        player in seat order from the reference seat of the night before it (the
        reference seat itself included), found when the day starts, i.e. after
        the night's kill.\""""
        d = self.day
        assert d < self.num_days  # rules.md, Episode length
        first = self._first_living_at_or_after(self.reference_seat)
        self.first_speakers[d] = first
        self.day_order = self._living_from(first)

        # Claim turns: "the living seer and the living werewolves in the order in
        # which they sit from the day's first speaker (the first speaker itself
        # included)".
        self.phase = PHASE_CLAIM
        self.turn_order = [p for p in self.day_order if self.roles[p] in (SEER, WEREWOLF)]
        self.turn_pos = 0

    def _start_vote(self) -> None:
        """"The vote turns go round all living players from the day's first speaker.\""""
        self.phase = PHASE_VOTE
        self.turn_order = list(self.day_order)
        self.turn_pos = 0
        self.current_votes = {}

    def _check_winner(self) -> int:
        """rules.md, Winning: "the humans win if no werewolf is alive; the
        werewolves win if the living werewolves are at least as many as the
        living humans"."""
        if self._living_werewolves() == 0:
            return TEAM_HUMANS
        if self._living_werewolves() >= self._living_humans():
            return TEAM_WEREWOLVES
        return NO_WINNER

    def _finish(self, winner: int) -> np.ndarray:
        """"every player of the winning team gets +10 and every player of the losing
        team -10 on that step, alive or not"."""
        self.done = True
        self.absorbing = True
        self.winner_team = winner
        rewards = np.zeros(self.n, dtype=np.float32)
        for p in range(self.n):
            team = TEAM_WEREWOLVES if self.roles[p] == WEREWOLF else TEAM_HUMANS
            rewards[p] = WIN_REWARD if team == winner else LOSE_REWARD
        return rewards

    # ------------------------------------------------------------- queries

    def current_player(self) -> int:
        """Absolute seat of the player to act, or -1 once the game is over."""
        if self.done:
            return -1
        return self.turn_order[self.turn_pos]

    def legal_actions(self) -> np.ndarray:
        """bool (action_dim,): the legal actions of the player to act; none once the
        game is over (rules.md, get_avail_actions)."""
        legal = np.zeros(self.action_dim, dtype=bool)
        if self.done:
            return legal
        p = self.current_player()
        role = self.roles[p]

        # Action offset j = 0 .. m-1 names the player j + 1 seats after p.
        for j in range(self.m):
            target = self._abs(p, j + 1)

            if self.phase == PHASE_NIGHT:
                if role == SEER:
                    # any other living player it has not checked yet
                    if self.alive[target] and self.seer_results[target] == UNCHECKED:
                        legal[self.A_TARGET + j] = True
                elif role == WEREWOLF:
                    # any living human (a living player that is not a werewolf)
                    if self.alive[target] and self.roles[target] != WEREWOLF:
                        legal[self.A_TARGET + j] = True
                else:
                    raise AssertionError("villagers never act at night")

            elif self.phase == PHASE_CLAIM:
                if role == SEER:
                    # for each player it has checked (living or dead), the report
                    # that matches its result
                    if self.seer_results[target] == CHECKED_WOLF:
                        legal[self.A_REPORT_WOLF + j] = True
                    elif self.seer_results[target] == CHECKED_NOT_WOLF:
                        legal[self.A_REPORT_NOT_WOLF + j] = True
                elif role == WEREWOLF:
                    # either report about any other player, living or dead,
                    # werewolf or human
                    legal[self.A_REPORT_WOLF + j] = True
                    legal[self.A_REPORT_NOT_WOLF + j] = True
                else:
                    raise AssertionError("villagers never act in the claim phase")

            elif self.phase == PHASE_VOTE:
                # any other living player (a werewolf may vote for a werewolf)
                if self.alive[target]:
                    legal[self.A_TARGET + j] = True

        if self.phase == PHASE_CLAIM:
            legal[self.A_SILENT] = True  # silence is always legal in the claim phase
        return legal

    def observation(self, observer: int | None = None) -> np.ndarray:
        """float32 (obs_dim,) observation of `observer` (default: the player to act),
        per rules.md, Observation. All players are relative to the observer."""
        n = self.n
        if observer is None:
            if self.done:
                raise ValueError("game over: there is no player to act, pass an observer")
            observer = self.current_player()
        o = observer

        # 1. Own role, one-hot (3): villager, werewolf, seer.
        role = np.zeros(NUM_ROLES, dtype=np.float32)
        role[self.roles[o]] = 1.0

        # 2. Phase, one-hot (3).
        phase = np.zeros(NUM_PHASES, dtype=np.float32)
        phase[self.phase] = 1.0

        # 3. Day index, one-hot (num_nights).
        day = np.zeros(self.num_nights, dtype=np.float32)
        day[self.day] = 1.0

        # 4. Deaths (n x (num_days + num_nights - 1)): per player, first num_days
        #    bits "killed in night d" for d = 0 .. num_days-1, then num_nights - 1
        #    bits "voted out on day d" for d = 0 .. num_nights-2.
        deaths = np.zeros((n, self.num_days + self.num_nights - 1), dtype=np.float32)
        for j in range(n):
            p = self._abs(o, j)
            d_kill = self.killed_in_night[p]
            if 0 <= d_kill < self.num_days:
                deaths[j, d_kill] = 1.0
            d_vote = self.voted_out_on_day[p]
            if 0 <= d_vote < self.num_nights - 1:
                deaths[j, self.num_days + d_vote] = 1.0

        # 5. Revealed roles, only if reveal_roles (n x 3; absent otherwise): per
        #    player the one-hot of its role if field 4 shows it as voted out,
        #    all zero otherwise.
        revealed = np.zeros((n, NUM_ROLES), dtype=np.float32)
        for j in range(n):
            p = self._abs(o, j)
            if 0 <= self.voted_out_on_day[p] < self.num_nights - 1:
                revealed[j, self.roles[p]] = 1.0
        if not self.reveal_roles:
            revealed = np.zeros((0, NUM_ROLES), dtype=np.float32)

        # 6. Seer results (n x 2): per player [checked and not a werewolf, checked
        #    and a werewolf]; all zero unless the observer is the seer.
        seer = np.zeros((n, 2), dtype=np.float32)
        if self.roles[o] == SEER:
            for j in range(n):
                result = self.seer_results[self._abs(o, j)]
                if result == CHECKED_NOT_WOLF:
                    seer[j, 0] = 1.0
                elif result == CHECKED_WOLF:
                    seer[j, 1] = 1.0

        # 7. The pack, only if num_werewolves >= 2 (2n; absent with one werewolf),
        #    all zero unless the observer is a werewolf:
        #    - other werewolves (n): 1 for every other werewolf, alive or dead
        #      (0 for the observer itself);
        #    - kill names (n): for each player, the number of werewolves that have
        #      named it in the night of the current day index (during the night
        #      the names given so far, during the day that follows all of them).
        other_wolves = np.zeros(n, dtype=np.float32)
        kill_names = np.zeros(n, dtype=np.float32)
        if self.roles[o] == WEREWOLF:
            for j in range(1, n):
                if self.roles[self._abs(o, j)] == WEREWOLF:
                    other_wolves[j] = 1.0
            for named in self.kill_names.values():
                kill_names[self._rel(o, named)] += 1.0
        if self.num_werewolves >= 2:
            pack = np.concatenate([other_wolves, kill_names])
        else:
            pack = np.zeros(0, dtype=np.float32)

        # 8. Claims (num_days x n x 2n): per day and claimer, [report "j is a
        #    werewolf" one-hot over the named player j (n), report "j is not a
        #    werewolf" one-hot over j (n)].
        claims = np.zeros((self.num_days, n, 2 * n), dtype=np.float32)
        for d in range(self.num_days):
            for j in range(n):
                report = self.claims[d][self._abs(o, j)]
                if report is None:
                    continue
                says_wolf, named = report
                if says_wolf:
                    claims[d, j, self._rel(o, named)] = 1.0
                else:
                    claims[d, j, n + self._rel(o, named)] = 1.0

        # 9. First speakers (num_days x n): per day, one-hot of its first speaker;
        #    all zero for a day that has not begun.
        speakers = np.zeros((self.num_days, n), dtype=np.float32)
        for d in range(self.num_days):
            if self.first_speakers[d] >= 0:
                speakers[d, self._rel(o, self.first_speakers[d])] = 1.0

        # 10. Ballots, per day and voter the one-hot of the player voted for:
        #    - visible_votes=False: (num_nights - 1) x n x n, days
        #      d = 0 .. num_nights-2; a day's ballots are all zero until its vote
        #      is over;
        #    - visible_votes=True: num_days x n x n, days d = 0 .. num_days-1;
        #      every ballot is shown from the step after it is cast, also those of
        #      the vote in progress.
        ballots = np.zeros((self.num_ballot_days, n, n), dtype=np.float32)
        for d in range(self.num_ballot_days):
            day_ballots = self.ballots[d]
            if day_ballots is None and self.visible_votes and d == self.day:
                # the vote in progress (empty before the first vote of the day)
                day_ballots = self.current_votes
            if day_ballots is None:
                continue
            for voter, voted in day_ballots.items():
                ballots[d, self._rel(o, voter), self._rel(o, voted)] = 1.0

        obs = np.concatenate(
            [
                role,
                phase,
                day,
                deaths.ravel(),
                revealed.ravel(),
                seer.ravel(),
                pack,
                claims.ravel(),
                speakers.ravel(),
                ballots.ravel(),
            ]
        ).astype(np.float32)
        assert obs.shape == (self.obs_dim,)
        return obs

    # ------------------------------------------------------------- step

    def step(self, action: int, chooser: Chooser | None = None) -> np.ndarray:
        """Apply `action` (relative layout) for the player to act. Returns float32
        rewards indexed by absolute seat. Raises ValueError on an illegal action or
        when the game is over."""
        if self.done:
            raise ValueError("the game is over")
        action = int(action)
        if not (0 <= action < self.action_dim) or not self.legal_actions()[action]:
            raise ValueError(f"illegal action {action} in phase {self.phase}")
        p = self.current_player()
        role = self.roles[p]
        m = self.m
        self.num_steps += 1
        rewards = np.zeros(self.n, dtype=np.float32)

        if self.phase == PHASE_NIGHT:
            target = self._abs(p, action - self.A_TARGET + 1)
            if role == SEER:
                # "The seer learns whether that player is a werewolf; its results
                # are kept for the whole game."
                if self.roles[target] == WEREWOLF:
                    self.seer_results[target] = CHECKED_WOLF
                else:
                    self.seer_results[target] = CHECKED_NOT_WOLF
                self.turn_pos += 1
                return rewards
            # A werewolf names a living human for the kill.
            assert role == WEREWOLF
            self.kill_names[p] = target
            self.turn_pos += 1
            if self.turn_pos < len(self.turn_order):
                return rewards
            return self._resolve_night(chooser)

        if self.phase == PHASE_CLAIM:
            if self.A_REPORT_WOLF <= action < self.A_REPORT_WOLF + m:
                named = self._abs(p, action - self.A_REPORT_WOLF + 1)
                self.claims[self.day][p] = (True, named)
            elif self.A_REPORT_NOT_WOLF <= action < self.A_REPORT_NOT_WOLF + m:
                named = self._abs(p, action - self.A_REPORT_NOT_WOLF + 1)
                self.claims[self.day][p] = (False, named)
            else:
                assert action == self.A_SILENT  # no report today
            self.turn_pos += 1
            if self.turn_pos == len(self.turn_order):
                self._start_vote()
            return rewards

        if self.phase == PHASE_VOTE:
            self.current_votes[p] = self._abs(p, action - self.A_TARGET + 1)
            self.turn_pos += 1
            if self.turn_pos < len(self.turn_order):
                return rewards
            return self._resolve_vote(chooser)

        raise AssertionError("unknown phase")

    def _resolve_night(self, chooser: Chooser | None) -> np.ndarray:
        """rules.md, Night resolution (on the step of the last living werewolf):
        "The player that the living werewolves named most often dies, ties broken
        uniformly at random among the players named most often.\""""
        counts = [0] * self.n
        for named in self.kill_names.values():
            counts[named] += 1
        top = max(counts)
        tied = [p for p in range(self.n) if counts[p] == top]
        victim = self._choose("kill_tiebreak", tied, chooser)
        self.alive[victim] = False
        self.killed_in_night[victim] = self.day

        winner = self._check_winner()
        if winner != NO_WINNER:
            return self._finish(winner)
        self._start_day()  # the day shares the night's day index
        return np.zeros(self.n, dtype=np.float32)

    def _resolve_vote(self, chooser: Chooser | None) -> np.ndarray:
        """rules.md, Vote resolution (on the last vote): "The player with the most
        votes is eliminated, ties broken uniformly at random.\""""
        counts = [0] * self.n
        for voted in self.current_votes.values():
            counts[voted] += 1
        top = max(counts)
        tied = [p for p in range(self.n) if counts[p] == top]
        eliminated = self._choose("vote_tiebreak", tied, chooser)
        self.alive[eliminated] = False
        self.voted_out_on_day[eliminated] = self.day
        # The day's vote is over: its ballots are public from now on (with
        # visible_votes=True each of them already was, from the step after it
        # was cast).
        self.ballots[self.day] = dict(self.current_votes)
        self.current_votes = {}

        winner = self._check_winner()
        if winner != NO_WINNER:
            return self._finish(winner)
        self.day += 1
        assert self.day < self.num_nights  # rules.md, Episode length
        self._start_night()
        return np.zeros(self.n, dtype=np.float32)
