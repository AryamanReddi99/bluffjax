"""
Werewolf (Mafia) social deduction environment.

Roles: num_werewolves werewolves, one doctor, one seer and villagers for the
rest, dealt uniformly at random to the player indices. The doctor, the seer
and the villagers are the humans. The default is 8 players: 2 werewolves, the
doctor, the seer and 4 villagers.

A game cycles night -> claim -> accuse 1 -> accuse 2 -> vote until a team has
won:
- Night: the doctor protects a living player (itself included), the seer
  learns whether another living player is a werewolf, and each werewolf picks
  a living human to attack. The victim is the werewolves' most picked target
  (ties broken uniformly at random) and dies unless the doctor protected it.
- Claim: each living player in turn makes one public claim or none: "I am the
  doctor", "I am the seer and player j is a werewolf" or "I am the seer and
  player j is not a werewolf" (j another living player). Anyone may make any
  claim, true or false. A player's latest claim stays public (also after its
  death) until it makes a new one.
- Accuse 1, accuse 2: each living player in turn accuses another living
  player or passes. Everyone sees who accused whom in each round of the day.
- Vote: each living player in turn votes for another living player. The most
  voted player (ties broken uniformly at random) is eliminated; its role is
  not revealed. The votes become public when the vote is over.

The humans win as soon as no werewolf is alive and the werewolves as soon as
they are at least as many as the living humans. Winners get +10 and losers
-10. Every vote eliminates a player, so a game lasts at most num_agents - 2
days and nights; self.horizon is that bound in steps (see max_game_length) and
no game reaches it without a winner.

Turn order: the player index is only an internal ordering. The first speaker
of the first day is drawn at reset and moves on to the next living player
every day; the claim, accuse and vote turns go round the living players
starting from the day's first speaker. At night the doctor acts first, then
the seer, then the werewolves in an order drawn at reset. Dead players never
get a turn.

Observations and actions are relative to the player to act: relative index j
is the player j seats after it (0 is itself). With n = num_agents, the
actions are
    [0, n)        target j: protect / check / attack at night, accuse, vote
    [n, 2n)       claim "I am the seer and player j is a werewolf"
    [2n, 3n)      claim "I am the seer and player j is not a werewolf"
    3n            claim "I am the doctor"
    3n + 1        no-op: no claim (claim phase) or pass (accuse phases)
and get_avail_actions gives the legal ones of each phase.
"""

import jax
import jax.numpy as jnp
from jax import lax
from flax import struct
from functools import partial
from bluffjax.utils.typing import (
    Any,
    FloatArray,
    IntArray,
    BoolArray,
    PRNGKeyArray,
)
from bluffjax.environments.env import AECEnv
from bluffjax.environments.spaces import Discrete

# Role constants
VILLAGER = 0
WEREWOLF = 1
DOCTOR = 2
SEER = 3

# Phase constants
PHASE_NIGHT = 0
PHASE_CLAIM = 1
PHASE_ACCUSE_1 = 2
PHASE_ACCUSE_2 = 3
PHASE_VOTE = 4
NUM_PHASES = 5

# Night slots (index into night_order): doctor, seer, then the werewolves
NIGHT_DOCTOR = 0
NIGHT_SEER = 1
NIGHT_WEREWOLF = 2

# Claim kinds (state.claim_kind)
CLAIM_NONE = 0
CLAIM_DOCTOR = 1
CLAIM_SEER_WEREWOLF = 2  # "I am the seer and claim_target is a werewolf"
CLAIM_SEER_HUMAN = 3  # "I am the seer and claim_target is not a werewolf"

WIN_REWARD = 10.0


def max_game_length(num_agents: int, num_werewolves: int) -> int:
    """An upper bound on the steps of a game.

    Every vote eliminates a player, and a game with A living players goes on
    only while 1 <= living werewolves < living humans, so A >= 3. So there are
    at most num_agents - 2 days (A = num_agents, ..., 3 at their start), each
    preceded by a night. A day with A living players takes 4A steps (a claim,
    two accusations and a vote each) and a night at most 2 + num_werewolves
    (the doctor, the seer and the werewolves)."""
    days = range(3, num_agents + 1)
    return sum(4 * a for a in days) + len(days) * (2 + num_werewolves)


@struct.dataclass
class WerewolfState:
    """Werewolf game state. Player references are absolute indices, -1 = none."""

    roles: IntArray  # (num_agents,) 0=villager, 1=werewolf, 2=doctor, 3=seer
    alive: BoolArray  # (num_agents,)
    phase: IntArray  # PHASE_*
    night_subphase: IntArray  # night slot of the player to act (see night_order)
    current_player_idx: IntArray
    # First speaker of the current day; during the night, the player from
    # which the next day's first speaker is searched (first living one).
    start_player_idx: IntArray

    # Night order: [doctor, seer, werewolf_0, ..., werewolf_{k-1}]
    night_order: IntArray  # (2 + num_werewolves,)

    # Tonight's choices
    doctor_target: IntArray
    seer_target: IntArray
    werewolf_targets: IntArray  # (num_werewolves,) pick of night_order[2 + i]

    # Seer's investigation results: (num_agents,) -1=human, 0=unchecked, 1=werewolf
    seer_results: FloatArray

    # Each player's latest claim: kind (CLAIM_*) and, for a seer claim, the
    # player it names (else -1)
    claim_kind: IntArray  # (num_agents,)
    claim_target: IntArray  # (num_agents,)

    # (2, num_agents): who each player accused in each accuse round of the
    # current (at night: the last) day, -1 for a pass or no turn
    accusations: IntArray

    # Vote phase: (num_agents,) who each player has voted for so far today
    votes: IntArray
    # (num_agents,) who each player voted for in the last completed vote
    # (-1: no vote, e.g. dead, or no vote yet)
    last_votes: IntArray

    # Turns taken in the current claim, accuse or vote phase
    phase_progress: IntArray

    absorbing: BoolArray
    done: BoolArray
    game_winner: IntArray  # -1=none yet, 0=humans, 1=werewolves
    timestep: IntArray


class Werewolf(AECEnv):
    """Werewolf AEC environment with doctor and seer roles and public claims."""

    def __init__(self, num_agents: int = 8, num_werewolves: int = 2) -> None:
        super().__init__(
            num_agents=num_agents,
            horizon=max_game_length(num_agents, num_werewolves),
        )
        if num_werewolves < 1:
            raise ValueError(f"num_werewolves must be >= 1, got {num_werewolves}")
        if 2 * num_werewolves >= num_agents:
            raise ValueError(
                f"{num_werewolves} werewolves among {num_agents} players would "
                "win before the first night; the humans must outnumber them"
            )
        n = num_agents
        self.num_werewolves = num_werewolves
        self.num_roles = 4  # villager, werewolf, doctor, seer
        self.num_night_actors = 2 + num_werewolves  # doctor, seer, werewolves

        # Role of the player at night_order[i] for i < num_night_actors
        self.role_template = jnp.array(
            [DOCTOR, SEER]
            + [WEREWOLF] * num_werewolves
            + [VILLAGER] * (n - 2 - num_werewolves),
            dtype=jnp.int32,
        )

        # Action layout (see the module docstring)
        self.seer_werewolf_claim_offset = n
        self.seer_human_claim_offset = 2 * n
        self.doctor_claim_action = 3 * n
        self.noop_action = 3 * n + 1
        self.num_actions = 3 * n + 2

        # Obs: role(4) + phase(5) + alive(n) + werewolf teammates(n)
        # + seer results(3n) + claims(n * (2n + 1)) + accusations(2 * n * n)
        # + last votes(n * n)
        self.obs_dim = (
            self.num_roles + NUM_PHASES + 5 * n + n * (2 * n + 1) + 3 * n * n
        )

    def _seats_from(self, start: IntArray) -> IntArray:
        """Absolute indices start, start + 1, ..., start + n - 1 (mod n)."""
        return (start + self.agent_idxs) % self.num_agents

    def _first_alive_from(self, start: IntArray, alive: BoolArray) -> IntArray:
        """First living player at or after start, going round the table."""
        seats = self._seats_from(start)
        return seats[jnp.argmax(alive[seats])]

    def _next_night_slot(
        self, slot: IntArray, alive: BoolArray, night_order: IntArray
    ) -> IntArray:
        """First night slot after slot whose player is alive, or
        num_night_actors if there is none."""
        slots = jnp.arange(self.num_night_actors)
        candidate = (slots > slot) & alive[night_order]
        return jnp.where(
            candidate.any(), jnp.argmax(candidate), self.num_night_actors
        ).astype(jnp.int32)

    def _most_chosen(
        self, counts: FloatArray, rng: PRNGKeyArray, start: IntArray
    ) -> IntArray:
        """Player with the most choices, ties broken uniformly at random
        (-1 if nobody was chosen). The tie-break draws are taken in seat order
        from start, so they don't favour any fixed index."""
        noise = jnp.roll(jax.random.uniform(rng, (self.num_agents,)), start)
        choice = jnp.argmax(counts + 0.5 * noise)
        return jnp.where(counts.max() > 0, choice, -1).astype(jnp.int32)

    def _winner(self, alive: BoolArray, roles: IntArray) -> IntArray:
        """0 if the humans have won, 1 if the werewolves have, -1 otherwise."""
        num_ww = jnp.sum(alive & (roles == WEREWOLF))
        num_humans = jnp.sum(alive & (roles != WEREWOLF))
        winner = jnp.where(num_ww >= num_humans, 1, -1)
        return jnp.where(num_ww == 0, 0, winner).astype(jnp.int32)

    @partial(jax.jit, static_argnums=(0,))
    def obs_from_state(self, state: WerewolfState) -> FloatArray:
        """Observation of the player to act; every player axis and every
        player named in a field is relative to it (0 = itself):
            role one-hot (4), phase one-hot (5), alive (n),
            werewolf teammates (n; zero unless a werewolf),
            seer results (n x 3 one-hot of -1/0/+1; zero unless the seer),
            latest claims (n x (2n + 1): per claimer [doctor,
                seer "j is a werewolf" one-hot (n), seer "j is not" one-hot (n)]),
            accusations (2 x n x n: [round, accuser, accused] of the current
                or, at night, the last day),
            last votes (n x n: [voter, voted for] of the last completed vote).
        """
        n = self.num_agents
        cp = state.current_player_idx

        def players(arr: Any) -> Any:
            """Roll the player axis (axis 0) so that cp is at index 0."""
            return jnp.roll(arr, -cp, axis=0)

        def named(target: IntArray) -> FloatArray:
            """(..., n) relative one-hot of absolute players, zero for -1."""
            onehot = jax.nn.one_hot((target - cp) % n, n, dtype=jnp.float32)
            return jnp.where((target >= 0)[..., None], onehot, 0.0)

        role = state.roles[cp]
        role_oh = jax.nn.one_hot(role, self.num_roles, dtype=jnp.float32)
        phase_oh = jax.nn.one_hot(state.phase, NUM_PHASES, dtype=jnp.float32)
        alive = players(state.alive.astype(jnp.float32))

        teammates = (state.roles == WEREWOLF) & (self.agent_idxs != cp)
        teammates = players(teammates.astype(jnp.float32)) * (role == WEREWOLF)

        seer_encoded = jax.nn.one_hot(
            (players(state.seer_results) + 1).astype(jnp.int32), 3, dtype=jnp.float32
        ).reshape(-1)
        seer_obs = seer_encoded * (role == SEER)

        claim_target = named(state.claim_target)
        claims = jnp.concatenate(
            [
                (state.claim_kind == CLAIM_DOCTOR)[:, None].astype(jnp.float32),
                claim_target * (state.claim_kind == CLAIM_SEER_WEREWOLF)[:, None],
                claim_target * (state.claim_kind == CLAIM_SEER_HUMAN)[:, None],
            ],
            axis=1,
        )
        claims = players(claims)
        accusations = jnp.roll(named(state.accusations), -cp, axis=1)
        last_votes = players(named(state.last_votes))

        obs = jnp.concatenate(
            [
                role_oh,
                phase_oh,
                alive,
                teammates,
                seer_obs,
                claims.reshape(-1),
                accusations.reshape(-1),
                last_votes.reshape(-1),
            ]
        )
        return obs.astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: WerewolfState) -> BoolArray:
        """Legal actions of the player to act (layout in the module docstring).

        Night (targets only): the doctor may protect any living player (itself
        included), the seer may check any other living player and a werewolf
        may attack any living human. Claim: a seer claim about any other
        living player, the doctor claim, or no claim. Accuse: any other living
        player, or pass. Vote: any other living player. The player to act
        always has a legal action: while the game goes on the doctor itself,
        a werewolf (for the seer) and a human (for a werewolf) are alive, and
        so are at least three players by day. Once the game is over no action
        is legal."""
        cp = state.current_player_idx
        seats = self._seats_from(cp)  # absolute index of each relative target
        alive = state.alive[seats]
        others = alive & (self.agent_idxs != 0)
        slot = state.night_subphase
        night_targets = jnp.where(
            slot == NIGHT_DOCTOR,
            alive,
            jnp.where(
                slot == NIGHT_SEER,
                others,
                alive & (state.roles[seats] != WEREWOLF),
            ),
        )
        phase = state.phase
        accuse = (phase == PHASE_ACCUSE_1) | (phase == PHASE_ACCUSE_2)
        claim = phase == PHASE_CLAIM
        targets = jnp.where(
            phase == PHASE_NIGHT,
            night_targets,
            others & (accuse | (phase == PHASE_VOTE)),
        )
        seer_claims = others & claim
        return jnp.concatenate(
            [targets, seer_claims, seer_claims, claim[None], (claim | accuse)[None]]
        ) & ~state.done

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: PRNGKeyArray) -> tuple[WerewolfState, FloatArray]:
        """Initialize game with random role assignment and first speaker."""
        rng_roles, rng_start = jax.random.split(rng)
        n = self.num_agents

        # The player at seats[i] gets role_template[i]: the first two are the
        # doctor and the seer, the next num_werewolves the werewolves in their
        # (random) night order.
        seats = jax.random.permutation(rng_roles, n).astype(jnp.int32)
        roles = jnp.zeros(n, dtype=jnp.int32).at[seats].set(self.role_template)
        night_order = seats[: self.num_night_actors]
        start_player = jax.random.randint(rng_start, (), 0, n).astype(jnp.int32)

        state = WerewolfState(
            roles=roles,
            alive=jnp.ones(n, dtype=bool),
            phase=jnp.int32(PHASE_NIGHT),
            night_subphase=jnp.int32(NIGHT_DOCTOR),
            current_player_idx=night_order[NIGHT_DOCTOR],
            start_player_idx=start_player,
            night_order=night_order,
            doctor_target=jnp.int32(-1),
            seer_target=jnp.int32(-1),
            werewolf_targets=jnp.full(self.num_werewolves, -1, dtype=jnp.int32),
            seer_results=jnp.zeros(n, dtype=jnp.float32),
            claim_kind=jnp.full(n, CLAIM_NONE, dtype=jnp.int32),
            claim_target=jnp.full(n, -1, dtype=jnp.int32),
            accusations=jnp.full((2, n), -1, dtype=jnp.int32),
            votes=jnp.full(n, -1, dtype=jnp.int32),
            last_votes=jnp.full(n, -1, dtype=jnp.int32),
            phase_progress=jnp.int32(0),
            absorbing=jnp.zeros(n, dtype=bool),
            done=jnp.bool_(False),
            game_winner=jnp.int32(-1),
            timestep=jnp.int32(0),
        )
        obs = self.obs_from_state(state)
        return state, obs

    def _end_or(self, state: WerewolfState, continue_fn) -> WerewolfState:
        """Ends the game if a team has won, otherwise applies continue_fn."""
        winner = self._winner(state.alive, state.roles)
        return lax.cond(
            winner >= 0,
            lambda s: s.replace(
                done=jnp.bool_(True),
                absorbing=jnp.ones(self.num_agents, dtype=bool),
                game_winner=winner,
            ),
            continue_fn,
            state,
        )

    def _start_day_phase(self, state: WerewolfState, phase: int) -> WerewolfState:
        """A claim, accuse or vote phase from the day's first speaker."""
        return state.replace(
            phase=jnp.int32(phase),
            current_player_idx=state.start_player_idx,
            phase_progress=jnp.int32(0),
        )

    def _start_day(self, state: WerewolfState) -> WerewolfState:
        """Claim phase from the first living player at or after start_player_idx."""
        state = state.replace(
            start_player_idx=self._first_alive_from(
                state.start_player_idx, state.alive
            ),
            accusations=jnp.full((2, self.num_agents), -1, dtype=jnp.int32),
        )
        return self._start_day_phase(state, PHASE_CLAIM)

    def _start_night(self, state: WerewolfState) -> WerewolfState:
        """Night from its first living actor; the next day's first speaker
        moves on to the next living player."""
        slot = self._next_night_slot(jnp.int32(-1), state.alive, state.night_order)
        return state.replace(
            phase=jnp.int32(PHASE_NIGHT),
            night_subphase=slot,
            current_player_idx=state.night_order[slot],
            start_player_idx=self._first_alive_from(
                state.start_player_idx + 1, state.alive
            ),
            doctor_target=jnp.int32(-1),
            seer_target=jnp.int32(-1),
            werewolf_targets=jnp.full(self.num_werewolves, -1, dtype=jnp.int32),
            phase_progress=jnp.int32(0),
        )

    def _resolve_night(self, state: WerewolfState, rng: PRNGKeyArray) -> WerewolfState:
        """Resolve night: apply the attack unless healed, then check for a win."""
        werewolves = state.night_order[NIGHT_WEREWOLF:]
        picks = jnp.where(state.alive[werewolves], state.werewolf_targets, -1)
        counts = jnp.sum(
            picks[:, None] == self.agent_idxs[None, :], axis=0, dtype=jnp.float32
        )
        victim = self._most_chosen(counts, rng, state.start_player_idx)
        healed = victim == state.doctor_target
        killed = (self.agent_idxs == victim) & ~healed
        state = state.replace(alive=state.alive & ~killed)
        return self._end_or(state, self._start_day)

    def _resolve_vote(self, state: WerewolfState, rng: PRNGKeyArray) -> WerewolfState:
        """Resolve vote: eliminate the most voted player, publish the votes,
        then check for a win."""
        counts = jnp.sum(
            state.votes[:, None] == self.agent_idxs[None, :], axis=0, dtype=jnp.float32
        )
        eliminated = self._most_chosen(counts, rng, state.start_player_idx)
        state = state.replace(
            alive=state.alive & (self.agent_idxs != eliminated),
            last_votes=state.votes,
        )
        return self._end_or(state, self._start_night)

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, rng: PRNGKeyArray, state: WerewolfState, action: IntArray
    ) -> tuple[
        WerewolfState,
        FloatArray,
        FloatArray,
        BoolArray,
        bool,
        dict[str, Any],
    ]:
        """Execute one step."""
        n = self.num_agents
        cp = state.current_player_idx
        # The player an action in [0, 3n) names (target or seer claim), else -1
        named = jnp.where(action < 3 * n, (cp + action % n) % n, -1).astype(jnp.int32)
        # Accuse and vote: the target, -1 for a pass
        target = jnp.where(action < n, named, -1)

        def do_night(s: WerewolfState) -> WerewolfState:
            slot = s.night_subphase
            is_seer = slot == NIGHT_SEER
            checked = is_seer & (self.agent_idxs == target)
            seer_results = jnp.where(
                checked,
                jnp.where(s.roles == WEREWOLF, 1.0, -1.0),
                s.seer_results,
            )
            werewolf_slot = jnp.arange(self.num_werewolves) == slot - NIGHT_WEREWOLF
            s = s.replace(
                doctor_target=jnp.where(slot == NIGHT_DOCTOR, target, s.doctor_target),
                seer_target=jnp.where(is_seer, target, s.seer_target),
                seer_results=seer_results,
                werewolf_targets=jnp.where(werewolf_slot, target, s.werewolf_targets),
            )
            next_slot = self._next_night_slot(slot, s.alive, s.night_order)
            return lax.cond(
                next_slot < self.num_night_actors,
                lambda s_: s_.replace(
                    night_subphase=next_slot,
                    current_player_idx=s_.night_order[
                        jnp.minimum(next_slot, self.num_night_actors - 1)
                    ],
                ),
                lambda s_: self._resolve_night(s_, rng),
                s,
            )

        def day_turn(s: WerewolfState, end_of_phase) -> WerewolfState:
            """After the player to act has played: the next living speaker,
            or end_of_phase once every living player has played."""
            s = s.replace(phase_progress=s.phase_progress + 1)
            return lax.cond(
                s.phase_progress >= jnp.sum(s.alive),
                end_of_phase,
                lambda s_: s_.replace(
                    current_player_idx=self._first_alive_from(
                        s_.current_player_idx + 1, s_.alive
                    )
                ),
                s,
            )

        def do_claim(s: WerewolfState) -> WerewolfState:
            kind = jnp.where(
                action == self.doctor_claim_action,
                CLAIM_DOCTOR,
                jnp.where(
                    action < self.seer_human_claim_offset,
                    CLAIM_SEER_WEREWOLF,
                    CLAIM_SEER_HUMAN,
                ),
            )
            claims = action != self.noop_action
            s = s.replace(
                claim_kind=jnp.where(
                    claims, s.claim_kind.at[cp].set(kind), s.claim_kind
                ),
                claim_target=jnp.where(
                    claims, s.claim_target.at[cp].set(named), s.claim_target
                ),
            )
            return day_turn(s, lambda s_: self._start_day_phase(s_, PHASE_ACCUSE_1))

        def start_vote(s: WerewolfState) -> WerewolfState:
            s = s.replace(votes=jnp.full(n, -1, dtype=jnp.int32))
            return self._start_day_phase(s, PHASE_VOTE)

        def do_accuse(s: WerewolfState, rnd: int, end_of_phase) -> WerewolfState:
            s = s.replace(accusations=s.accusations.at[rnd, cp].set(target))
            return day_turn(s, end_of_phase)

        def do_vote(s: WerewolfState) -> WerewolfState:
            s = s.replace(votes=s.votes.at[cp].set(target))
            return day_turn(s, lambda s_: self._resolve_vote(s_, rng))

        next_state = lax.switch(
            state.phase,
            [
                do_night,
                do_claim,
                lambda s: do_accuse(
                    s, 0, lambda s_: self._start_day_phase(s_, PHASE_ACCUSE_2)
                ),
                lambda s: do_accuse(s, 1, start_vote),
                do_vote,
            ],
            state,
        )

        # Rewards when a team wins at this step
        team_won = jnp.where(
            state.roles == WEREWOLF,
            next_state.game_winner == 1,
            next_state.game_winner == 0,
        )
        rewards = jnp.where(
            next_state.done, jnp.where(team_won, WIN_REWARD, -WIN_REWARD), 0.0
        ).astype(jnp.float32)

        next_state = next_state.replace(timestep=state.timestep + 1)
        obs = self.obs_from_state(next_state)
        info = {
            "returns": rewards,
            "timestep": next_state.timestep,
            # 1 for each player whose team has won (0 while the game goes on)
            "game_winner": (team_won & next_state.done).astype(jnp.float32),
        }
        return next_state, obs, rewards, next_state.absorbing, next_state.done, info

    def observation_space(self) -> Discrete:
        return Discrete(self.obs_dim)

    def action_space(self) -> Discrete:
        return Discrete(self.num_actions)
