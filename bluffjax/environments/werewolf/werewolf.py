"""
Werewolf (Mafia) social deduction environment.

Roles: num_werewolves werewolves, one seer and villagers for the rest, dealt
uniformly at random to the player indices. The seer and the villagers are the
humans. The default is 6 players: one werewolf, the seer and 4 villagers.
Werewolves know each other; nobody else knows any role but its own.

A game cycles night -> claim -> vote until a team has won:
- Night: the seer learns whether another living player it has not checked yet
  is a werewolf, then every living werewolf in turn names a living human (a
  later werewolf sees what the earlier ones named). The player named most
  often (ties broken uniformly at random) is killed.
- Claim: the living seer and the living werewolves, in turn, each make one
  public report or stay silent: "I am the seer and player j is a werewolf" or
  "I am the seer and player j is not a werewolf" (j any other player, alive
  or dead). The seer may only report a result it has; a werewolf may report
  anything, also about another werewolf. Villagers make no claims and get no
  turn.
- Vote: each living player in turn votes for another living player. The most
  voted player (ties broken uniformly at random) is eliminated; its role is
  made public with reveal_roles and stays hidden otherwise (the role of a
  player killed at night is never shown). With visible_votes every ballot is
  public as soon as it is cast, so later voters see the earlier votes;
  otherwise the ballots become public when the vote is over.

The humans win as soon as every werewolf has been voted out and the
werewolves as soon as they are at least as many as the living humans. Winners
get +10 and losers -10.

Turn order: the player index is only an internal ordering. The first speaker
of the first day is drawn at reset and moves on to the next living player
every day; the claim and vote turns go round the living players (the claim
turns only the seer and the werewolves) starting from the day's first
speaker. At night the seer acts first, then the werewolves in seat order from
the seat the next day's first speaker is searched from. Dead players never
get a turn.

Observations and actions are relative to the player to act: relative index j
is the player j seats after it (0 is itself). With m = num_agents - 1 other
players, the actions are
    [0, m)        target j + 1: check / kill at night, vote
    [m, 2m)       report "I am the seer and player j + 1 is a werewolf"
    [2m, 3m)      report "I am the seer and player j + 1 is not a werewolf"
    3m            stay silent (claim phase)
and get_avail_actions gives the legal ones of each phase.
"""

import jax
import jax.numpy as jnp
from jax import lax
from flax import struct
from functools import lru_cache, partial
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
SEER = 2
NUM_ROLES = 3

# Phase constants
PHASE_NIGHT = 0
PHASE_CLAIM = 1
PHASE_VOTE = 2
NUM_PHASES = 3

# What the seer knows of a player (state.seer_results) and the kind of a
# report (state.claim_kind)
NO_REPORT = 0  # unchecked / no report
REPORT_HUMAN = 1  # "is not a werewolf"
REPORT_WEREWOLF = 2  # "is a werewolf"

WIN_REWARD = 10.0


@lru_cache(maxsize=None)
def _longest_game(werewolves: int, humans: int) -> tuple[int, int, int]:
    """(days, nights, steps) of the longest games from the start of a night
    with these living players, each maximised on its own. A night takes one
    step of the seer and one of every werewolf and kills a human; a day takes
    a claim turn of the seer and of every werewolf and a vote of every living
    player, and removes a werewolf or a human. The seer is counted as acting
    in every night and day."""
    steps = 1 + werewolves
    humans -= 1
    if werewolves >= humans:
        return 0, 1, steps
    steps += 1 + werewolves + werewolves + humans
    # the game goes on after the vote if a werewolf is left and the humans
    # still outnumber the werewolves
    after = [
        _longest_game(w, h)
        for w, h in ((werewolves - 1, humans), (werewolves, humans - 1))
        if 0 < w < h
    ]
    days, nights, more = (max(x) for x in zip(*after)) if after else (0, 0, 0)
    return 1 + days, 1 + nights, steps + more


def num_days(num_agents: int, num_werewolves: int = 1) -> int:
    """Days a game can have. With one werewolf, night d (d = 0, 1, ...) leaves
    num_agents - 2d - 1 players, and a day follows only if at least two of
    them are human: (num_agents - 2) // 2 days."""
    return _longest_game(num_werewolves, num_agents - num_werewolves)[0]


def num_nights(num_agents: int, num_werewolves: int = 1) -> int:
    """Nights a game can have, the days or one more: a last night without a
    day leaves as many werewolves as humans. (num_agents - 1) // 2 with one
    werewolf."""
    return _longest_game(num_werewolves, num_agents - num_werewolves)[1]


def max_game_length(num_agents: int, num_werewolves: int = 1) -> int:
    """An upper bound on the steps of a game: in a night the seer and every
    living werewolf act, on a day the same players claim and every living
    player votes."""
    return _longest_game(num_werewolves, num_agents - num_werewolves)[2]


@struct.dataclass
class WerewolfState:
    """Werewolf game state. Player references are absolute indices, -1 = none."""

    roles: IntArray  # (num_agents,) 0=villager, 1=werewolf, 2=seer
    alive: BoolArray  # (num_agents,)
    phase: IntArray  # PHASE_*
    day: IntArray  # index of the current night and of the day that follows it
    current_player_idx: IntArray
    # First speaker of the current day; during the night, the player from
    # which the next day's first speaker is searched (first living one).
    start_player_idx: IntArray

    # What the seer has learned: (num_agents,) NO_REPORT / REPORT_HUMAN /
    # REPORT_WEREWOLF
    seer_results: IntArray

    # (num_agents,) the night (day index) in which the player was killed and
    # the day on which it was voted out, -1 if it wasn't
    killed_day: IntArray
    voted_out_day: IntArray

    # The public record of every day, (num_days, ...); -1 / NO_REPORT where
    # nothing has happened (yet)
    first_speakers: IntArray  # (num_days,)
    claim_kind: IntArray  # (num_days, num_agents) NO_REPORT / REPORT_*
    claim_target: IntArray  # (num_days, num_agents) the player a report names
    ballots: IntArray  # (num_days, num_agents) who each player voted for

    # (num_agents,) the player each werewolf has named in the current night
    # (and, during the day, named in the night before it), -1 = none
    kill_votes: IntArray

    # Werewolves that have named a player in the current night; turns taken
    # in the current claim or vote phase
    phase_progress: IntArray

    absorbing: BoolArray
    done: BoolArray
    game_winner: IntArray  # -1=none yet, 0=humans, 1=werewolves
    timestep: IntArray


class Werewolf(AECEnv):
    """Werewolf AEC environment: werewolves, one seer, public seer reports and
    the full public record of the game in the observation."""

    def __init__(
        self,
        num_agents: int = 6,
        num_werewolves: int = 1,
        visible_votes: bool = False,
        reveal_roles: bool = False,
    ) -> None:
        if num_werewolves < 1:
            raise ValueError(f"num_werewolves must be >= 1, got {num_werewolves}")
        if num_agents < 2 * num_werewolves + 2:
            raise ValueError(
                f"num_agents must be >= 2 * num_werewolves + 2 = "
                f"{2 * num_werewolves + 2}, got {num_agents}: with fewer the "
                "werewolves win on the first night"
            )
        super().__init__(
            num_agents=num_agents,
            horizon=max_game_length(num_agents, num_werewolves),
        )
        n = num_agents
        self.num_roles = NUM_ROLES
        self.num_werewolves = num_werewolves
        self.visible_votes = visible_votes
        self.reveal_roles = reveal_roles
        self.num_days = num_days(n, num_werewolves)
        self.num_nights = num_nights(n, num_werewolves)

        # Role of the player at seats[i] in reset
        self.role_template = jnp.array(
            [WEREWOLF] * num_werewolves
            + [SEER]
            + [VILLAGER] * (n - num_werewolves - 1),
            dtype=jnp.int32,
        )

        # Action layout (see the module docstring)
        self.num_others = n - 1
        self.werewolf_report_offset = n - 1
        self.human_report_offset = 2 * (n - 1)
        self.silent_action = 3 * (n - 1)
        self.num_actions = 3 * (n - 1) + 1

        # Deaths the observation can show: the kills of the nights that a day
        # follows and the votes that a night follows
        self.num_shown_votes = self.num_nights - 1
        self.num_death_bits = self.num_days + self.num_shown_votes

        # Votes whose ballots the observation can show: every vote if the
        # ballots are visible as they are cast, otherwise the completed votes
        # that a night follows
        self.num_ballot_days = self.num_days if visible_votes else self.num_shown_votes
        # What only werewolves see, if there are several: the other
        # werewolves (n) and the players named in the night (n)
        self.num_pack_bits = 2 * n if num_werewolves > 1 else 0
        # The roles of the players voted out, if they are revealed
        self.num_reveal_bits = NUM_ROLES * n if reveal_roles else 0

        # Obs: role(3) + phase(3) + day(num_nights) + deaths(n * death bits)
        # + revealed roles(0 or 3n) + seer results(2n) + pack(0 or 2n)
        # + claims(days * n * 2n) + first speakers(days * n)
        # + ballots(ballot days * n * n)
        self.obs_dim = (
            NUM_ROLES
            + NUM_PHASES
            + self.num_nights
            + n * self.num_death_bits
            + self.num_reveal_bits
            + 2 * n
            + self.num_pack_bits
            + self.num_days * n * 2 * n
            + self.num_days * n
            + self.num_ballot_days * n * n
        )

    def _seats_from(self, start: IntArray) -> IntArray:
        """Absolute indices start, start + 1, ..., start + n - 1 (mod n)."""
        return (start + self.agent_idxs) % self.num_agents

    def _first_alive_from(self, start: IntArray, alive: BoolArray) -> IntArray:
        """First living player at or after start, going round the table."""
        seats = self._seats_from(start)
        return seats[jnp.argmax(alive[seats])]

    def _first_werewolf_from(self, start: IntArray, state: WerewolfState) -> IntArray:
        """First living werewolf at or after start, going round the table (a
        werewolf is alive while the game goes on)."""
        seats = self._seats_from(start)
        return seats[jnp.argmax(state.alive[seats] & (state.roles[seats] == WEREWOLF))]

    def _first_claimer_from(self, start: IntArray, state: WerewolfState) -> IntArray:
        """First living seer or werewolf at or after start, going round the
        table (a werewolf is alive while the game goes on)."""
        seats = self._seats_from(start)
        claims = state.alive[seats] & (state.roles[seats] != VILLAGER)
        return seats[jnp.argmax(claims)]

    def _seer_can_check(self, state: WerewolfState) -> BoolArray:
        """Whether the seer is alive and has a living player left to check."""
        is_seer = state.roles == SEER
        unchecked = state.alive & ~is_seer & (state.seer_results == NO_REPORT)
        return (state.alive & is_seer).any() & unchecked.any()

    def _most_chosen(
        self, counts: FloatArray, rng: PRNGKeyArray, start: IntArray
    ) -> IntArray:
        """Player with the most choices, ties broken uniformly at random. The
        tie-break draws are taken in seat order from start, so they don't
        favour any fixed index."""
        noise = jnp.roll(jax.random.uniform(rng, (self.num_agents,)), start)
        return jnp.argmax(counts + 0.5 * noise).astype(jnp.int32)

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
            role one-hot (3), phase one-hot (3), day one-hot (num_nights),
            deaths (n x [killed in night d for each day d, voted out on day d
                for each vote a night follows]),
            with reveal_roles, revealed roles (n x role one-hot (3); zero
                unless the player is shown as voted out),
            seer results (n x [not a werewolf, werewolf]; zero unless the seer),
            with several werewolves, zero unless a werewolf: the other
                werewolves (n) and how many werewolves have named each
                player in this day's night (n),
            claims (num_days x n x 2n: per day and claimer [report "j is a
                werewolf" one-hot (n), report "j is not" one-hot (n)]),
            first speakers (num_days x n one-hot; zero for days not begun),
            ballots (ballot days x n x n: [day, voter, voted for]; with
                visible_votes every ballot cast so far, otherwise those of
                the completed votes that a night follows).
        """
        n = self.num_agents
        cp = state.current_player_idx

        def named(target: IntArray) -> FloatArray:
            """(..., n) relative one-hot of absolute players, zero for -1."""
            onehot = jax.nn.one_hot((target - cp) % n, n, dtype=jnp.float32)
            return jnp.where((target >= 0)[..., None], onehot, 0.0)

        role = state.roles[cp]
        role_oh = jax.nn.one_hot(role, NUM_ROLES, dtype=jnp.float32)
        phase_oh = jax.nn.one_hot(state.phase, NUM_PHASES, dtype=jnp.float32)
        day_oh = jax.nn.one_hot(state.day, self.num_nights, dtype=jnp.float32)

        deaths = jnp.concatenate(
            [
                state.killed_day[:, None] == jnp.arange(self.num_days),
                state.voted_out_day[:, None] == jnp.arange(self.num_shown_votes),
            ],
            axis=1,
        ).astype(jnp.float32)
        deaths = jnp.roll(deaths, -cp, axis=0)

        if self.reveal_roles:
            shown_out = deaths[:, self.num_days :].any(axis=1)
            roles = jax.nn.one_hot(jnp.roll(state.roles, -cp), NUM_ROLES)
            revealed = (roles * shown_out[:, None]).reshape(-1).astype(jnp.float32)
        else:
            revealed = jnp.zeros(0, dtype=jnp.float32)

        # one_hot of -1 (unchecked) is all zeros
        seer_results = jax.nn.one_hot(state.seer_results - 1, 2, dtype=jnp.float32)
        seer_results = jnp.roll(seer_results, -cp, axis=0) * (role == SEER)

        claim_target = named(state.claim_target)
        claims = jnp.concatenate(
            [
                claim_target * (state.claim_kind == REPORT_WEREWOLF)[..., None],
                claim_target * (state.claim_kind == REPORT_HUMAN)[..., None],
            ],
            axis=-1,
        )
        claims = jnp.roll(claims, -cp, axis=1)

        first_speakers = named(state.first_speakers)

        if self.num_werewolves > 1:
            is_werewolf = role == WEREWOLF
            partners = jnp.roll(state.roles == WEREWOLF, -cp).at[0].set(False)
            kill_votes = named(state.kill_votes).sum(axis=0)
            pack = jnp.concatenate([partners, kill_votes]) * is_werewolf
        else:
            pack = jnp.zeros(0, dtype=jnp.float32)

        shown = jnp.arange(self.num_ballot_days) < state.day
        ballots = named(state.ballots[: self.num_ballot_days]) * (
            shown | self.visible_votes
        )[:, None, None]
        ballots = jnp.roll(ballots, -cp, axis=1)

        obs = jnp.concatenate(
            [
                role_oh,
                phase_oh,
                day_oh,
                deaths.reshape(-1),
                revealed,
                seer_results.reshape(-1),
                pack,
                claims.reshape(-1),
                first_speakers.reshape(-1),
                ballots.reshape(-1),
            ]
        )
        return obs.astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: WerewolfState) -> BoolArray:
        """Legal actions of the player to act (layout in the module docstring).

        Night (targets only): the seer may check any other living player it
        has not checked, a werewolf may name any living human. Claim: the seer
        may report each result it has (about a living or a dead player), a
        werewolf may make either report about any other player, and both may
        stay silent. Vote: any other living player. The player to act always
        has a legal action: the seer only gets a night turn when it has
        somebody to check, and while the game goes on the living humans
        outnumber the werewolves. Once the game is over no action is legal."""
        cp = state.current_player_idx
        others = (cp + 1 + jnp.arange(self.num_others)) % self.num_agents
        alive = state.alive[others]
        results = state.seer_results[others]
        is_seer = state.roles[cp] == SEER
        phase = state.phase
        claim = phase == PHASE_CLAIM
        targets = jnp.where(
            phase == PHASE_NIGHT,
            alive
            & jnp.where(
                is_seer, results == NO_REPORT, state.roles[others] != WEREWOLF
            ),
            alive & (phase == PHASE_VOTE),
        )
        werewolf_reports = claim & (~is_seer | (results == REPORT_WEREWOLF))
        human_reports = claim & (~is_seer | (results == REPORT_HUMAN))
        return jnp.concatenate(
            [targets, werewolf_reports, human_reports, claim[None]]
        ) & ~state.done

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng: PRNGKeyArray) -> tuple[WerewolfState, FloatArray]:
        """Initialize game with random role assignment and first speaker."""
        rng_roles, rng_start = jax.random.split(rng)
        n = self.num_agents

        seats = jax.random.permutation(rng_roles, n).astype(jnp.int32)
        roles = jnp.zeros(n, dtype=jnp.int32).at[seats].set(self.role_template)
        start_player = jax.random.randint(rng_start, (), 0, n).astype(jnp.int32)

        state = WerewolfState(
            roles=roles,
            alive=jnp.ones(n, dtype=bool),
            phase=jnp.int32(PHASE_NIGHT),
            day=jnp.int32(0),
            current_player_idx=jnp.argmax(roles == SEER).astype(jnp.int32),
            start_player_idx=start_player,
            seer_results=jnp.full(n, NO_REPORT, dtype=jnp.int32),
            killed_day=jnp.full(n, -1, dtype=jnp.int32),
            voted_out_day=jnp.full(n, -1, dtype=jnp.int32),
            first_speakers=jnp.full(self.num_days, -1, dtype=jnp.int32),
            claim_kind=jnp.full((self.num_days, n), NO_REPORT, dtype=jnp.int32),
            claim_target=jnp.full((self.num_days, n), -1, dtype=jnp.int32),
            ballots=jnp.full((self.num_days, n), -1, dtype=jnp.int32),
            kill_votes=jnp.full(n, -1, dtype=jnp.int32),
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

    def _start_day(self, state: WerewolfState) -> WerewolfState:
        """Claim phase: the day's first speaker is the first living player at
        or after start_player_idx, and the first claimer the first living seer
        or werewolf from it."""
        first = self._first_alive_from(state.start_player_idx, state.alive)
        return state.replace(
            phase=jnp.int32(PHASE_CLAIM),
            start_player_idx=first,
            first_speakers=state.first_speakers.at[state.day].set(first),
            current_player_idx=self._first_claimer_from(first, state),
            phase_progress=jnp.int32(0),
        )

    def _start_vote(self, state: WerewolfState) -> WerewolfState:
        """Vote phase from the day's first speaker."""
        return state.replace(
            phase=jnp.int32(PHASE_VOTE),
            current_player_idx=state.start_player_idx,
            phase_progress=jnp.int32(0),
        )

    def _start_night(self, state: WerewolfState) -> WerewolfState:
        """The next night: the seer acts if it has somebody to check, then the
        werewolves; the next day's first speaker is searched from the seat
        after this day's, and the werewolves act in seat order from it."""
        start = (state.start_player_idx + 1) % self.num_agents
        seer = jnp.argmax(state.roles == SEER)
        return state.replace(
            phase=jnp.int32(PHASE_NIGHT),
            day=state.day + 1,
            current_player_idx=jnp.where(
                self._seer_can_check(state),
                seer,
                self._first_werewolf_from(start, state),
            ).astype(jnp.int32),
            start_player_idx=start,
            kill_votes=jnp.full(self.num_agents, -1, dtype=jnp.int32),
            phase_progress=jnp.int32(0),
        )

    def _resolve_kill(self, state: WerewolfState, rng: PRNGKeyArray) -> WerewolfState:
        """Kill the player the werewolves named most often, then check for a
        win."""
        counts = jnp.sum(
            state.kill_votes[:, None] == self.agent_idxs[None, :],
            axis=0,
            dtype=jnp.float32,
        )
        victim = self._most_chosen(counts, rng, state.start_player_idx)
        state = state.replace(
            alive=state.alive.at[victim].set(False),
            killed_day=state.killed_day.at[victim].set(state.day),
        )
        return self._end_or(state, self._start_day)

    def _resolve_vote(self, state: WerewolfState, rng: PRNGKeyArray) -> WerewolfState:
        """Resolve vote: eliminate the most voted player, then check for a win."""
        counts = jnp.sum(
            state.ballots[state.day][:, None] == self.agent_idxs[None, :],
            axis=0,
            dtype=jnp.float32,
        )
        eliminated = self._most_chosen(counts, rng, state.start_player_idx)
        state = state.replace(
            alive=state.alive.at[eliminated].set(False),
            voted_out_day=state.voted_out_day.at[eliminated].set(state.day),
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
        m = self.num_others
        cp = state.current_player_idx
        # The player a target or a report names (-1 for staying silent)
        named = jnp.where(action < 3 * m, (cp + 1 + action % m) % n, -1).astype(
            jnp.int32
        )

        def seer_checks(s: WerewolfState) -> WerewolfState:
            result = jnp.where(
                s.roles[named] == WEREWOLF, REPORT_WEREWOLF, REPORT_HUMAN
            )
            return s.replace(
                seer_results=s.seer_results.at[named].set(result),
                current_player_idx=self._first_werewolf_from(s.start_player_idx, s),
            )

        def werewolf_names(s: WerewolfState) -> WerewolfState:
            s = s.replace(
                kill_votes=s.kill_votes.at[cp].set(named),
                phase_progress=s.phase_progress + 1,
            )
            return lax.cond(
                s.phase_progress >= jnp.sum(s.alive & (s.roles == WEREWOLF)),
                lambda s_: self._resolve_kill(s_, rng),
                lambda s_: s_.replace(
                    current_player_idx=self._first_werewolf_from(cp + 1, s_)
                ),
                s,
            )

        def do_night(s: WerewolfState) -> WerewolfState:
            return lax.cond(s.roles[cp] == SEER, seer_checks, werewolf_names, s)

        def do_claim(s: WerewolfState) -> WerewolfState:
            reports = action != self.silent_action
            kind = jnp.where(
                action < self.human_report_offset, REPORT_WEREWOLF, REPORT_HUMAN
            )
            s = s.replace(
                claim_kind=jnp.where(
                    reports, s.claim_kind.at[s.day, cp].set(kind), s.claim_kind
                ),
                claim_target=jnp.where(
                    reports, s.claim_target.at[s.day, cp].set(named), s.claim_target
                ),
                phase_progress=s.phase_progress + 1,
            )
            num_claimers = jnp.sum(s.alive & (s.roles != VILLAGER))
            return lax.cond(
                s.phase_progress >= num_claimers,
                self._start_vote,
                lambda s_: s_.replace(
                    current_player_idx=self._first_claimer_from(cp + 1, s_)
                ),
                s,
            )

        def do_vote(s: WerewolfState) -> WerewolfState:
            s = s.replace(
                ballots=s.ballots.at[s.day, cp].set(named),
                phase_progress=s.phase_progress + 1,
            )
            return lax.cond(
                s.phase_progress >= jnp.sum(s.alive),
                lambda s_: self._resolve_vote(s_, rng),
                lambda s_: s_.replace(
                    current_player_idx=self._first_alive_from(cp + 1, s_.alive)
                ),
                s,
            )

        next_state = lax.switch(state.phase, [do_night, do_claim, do_vote], state)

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
