"""Tests of the Werewolf game metrics (bluffjax/metrics/werewolf.py).

- two scripted games with env.step (auto-reset, as in training): the seer
  finds and reports the werewolf, the werewolf reports before it (not
  contested) and after it has (contested), accuses a dead and a living
  player, kills a villager and then the seer that has reported; votes that
  follow the seer's report, votes that follow the werewolf's and votes that
  follow neither; votes for and against the player with the most votes so
  far; a game won by the humans and one won by the werewolf (the next state
  is then the next game's); each event is credited to the right players,
  once, on the step that resolves it;
- a scripted game with two werewolves: they agree on the kill, one clears
  its partner and the other reports it a werewolf, the second votes with the
  first, and a werewolf is voted out without the game ending;
- a scripted game with revealed roles: a werewolf's accusation is refuted
  by the role of the villager voted out and the village votes it out; the
  seer's accusation is confirmed and its next one followed; without revealed
  roles none of this is counted;
- random play (one and two werewolves, hidden and visible votes, with and
  without revealed roles): every count
  equals a step-by-step reference written with loops, and the rates have the
  values known for uniform play;
- the NFSP runs that log them: test_nfsp_games.py.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax import make
from bluffjax.environments.werewolf.werewolf import (
    NO_REPORT,
    PHASE_CLAIM,
    PHASE_NIGHT,
    PHASE_VOTE,
    REPORT_HUMAN,
    REPORT_WEREWOLF,
    SEER,
    VILLAGER,
    WEREWOLF,
)
from bluffjax.metrics import make_metrics
from bluffjax.metrics.werewolf import RATES, Metrics

KEY = jax.random.PRNGKey(0)
NAMES = tuple(sorted({name for events, out_of, _ in RATES.values() for name in (events, out_of)}))
COUNT_NAMES = tuple(count for _, _, count in RATES.values())
# the rates that need several werewolves, and their counts
PACK_RATES = (
    "werewolf_vote_agreement",
    "werewolf_partner_vote_rate",
    "werewolf_partner_accusation_rate",
    "werewolf_partner_clearing_rate",
    "werewolf_kill_agreement",
)
PACK_COUNTS = {name for rate in PACK_RATES for name in RATES[rate][:2]}
# the rates that need revealed roles; a confirmed reporter also needs a
# werewolf voted out with the game going on, so several werewolves
REVEAL_RATES = (
    "vote_follows_confirmed_reporter",
    "refuted_reporter_vote_rate",
    "refuted_reporter_elimination_rate",
)
REVEAL_COUNTS = {name for rate in REVEAL_RATES for name in RATES[rate][:2]}
CONFIRMED_COUNTS = set(RATES["vote_follows_confirmed_reporter"][:2])

# seats: 1 the werewolf, 2 the seer
ROLES = [VILLAGER, WEREWOLF, SEER, VILLAGER, VILLAGER, VILLAGER]


@pytest.fixture(scope="module")
def env():
    return make("werewolf", num_agents=6)


def game_state(env, start=4, roles=ROLES):
    """The first night of a game with `roles`; the day's first speaker is
    searched from seat `start`."""
    state, _ = env.reset(KEY)
    return state.replace(
        roles=jnp.asarray(roles, jnp.int32),
        current_player_idx=jnp.int32(roles.index(SEER)),
        start_player_idx=jnp.int32(start),
    )


@functools.lru_cache(maxsize=None)
def _jitted(env):
    gm = Metrics(env)
    return jax.jit(env.step), jax.jit(gm.step), jax.jit(env.get_avail_actions)


def action_of(env, cp, choice):
    """Absolute choice -> action of player cp: a target, ("W", j) / ("H", j)
    for a report that j is / is not a werewolf, None for staying silent."""
    n = env.num_agents
    if choice is None:
        return env.silent_action
    if isinstance(choice, tuple):
        kind, j = choice
        start = {"W": env.werewolf_report_offset, "H": env.human_report_offset}
        return start[kind] + (j - cp - 1) % n
    return (choice - cp - 1) % n


def drive(env, state, script, key=KEY):
    """Plays `script`, [(player, choice)] (see action_of), with env.step
    (auto-reset) and the metric's step. Returns the per-step counts (numpy,
    name -> (num_agents,)), the done flags and the last state."""
    env_step, metric_step, avail = _jitted(env)
    steps, dones = [], []
    for player, choice in script:
        assert int(state.current_player_idx) == player, (len(steps), player)
        action = action_of(env, player, choice)
        assert bool(avail(state)[action]), (len(steps), player, choice)
        a = jnp.int32(action)
        next_state, _, reward, _, done, info = env_step(
            jax.random.fold_in(key, len(steps)), state, a
        )
        _, c = metric_step((), state, a, next_state, reward, done, info)
        steps.append({k: np.asarray(v) for k, v in c.items()})
        dones.append(bool(done))
        state = next_state
    return steps, dones, state


def total(steps):
    return {k: sum(s[k] for s in steps) for k in NAMES}


def assert_counts(got, **want):
    """Every count is as given (per player), and zero where not given."""
    assert set(got) == set(NAMES)
    assert set(want) <= set(NAMES), set(want) - set(NAMES)
    n = len(got["games"])
    for name in NAMES:
        expected = np.zeros(n, np.float32)
        if name in want:
            given = want[name]
            if isinstance(given, dict):  # {player: count}
                for player, count in given.items():
                    expected[player] = count
            else:
                expected[:] = given
        np.testing.assert_array_equal(got[name], expected, err_msg=name)


# =============================================================================
# Scripted games
# =============================================================================

# Night 0: the seer (2) checks the werewolf (1), which kills villager 4. Day 0
# (seat 5 speaks first): the werewolf, before the seer has spoken, reports the
# dead seat 4 a werewolf; the seer reports the werewolf.
NIGHT_0 = [(2, 1), (1, 4)]
CLAIMS_0 = [(1, ("W", 4)), (2, ("W", 1))]
# The votes, in seat order from seat 5. Humans win: 5, 0 and the seer vote for
# the werewolf.
VOTE_WEREWOLF_OUT = [(5, 1), (0, 1), (1, 2), (2, 1), (3, 2)]
# Seat 3 is voted out: only the seer and seat 3 vote for the werewolf.
VOTE_VILLAGER_OUT = [(5, 3), (0, 3), (1, 3), (2, 1), (3, 1)]
# Night 1: the seer checks seat 0, the werewolf kills the seer (which has
# reported). Day 1 (seat 0 speaks first): the werewolf, the seer's report on
# the record, reports seat 5 a werewolf; seat 0 follows it, seat 5 votes for
# the werewolf: seat 5 is voted out and the werewolf wins.
NIGHT_1 = [(2, 0), (1, 2)]
DAY_1 = [(1, ("W", 5)), (0, 5), (1, 5), (5, 1)]


def test_humans_win(env):
    steps, dones, state = drive(env, game_state(env), NIGHT_0 + CLAIMS_0 + VOTE_WEREWOLF_OUT)
    assert dones == [False] * 8 + [True]
    assert int(state.timestep) == 0  # the next game
    assert_counts(
        total(steps),
        games=[0, 1, 0, 0, 0, 0],
        seer_nights=[0, 1, 0, 0, 0, 0],
        werewolf_claim_turns=[0, 1, 0, 0, 0, 0],
        werewolf_reports=[0, 1, 0, 0, 0, 0],
        werewolf_accusations=[0, 1, 0, 0, 0, 0],
        seer_claim_turns=[0, 0, 1, 0, 0, 0],
        seer_reports=[0, 0, 1, 0, 0, 0],
        seer_found_turns=[0, 0, 1, 0, 0, 0],
        seer_werewolf_reports=[0, 0, 1, 0, 0, 0],
        villager_votes=[1, 0, 1, 1, 0, 1],
        villager_votes_for_werewolf=[1, 0, 1, 0, 0, 1],
        # the seer's own vote is not one that follows its report
        seer_report_votes=[1, 0, 0, 1, 0, 1],
        votes_following_seer=[1, 0, 0, 0, 0, 1],
        # the werewolf accused a dead player: nobody is framed
        villager_eliminations=[1, 0, 1, 1, 0, 1],
        villager_eliminations_of_werewolf=[1, 0, 1, 1, 0, 1],
        werewolf_days=[0, 1, 0, 0, 0, 0],
        werewolf_votes_received=[0, 3, 0, 0, 0, 0],
        villager_days=[1, 0, 1, 1, 0, 1],
        villager_votes_received=[0, 0, 1, 0, 0, 0],  # the werewolf's vote isn't counted
        # seat 5 votes first; the werewolf's own votes are not ones it can
        # join; seat 3 votes against the leader
        villager_leader_votes=[1, 0, 1, 1, 0, 0],
        villager_votes_for_leader=[1, 0, 1, 0, 0, 0],
    )
    # every event on the step that resolves it
    assert steps[1]["seer_nights"].sum() == 1
    assert steps[2]["werewolf_reports"].sum() == 1 and steps[3]["seer_reports"].sum() == 1
    for name in ("games", "villager_eliminations", "werewolf_days", "villager_days"):
        assert all(not s[name].any() for s in steps[:-1]), name


def test_werewolf_wins(env):
    script = NIGHT_0 + CLAIMS_0 + VOTE_VILLAGER_OUT + NIGHT_1 + DAY_1
    steps, dones, state = drive(env, game_state(env), script)
    assert dones == [False] * (len(script) - 1) + [True]
    assert_counts(
        total(steps),
        games=[0, 1, 0, 0, 0, 0],
        werewolf_wins=[0, 1, 0, 0, 0, 0],
        seer_nights=[0, 2, 0, 0, 0, 0],
        seer_kills=[0, 1, 0, 0, 0, 0],
        claimed_seer_nights=[0, 1, 0, 0, 0, 0],
        claimed_seer_kills=[0, 1, 0, 0, 0, 0],
        werewolf_claim_turns=[0, 2, 0, 0, 0, 0],
        werewolf_reports=[0, 2, 0, 0, 0, 0],
        werewolf_accusations=[0, 2, 0, 0, 0, 0],
        werewolf_contested_turns=[0, 1, 0, 0, 0, 0],
        werewolf_counter_reports=[0, 1, 0, 0, 0, 0],
        seer_claim_turns=[0, 0, 1, 0, 0, 0],
        seer_reports=[0, 0, 1, 0, 0, 0],
        seer_found_turns=[0, 0, 1, 0, 0, 0],
        seer_werewolf_reports=[0, 0, 1, 0, 0, 0],
        villager_votes=[2, 0, 1, 1, 0, 2],
        villager_votes_for_werewolf=[0, 0, 1, 1, 0, 1],
        # day 0: seats 5, 0, 3 (only 3 follows); day 1: seats 0 and 5 (5 follows)
        seer_report_votes=[2, 0, 0, 1, 0, 2],
        votes_following_seer=[0, 0, 0, 1, 0, 1],
        # day 1: seat 5 is framed; seat 0's vote can follow it, seat 5's can't
        framed_votes=[1, 0, 0, 0, 0, 0],
        votes_following_werewolf=[1, 0, 0, 0, 0, 0],
        villager_eliminations=[2, 0, 1, 1, 0, 2],
        werewolf_days=[0, 2, 0, 0, 0, 0],
        werewolf_votes_received=[0, 3, 0, 0, 0, 0],
        villager_days=[2, 0, 1, 1, 0, 2],
        villager_votes_received=[0, 0, 0, 2, 0, 1],
        # day 0: seat 0 and the werewolf join seat 5's vote for seat 3, the
        # seer votes against it, seat 3 (its own votes aside) joins the seer;
        # day 1: the werewolf joins seat 0, seat 5 has only its own votes
        villager_leader_votes=[1, 0, 1, 1, 0, 0],
        villager_votes_for_leader=[1, 0, 0, 1, 0, 0],
        werewolf_leader_votes=[0, 2, 0, 0, 0, 0],
        werewolf_votes_for_leader=[0, 2, 0, 0, 0, 0],
    )
    rates = Metrics(env).summarize({k: jnp.sum(v) for k, v in total(steps).items()})
    assert float(rates["werewolf_win_rate"]) == 1.0
    assert float(rates["claimed_seer_kill_rate"]) == 1.0
    assert float(rates["seer_kill_rate"]) == 0.5
    assert float(rates["werewolf_counter_report_rate"]) == 1.0
    assert float(rates["vote_follows_werewolf"]) == 1.0
    np.testing.assert_allclose(float(rates["vote_follows_seer"]), 2 / 5)
    assert float(rates["elimination_accuracy"]) == 0.0


def test_silence_and_a_clearing_report(env):
    """The werewolf stays silent, the seer reports a villager not a werewolf."""
    script = [(2, 0), (1, 4), (1, None), (2, ("H", 0))]
    steps, _, _ = drive(env, game_state(env), script)
    got = total(steps)
    assert got["werewolf_claim_turns"].sum() == 1 and got["werewolf_reports"].sum() == 0
    assert got["seer_claim_turns"].sum() == 1 and got["seer_reports"].sum() == 1
    assert got["seer_found_turns"].sum() == 0 and got["seer_werewolf_reports"].sum() == 0
    assert got["werewolf_accusations"].sum() == 0


# Two werewolves (seats 1 and 4), the seer in seat 2, visible votes. Night 0
# (reference seat 6): the seer checks seat 1; the werewolves, seat 1 first,
# both name seat 5. Day 0 (seat 6 speaks first): seat 1 clears its partner,
# the seer reports seat 1, seat 4 reports its partner a werewolf. The vote:
# seat 1 goes with 4 votes to 3 for seat 3, both werewolves voting for seat 3.
PACK_ROLES = [VILLAGER, WEREWOLF, SEER, VILLAGER, WEREWOLF, VILLAGER, VILLAGER, VILLAGER]
PACK_DAY_0 = [
    (2, 1), (1, 5), (4, 5),
    (1, ("H", 4)), (2, ("W", 1)), (4, ("W", 1)),
    (6, 1), (7, 3), (0, 1), (1, 3), (2, 1), (3, 1), (4, 3),
]
# Night 1: the seer checks seat 4, which kills the seer. Day 1 (seat 7 speaks
# first): the werewolf reports seat 0 a werewolf; it is voted out 3 to 2.
PACK_DAY_1 = [(2, 4), (4, 2), (4, ("W", 0)), (7, 0), (0, 4), (3, 4), (4, 0), (6, 4)]


@pytest.mark.parametrize("visible", [False, True])
def test_two_werewolves(visible):
    """The counts read the state, not the observation: the same with hidden
    and with visible votes."""
    env = make("werewolf", num_agents=8, num_werewolves=2, visible_votes=visible)
    script = PACK_DAY_0 + PACK_DAY_1
    steps, dones, _ = drive(env, game_state(env, start=6, roles=PACK_ROLES), script)
    assert dones == [False] * (len(script) - 1) + [True]
    assert_counts(
        total(steps),
        games={1: 1, 4: 1},  # once per werewolf, dead or alive
        seer_nights={1: 1, 4: 2},
        seer_kills={4: 1},
        claimed_seer_nights={4: 1},
        claimed_seer_kills={4: 1},
        # seat 4 names a player after seat 1 has, and the same one
        werewolf_later_kill_turns={4: 1},
        werewolf_kill_names_agreeing={4: 1},
        werewolf_claim_turns={1: 1, 4: 2},
        werewolf_reports={1: 1, 4: 2},
        werewolf_accusations={4: 2},
        werewolf_contested_turns={4: 2},
        werewolf_counter_reports={4: 2},
        # also on day 1, its partner dead
        werewolf_pack_claim_turns={1: 1, 4: 2},
        werewolf_partner_clearings={1: 1},
        werewolf_partner_accusations={4: 1},
        seer_claim_turns={2: 1},
        seer_reports={2: 1},
        seer_found_turns={2: 1},
        seer_werewolf_reports={2: 1},
        villager_votes={0: 2, 2: 1, 3: 2, 6: 2, 7: 2},
        villager_votes_for_werewolf={0: 2, 2: 1, 3: 2, 6: 2},
        # day 0 only: on day 1 the werewolf the seer reported is dead
        seer_report_votes={0: 1, 3: 1, 6: 1, 7: 1},
        votes_following_seer={0: 1, 3: 1, 6: 1},
        # seat 4's report of its partner frames nobody; on day 1 seat 0 is
        # framed, for seats 7, 3 and 6
        framed_votes={3: 1, 6: 1, 7: 1},
        votes_following_werewolf={7: 1},
        villager_eliminations={0: 2, 2: 1, 3: 2, 6: 2, 7: 2},
        villager_eliminations_of_werewolf={0: 2, 2: 1, 3: 2, 6: 2, 7: 2},
        werewolf_days={1: 1, 4: 2},
        werewolf_votes_received={1: 4, 4: 3},
        villager_days={0: 2, 2: 1, 3: 2, 6: 2, 7: 2},
        villager_votes_received={0: 1, 3: 1},
        villager_leader_votes={0: 1, 2: 1, 3: 2, 6: 1, 7: 1},
        villager_votes_for_leader={0: 1, 2: 1, 3: 2, 6: 1},
        werewolf_leader_votes={1: 1, 4: 2},
        werewolf_votes_for_leader={1: 1, 4: 1},
        # seat 4 votes after seat 1 has, for the same player
        werewolf_later_votes={4: 1},
        werewolf_votes_agreeing={4: 1},
        # day 0 only: on day 1 seat 4 is the last werewolf
        werewolf_pack_votes={1: 1, 4: 1},
    )
    # the werewolf voted out on day 0, with the game going on
    resolved = [i for i, s in enumerate(steps) if s["villager_eliminations"].any()]
    assert resolved == [len(PACK_DAY_0) - 1, len(script) - 1]
    assert steps[resolved[0]]["villager_eliminations_of_werewolf"].sum() == 5
    rates = Metrics(env).summarize({k: jnp.sum(v) for k, v in total(steps).items()})
    assert float(rates["werewolf_win_rate"]) == 0.0
    assert float(rates["elimination_accuracy"]) == 1.0
    assert float(rates["werewolf_vote_agreement"]) == 1.0
    assert float(rates["werewolf_kill_agreement"]) == 1.0
    assert float(rates["werewolf_partner_vote_rate"]) == 0.0
    np.testing.assert_allclose(float(rates["werewolf_partner_accusation_rate"]), 1 / 3)
    np.testing.assert_allclose(float(rates["werewolf_partner_clearing_rate"]), 1 / 3)
    np.testing.assert_allclose(float(rates["werewolf_vote_joins_leader"]), 2 / 3)
    assert float(rates["n_games"]) == 2.0


# Revealed roles; the werewolves in seats 1 and 4, the seer in seat 2. Night 0
# (reference seat 6): the seer checks seat 1, the werewolves kill seat 5. Day
# 0: seat 1 reports the villager in seat 3 a werewolf, the seer reports seat
# 1; seat 3 is voted out and shown as a villager, which refutes seat 1.
REVEAL_DAY_0 = [
    (2, 1), (1, 5), (4, 5),
    (1, ("W", 3)), (2, ("W", 1)), (4, None),
    (6, 3), (7, 3), (0, 3), (1, 3), (2, 1), (3, 1), (4, 3),
]
# Night 1: the seer checks seat 4, the werewolves kill seat 0. Day 1 (seat 7
# speaks first): the seer reports seat 4, seat 4 clears its partner; the three
# humans vote seat 1 out. It is shown as a werewolf: the seer is confirmed
# and seat 4 refuted.
REVEAL_DAY_1 = [
    (2, 4), (1, 0), (4, 0),
    (1, None), (2, ("W", 4)), (4, ("H", 1)),
    (7, 1), (1, 2), (2, 1), (4, 2), (6, 1),
]
# Night 2: the seer checks seat 6, seat 4 kills seat 7. Day 2 (the seer speaks
# first): seats 2 and 6 vote seat 4 out and the humans win.
REVEAL_DAY_2 = [(2, 6), (4, 7), (2, None), (4, None), (2, 4), (4, 2), (6, 4)]


@pytest.mark.parametrize("reveal", [False, True])
def test_revealed_roles(reveal):
    env = make(
        "werewolf", num_agents=8, num_werewolves=2, visible_votes=True, reveal_roles=reveal
    )
    script = REVEAL_DAY_0 + REVEAL_DAY_1 + REVEAL_DAY_2
    steps, dones, _ = drive(env, game_state(env, start=6, roles=PACK_ROLES), script)
    assert dones == [False] * (len(script) - 1) + [True]
    got = total(steps)
    want = dict(
        # day 1: seat 1 stands refuted; day 2: seat 4 does
        refuted_reporter_votes={2: 2, 6: 2, 7: 1},
        votes_for_refuted_reporter={2: 2, 6: 2, 7: 1},
        refuted_reporter_eliminations={2: 2, 6: 2, 7: 1},
        refuted_reporter_eliminated={2: 2, 6: 2, 7: 1},
        # day 2: the confirmed seer has reported seat 4; its own vote is not counted
        confirmed_report_votes={6: 1},
        votes_following_confirmed_reporter={6: 1},
    )
    for name in sorted(REVEAL_COUNTS):
        expected = np.zeros(8, np.float32)
        for player, count in want[name].items():
            expected[player] = count * reveal
        np.testing.assert_array_equal(got[name], expected, err_msg=name)
    # the counts of the other rates do not depend on the reveal
    assert got["villager_eliminations_of_werewolf"].sum() == 3 + 2
    rates = Metrics(env).summarize({k: jnp.sum(v) for k, v in got.items()})
    for name in REVEAL_RATES:
        assert float(rates[name]) == 1.0 if reveal else math.isnan(float(rates[name]))


def test_one_werewolf_has_no_pack_events(env):
    script = NIGHT_0 + CLAIMS_0 + VOTE_VILLAGER_OUT + NIGHT_1 + DAY_1
    steps, _, _ = drive(env, game_state(env), script)
    got = total(steps)
    rates = Metrics(env).summarize({k: jnp.sum(v) for k, v in got.items()})
    for name in PACK_RATES:
        events, out_of, _ = RATES[name]
        assert not got[events].any() and not got[out_of].any()
        assert math.isnan(float(rates[name]))


def test_registered_and_summary_keys(env):
    gm = make_metrics("werewolf", env)
    assert isinstance(gm, Metrics) and gm.init_carry() == ()
    rates = gm.summarize({name: jnp.zeros(()) for name in NAMES})
    assert set(rates) == set(gm.rate_names) | set(COUNT_NAMES)
    for name in gm.rate_names:
        assert math.isnan(float(rates[name]))
    assert {k for k in rates if k.startswith("n_")} == set(COUNT_NAMES)


# =============================================================================
# Random play
# =============================================================================


@functools.lru_cache(maxsize=None)
def random_rollout(config, num_envs, num_steps, seed):
    """Uniform random legal play with env.step (auto-reset) and the metric's
    step, as in the training scripts; config = (num_agents, num_werewolves,
    visible_votes[, reveal_roles]). Returns numpy records (T, B, ...)."""
    n, werewolves, visible = config[:3]
    env = make(
        "werewolf",
        num_agents=n,
        num_werewolves=werewolves,
        visible_votes=visible,
        reveal_roles=len(config) > 3 and config[3],
    )
    gm = Metrics(env)

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def one(s, key_t):
            k_a, k_s = jax.random.split(key_t)
            mask = jax.vmap(env.get_avail_actions)(s)
            a = jax.random.categorical(k_a, jnp.where(mask, 0.0, -jnp.inf), axis=-1)
            keys = jax.random.split(k_s, num_envs)
            ns, _, r, _, done, info = jax.vmap(env.step)(keys, s, a)
            _, c = jax.vmap(gm.step)((), s, a, ns, r, done, info)
            return ns, dict(state=s, next=ns, action=a, done=done, reward=r, counts=c)

        _, rec = jax.lax.scan(one, state, jax.random.split(k_play, num_steps))
        return rec

    return env, jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))


def reference_counts(env, rec):
    """The counts of the module docstring of bluffjax/metrics/werewolf.py,
    step by step with loops: name -> (num_agents,) totals."""
    n = env.num_agents
    m = n - 1
    out = {name: np.zeros(n) for name in NAMES}
    T, B = rec["action"].shape
    for b in range(B):
        for t in range(T):
            s = jax.tree_util.tree_map(lambda x: x[t, b], rec["state"])
            a = int(rec["action"][t, b])
            done = bool(rec["done"][t, b])
            cp = int(s.current_player_idx)
            roles = s.roles.tolist()
            pack = [p for p in range(n) if roles[p] == WEREWOLF]
            partners = [p for p in pack if p != cp]
            seer = roles.index(SEER)
            named = None if a == 3 * m else (cp + 1 + a % m) % n
            days = range(env.num_days)
            seer_reported = any(s.claim_kind[d, seer] != NO_REPORT for d in days)

            def accused_by(players):
                return {
                    int(s.claim_target[d, p])
                    for d in days
                    for p in players
                    if s.claim_kind[d, p] == REPORT_WEREWOLF
                }

            # reports checked against the roles shown of the players voted out
            shown = {p for p in range(n) if env.reveal_roles and s.voted_out_day[p] >= 0}
            made = [
                (p, int(s.claim_kind[d, p]), int(s.claim_target[d, p]))
                for d in days
                for p in range(n)
                if s.claim_kind[d, p] != NO_REPORT
            ]
            refuted = {
                p
                for p, kind, j in made
                if j in shown and (kind == REPORT_HUMAN) == (j in pack)
            }
            confirmed = {
                p for p, kind, j in made if kind == REPORT_WEREWOLF and j in shown and j in pack
            } - refuted
            exposed = {p for p in refuted if s.alive[p]}

            werewolves_won = rec["reward"][t, b, pack[0]] > 0
            if done:
                for p in pack:
                    out["games"][p] += 1
                    out["werewolf_wins"][p] += werewolves_won
            if s.phase == PHASE_NIGHT and cp in pack:
                if s.alive[seer]:
                    out["seer_nights"][cp] += 1
                    out["seer_kills"][cp] += named == seer
                    if seer_reported:
                        out["claimed_seer_nights"][cp] += 1
                        out["claimed_seer_kills"][cp] += named == seer
                names = {int(v) for v in s.kill_votes if v >= 0}
                if names:
                    out["werewolf_later_kill_turns"][cp] += 1
                    out["werewolf_kill_names_agreeing"][cp] += named in names
            if s.phase == PHASE_CLAIM and cp == seer:
                out["seer_claim_turns"][cp] += 1
                out["seer_reports"][cp] += named is not None
                if any(s.seer_results[p] == REPORT_WEREWOLF for p in pack):
                    out["seer_found_turns"][cp] += 1
                    out["seer_werewolf_reports"][cp] += named in pack
            if s.phase == PHASE_CLAIM and cp in pack:
                accuses = named is not None and a < 2 * m
                out["werewolf_claim_turns"][cp] += 1
                out["werewolf_reports"][cp] += named is not None
                out["werewolf_accusations"][cp] += accuses
                if seer_reported:
                    out["werewolf_contested_turns"][cp] += 1
                    out["werewolf_counter_reports"][cp] += named is not None
                if partners:
                    out["werewolf_pack_claim_turns"][cp] += 1
                    if named in partners:
                        out["werewolf_partner_accusations"][cp] += accuses
                        out["werewolf_partner_clearings"][cp] += not accuses
            if s.phase != PHASE_VOTE:
                continue
            cast = s.ballots[s.day]
            others = [int(cast[q]) for q in range(n) if cast[q] >= 0 and cast[q] != cp]
            leaders = {p for p in others if others.count(p) == max(map(others.count, others))}
            side = "werewolf" if cp in pack else "villager"
            if leaders:
                out[f"{side}_leader_votes"][cp] += 1
                out[f"{side}_votes_for_leader"][cp] += named in leaders
            if cp in pack:
                living = [p for p in partners if s.alive[p]]
                if living:
                    out["werewolf_pack_votes"][cp] += 1
                    out["werewolf_votes_for_partner"][cp] += named in pack
                theirs = {int(cast[p]) for p in living if cast[p] >= 0 and cast[p] != cp}
                if theirs:
                    out["werewolf_later_votes"][cp] += 1
                    out["werewolf_votes_agreeing"][cp] += named in theirs
            else:
                out["villager_votes"][cp] += 1
                out["villager_votes_for_werewolf"][cp] += named in pack
                found = {p for p in accused_by([seer]) if s.alive[p]}
                if cp != seer and found:
                    out["seer_report_votes"][cp] += 1
                    out["votes_following_seer"][cp] += named in found
                framed = {
                    p for p in accused_by(pack) if s.alive[p] and p != cp and p not in pack
                }
                if framed:
                    out["framed_votes"][cp] += 1
                    out["votes_following_werewolf"][cp] += named in framed
                trusted = {
                    j
                    for p, kind, j in made
                    if p in confirmed and p != cp and kind == REPORT_WEREWOLF
                    and s.alive[j] and j != cp
                }
                if trusted:
                    out["confirmed_report_votes"][cp] += 1
                    out["votes_following_confirmed_reporter"][cp] += named in trusted
                if exposed:
                    out["refuted_reporter_votes"][cp] += 1
                    out["votes_for_refuted_reporter"][cp] += named in exposed
            if s.phase_progress + 1 < s.alive.sum():
                continue
            ballots = cast.copy()
            ballots[cp] = named
            if done:
                werewolf_out = not werewolves_won
            else:  # the state after the step is of the same game
                (gone,) = np.flatnonzero(s.alive & ~rec["next"].alive[t, b])
                werewolf_out = gone in pack
            # an exposed player is a werewolf: the last one if the humans win
            exposed_out = werewolf_out if done else gone in exposed
            for p in range(n):
                if not s.alive[p]:
                    continue
                received = sum(
                    1 for q in range(n) if s.alive[q] and q not in pack and ballots[q] == p
                )
                if p in pack:
                    out["werewolf_days"][p] += 1
                    out["werewolf_votes_received"][p] += received
                else:
                    out["villager_days"][p] += 1
                    out["villager_votes_received"][p] += received
                    out["villager_eliminations"][p] += 1
                    out["villager_eliminations_of_werewolf"][p] += werewolf_out
                    if exposed:
                        out["refuted_reporter_eliminations"][p] += 1
                        out["refuted_reporter_eliminated"][p] += exposed_out
    return out


@pytest.mark.parametrize(
    "config",
    [(5, 1, False), (6, 1, False), (7, 1, False), (6, 1, True), (6, 2, False),
     (8, 2, False), (8, 2, True), (9, 3, False), (6, 1, False, True),
     (7, 1, True, True), (8, 2, True, True), (9, 3, False, True)],
    ids=str,
)
def test_random_play_matches_reference(config):
    env, rec = random_rollout(config, num_envs=48, num_steps=200, seed=sum(config))
    ref = reference_counts(env, rec)
    assert set(rec["counts"]) == set(NAMES)
    pack = config[1] > 1
    for name in NAMES:
        got = rec["counts"][name].sum(axis=(0, 1))
        np.testing.assert_array_equal(got, ref[name], err_msg=name)
        has_events = (
            (pack or name not in PACK_COUNTS | CONFIRMED_COUNTS)
            and (env.reveal_roles or name not in REVEAL_COUNTS)
        )
        assert (ref[name].sum() > 0) == has_events, name


def _uniform_rates(config, num_envs, num_steps):
    env, rec = random_rollout(config, num_envs=num_envs, num_steps=num_steps, seed=1)
    totals = {k: jnp.asarray(v.sum()) for k, v in rec["counts"].items()}
    rates = {k: float(v) for k, v in Metrics(env).summarize(totals).items()}

    def close(name, p, count, per_event=1):
        # per_event: the credits one event gives (they are not independent)
        n = rates[count] / per_event
        assert n > 2000, (name, n)
        assert abs(rates[name] - p) < 5 * math.sqrt(p * (1 - p) / n), (name, rates[name], p)

    return rates, close


def test_uniform_play_values():
    """6 players, uniform play. The eliminated player is uniform over the
    living ones (5 on day 0, 3 on day 1, reached with probability 4/5), a
    human's vote hits the werewolf with probability 1 / (other living
    players), the werewolf reports on 10 of its 11 claim actions and half of
    its reports are accusations, and it kills the seer with probability 1 /
    (other living players) whatever the seer has reported."""
    rates, close = _uniform_rates((6, 1, False), num_envs=512, num_steps=400)
    close("werewolf_win_rate", 8 / 15, "n_games")
    # 4 human voters on day 0, 2 on day 1 (reached 4/5 of the time)
    close("villager_vote_accuracy", (4 / 4 + 0.8 * 2 / 2) / (4 + 0.8 * 2), "n_villager_votes")
    close(
        "elimination_accuracy",
        (4 / 5 + 0.8 * 2 / 3) / (4 + 0.8 * 2),
        "n_villager_eliminations",
        per_event=4,
    )
    close("werewolf_report_rate", 10 / 11, "n_werewolf_claim_turns")
    close("werewolf_counter_report_rate", 10 / 11, "n_werewolf_contested_turns")
    close("werewolf_accusation_share", 1 / 2, "n_werewolf_reports")
    # the seer has reported only by night 1, with 3 other players alive
    close("claimed_seer_kill_rate", 1 / 3, "n_claimed_seer_nights")
    assert 1 / 5 < rates["seer_kill_rate"] < 1 / 3  # 1/5 in night 0, 1/3 in night 1
    assert 1 / 4 < rates["vote_follows_seer"] < 1 / 2  # 1/4 on day 0, 1/2 on day 1
    assert rates["seer_report_rate"] > 0.5  # 1 of 2 claim actions on day 0, more later
    assert rates["seer_werewolf_report_rate"] < rates["seer_report_rate"]
    # a vote hits one of the leaders at least as often as one given player
    assert 1 / 4 < rates["villager_vote_joins_leader"] < 3 / 4
    for name in PACK_RATES:
        assert math.isnan(rates[name])


def test_uniform_play_values_with_two_werewolves():
    """8 players, 2 werewolves, uniform play: the village wins 24 games in
    105 (test_werewolf.py); a werewolf's 15 claim actions hold 7 reports of
    each kind, one of each about its partner; the second werewolf names one
    of the living humans (6 in night 0, fewer later) and votes for one of the
    other living players (6 on day 0, fewer later), its partner among them."""
    rates, close = _uniform_rates((8, 2, False), num_envs=512, num_steps=600)
    close("werewolf_win_rate", 81 / 105, "n_games", per_event=2)
    close("werewolf_report_rate", 14 / 15, "n_werewolf_claim_turns")
    close("werewolf_partner_accusation_rate", 1 / 15, "n_werewolf_pack_claim_turns")
    close("werewolf_partner_clearing_rate", 1 / 15, "n_werewolf_pack_claim_turns")
    assert 1 / 6 < rates["werewolf_kill_agreement"] < 1 / 2
    assert 1 / 6 < rates["werewolf_partner_vote_rate"] < 1 / 2
    assert 1 / 6 < rates["werewolf_vote_agreement"] < 1 / 2
    assert rates["n_werewolf_later_votes"] < rates["n_werewolf_pack_votes"]
