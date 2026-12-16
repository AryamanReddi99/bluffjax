"""Kemps (bluffjax/environments/kemps): its rules, the rank-free observation
and actions, its scripted players (bluffjax/agents/kemps_heuristic.py) and
its metrics (bluffjax/metrics/kemps.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.agents.kemps_heuristic import SYMBOL_FOUR, make_kemps_heuristic
from bluffjax.environments.kemps import Kemps, KempsState
from bluffjax.environments.kemps.kemps import GAME, PREGAME, SIGNAL
from bluffjax.examples.kemps.kemps_common import by_team, keyless, play_metrics, scripted
from bluffjax.metrics import make_metrics
from bluffjax.metrics.kemps import Metrics, entropy_bits, mutual_information_bits
from bluffjax.registration import make

SOLO = Kemps(num_teams=1, call_about="self")  # one pair, each calls its own hand
PAIR = Kemps(num_teams=1)  # one pair, each calls its partner's hand
FULL = Kemps()  # two pairs
COLLECT = Kemps(num_teams=1, comm_dim=0, call_about="self")  # no signal steps
SILENT_FULL = Kemps(comm_dim=0)
ENVS = [
    SOLO,
    PAIR,
    FULL,
    COLLECT,
    SILENT_FULL,
    Kemps(num_ranks=13, num_pregame_steps=2, pregame_vocab=8, comm_dim=2, sweep_after=2),
    Kemps(num_teams=1, num_ranks=6, num_pregame_steps=0, step_limit=7),
]
PASS, KEMPS, STOP = FULL.action_pass, FULL.action_kemps, FULL.action_stop  # the same in every env
SYMBOL, TOKEN = FULL.signal_offset, FULL.pregame_offset  # of the envs with four symbols


def make_state(
    env: Kemps,
    hands: list[list[int]],
    center: list[int],
    stock: list[int] | None = None,
    center_age: int = 0,
    signals: tuple[int, ...] | None = None,
    tokens: list[list[int]] | None = None,
    step: int = GAME,
) -> KempsState:
    """A state from the ranks of the cards; by default at the first game step,
    with the rest of the deck as the stock, in rank order."""

    def counts(ranks: list[int]) -> jnp.ndarray:
        return jnp.bincount(jnp.asarray(ranks, dtype=jnp.int32), length=env.num_ranks)

    n = env.num_agents
    hand_counts = jnp.stack([counts(hand) for hand in hands])
    if stock is None:
        left = 4 - np.asarray(hand_counts.sum(axis=0) + counts(center))
        stock = np.repeat(np.arange(env.num_ranks), left).tolist()
    if tokens is None:
        tokens = [[0] * env.num_pregame_steps] * n
    timestep = {
        PREGAME: 0,
        SIGNAL: env.num_pregame_steps,
        GAME: env.num_pregame_steps + env.steps_per_game_step - 1,
    }[step]
    return KempsState(
        hand_counts=hand_counts,
        center_counts=counts(center),
        stock=jnp.asarray(stock, dtype=jnp.int32),
        center_age=jnp.int32(center_age),
        pregame_tokens=jnp.asarray(tokens, dtype=jnp.int32).reshape(n, env.num_pregame_steps),
        signals=jnp.asarray((-1,) * n if signals is None else signals, dtype=jnp.int32),
        absorbing=jnp.zeros(n, dtype=bool),
        done=False,
        timestep=timestep,
    )


def step(env: Kemps, state: KempsState, action: list[int], order: tuple | None = None) -> tuple:
    order = tuple(range(env.num_agents)) if order is None else order
    return env._step_in_order(state, jnp.asarray(action), jnp.asarray(order), jax.random.PRNGKey(0))


def random_play(env: Kemps, num_envs: int, num_steps: int, seed: int, call_prob: float):
    """(state, obs, avail, action, reward, done, absorbing) at every step of
    auto-resetting play: uniformly random legal actions, a declaration with
    probability `call_prob` at a game step."""
    calls = jnp.zeros(env.num_actions, dtype=bool).at[jnp.array([KEMPS, STOP])].set(True)

    @jax.jit
    def run(key):
        k_reset, k_play = jax.random.split(key)
        state, obs = jax.vmap(env.reset)(jax.random.split(k_reset, num_envs))

        def one(c, k):
            state, obs = c
            k_act, k_which, k_call, k_step = jax.random.split(k, 4)
            avail = jax.vmap(env.get_avail_actions)(state)
            action = jax.random.categorical(k_act, jnp.where(avail & ~calls, 0.0, -jnp.inf))
            which = jax.random.categorical(k_which, jnp.where(avail & calls, 0.0, -jnp.inf))
            call = jax.random.bernoulli(k_call, call_prob, action.shape)
            action = jnp.where(call & (avail & calls).any(axis=-1), which, action)
            nxt, nobs, reward, absorbing, done, _ = jax.vmap(env.step)(
                jax.random.split(k_step, num_envs), state, action
            )
            return (nxt, nobs), (state, obs, avail, action, reward, done, absorbing)

        return jax.lax.scan(one, (state, obs), jax.random.split(k_play, num_steps))[1]

    return jax.tree_util.tree_map(np.asarray, run(jax.random.PRNGKey(seed)))


# ----------------------------------------------------------------------------
# Sizes and the deal
# ----------------------------------------------------------------------------


def test_sizes():
    assert (FULL.num_agents, FULL.num_actions, FULL.obs_dim, FULL.horizon) == (4, 27, 94, 21)
    # the same network plays every rung: one team changes neither size
    for env in (SOLO, PAIR):
        assert (env.num_agents, env.num_actions, env.obs_dim, env.horizon) == (2, 27, 94, 21)
    # without a signal channel there are no signal steps and no symbols
    assert (COLLECT.num_actions, COLLECT.obs_dim, COLLECT.horizon) == (23, 78, 11)
    with pytest.raises(ValueError):
        Kemps(num_teams=3)
    with pytest.raises(ValueError):
        Kemps(num_ranks=5)  # two teams: a stock of 0 cards
    with pytest.raises(ValueError):
        Kemps(num_teams=1, num_ranks=3)
    with pytest.raises(ValueError):
        Kemps(call_about="team")
    with pytest.raises(ValueError):
        Kemps(sweep_after=0)
    with pytest.raises(ValueError):
        Kemps(step_limit=0)


def test_partners_sit_opposite():
    np.testing.assert_array_equal(FULL.partner, [2, 3, 0, 1])
    np.testing.assert_array_equal(FULL.team, [0, 1, 0, 1])
    np.testing.assert_array_equal(FULL.seen_seats, [[0, 2, 1, 3], [1, 3, 2, 0], [2, 0, 3, 1], [3, 1, 0, 2]])
    np.testing.assert_array_equal(PAIR.partner, [1, 0])
    np.testing.assert_array_equal(PAIR.team, [0, 0])


@pytest.mark.parametrize("env", ENVS)
def test_deal(env):
    states, obs = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 200))
    assert obs.shape == (200, env.num_agents, env.obs_dim)
    assert (states.hand_counts.sum(axis=-1) == 4).all()
    assert (states.center_counts.sum(axis=-1) == 4).all()
    stock = jax.vmap(env._rank_counts)(states.stock)
    assert (states.hand_counts.sum(axis=1) + states.center_counts + stock == 4).all()
    assert states.stock.shape == (200, 4 * env.num_ranks - 4 * env.num_agents - 4)
    assert len(np.unique(np.asarray(states.hand_counts), axis=0)) > 150  # shuffled


# ----------------------------------------------------------------------------
# Groups, observation and legal actions
# ----------------------------------------------------------------------------

# Player 0 holds a pair of 0s; player 1 two pairs.
EXAMPLE = dict(hands=[[0, 0, 1, 2], [3, 3, 4, 4]], center=[0, 1, 3, 5])
ONE, TWO = [1, 0, 0, 0], [0, 1, 0, 0]  # copies of a group
OTHER_0, OTHER_1, OTHER_2 = [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]  # copies on the other side
# Two teams: seat 0 holds four of a kind.
TABLE = dict(hands=[[0, 0, 0, 0], [1, 1, 2, 3], [2, 2, 3, 4], [4, 4, 5, 5]], center=[1, 3, 6, 7])


def test_groups_are_ordered_by_value():
    hand, center = PAIR._groups(make_state(PAIR, **EXAMPLE))
    # hand: fewest held, then fewest in the centre
    np.testing.assert_array_equal(hand, [[2, 1, 0, -1], [4, 3, -1, -1]])
    # centre: most held, then most in the centre, then lowest rank
    np.testing.assert_array_equal(center, [[0, 1, 3, 5], [3, 0, 1, 5]])


def test_observation_of_an_example():
    state = make_state(PAIR, **EXAMPLE, center_age=1, signals=(2, 1), tokens=[[3], [0]])
    obs = np.asarray(PAIR.obs_from_state(state))
    assert set(np.unique(obs)) <= {0.0, 1.0}
    expected_0 = (
        # hand groups: copies held, copies in the centre
        ONE + OTHER_0  # the 2
        + ONE + OTHER_1  # the 1, also in the centre
        + TWO + OTHER_1  # the pair of 0s
        + [0] * 8
        # centre groups: copies in the centre, copies held
        + ONE + OTHER_2  # the 0 it holds a pair of
        + ONE + OTHER_1
        + ONE + OTHER_0
        + ONE + OTHER_0
        + [0, 1, 0]  # one game step played on this centre
        + [0, 0, 1]  # a game step is next
        + [0, 0, 0, 1]  # own pre-game token
        + [1, 0, 0, 0]  # the partner's
        + [0, 0, 1, 0]  # own latest symbol
        + [0, 1, 0, 0]  # the partner's
        + [0] * 8  # no opponents
    )
    np.testing.assert_array_equal(obs[0], expected_0)
    # the partner sees the same clock and step type, and tokens and symbols swapped
    np.testing.assert_array_equal(obs[1, 64:70], obs[0, 64:70])
    np.testing.assert_array_equal(obs[1, 70:78], [1, 0, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(obs[1, 78:], [0, 1, 0, 0, 0, 0, 1, 0] + [0] * 8)
    # its hand: two groups of two; the pair of 4s (none in the centre) first
    np.testing.assert_array_equal(obs[1, :16], TWO + OTHER_0 + TWO + OTHER_1)
    assert not obs[1, 16:32].any()


def test_everybody_sees_the_symbols_and_only_the_pair_its_tokens():
    state = make_state(FULL, **TABLE, signals=(0, 1, 2, 3), tokens=[[0], [1], [2], [3]])
    obs = np.asarray(FULL.obs_from_state(state))
    eye = np.eye(4)
    for seat, seen in enumerate([[0, 2, 1, 3], [1, 3, 2, 0], [2, 0, 3, 1], [3, 1, 0, 2]]):
        # own, partner's, then the opponents' in seat order after the observer
        np.testing.assert_array_equal(obs[seat, 78:].reshape(4, 4), eye[seen])
        np.testing.assert_array_equal(obs[seat, 70:78].reshape(2, 4), eye[seen[:2]])
    # an opponent's token changes nothing a player sees
    other = state.replace(pregame_tokens=state.pregame_tokens.at[1, 0].set(0))
    changed = (np.asarray(FULL.obs_from_state(other)) != obs).any(axis=1)
    np.testing.assert_array_equal(changed, [False, True, False, True])


def test_the_deal_is_hidden_until_the_pregame_steps_are_over():
    state = make_state(FULL, **TABLE, tokens=[[-1]] * 4, step=PREGAME)
    obs = np.asarray(FULL.obs_from_state(state))
    assert not obs[:, :67].any() and not obs[:, 70:].any()
    np.testing.assert_array_equal(obs[:, 67:70], [[1, 0, 0]] * 4)
    assert FULL.step_type(state.timestep) == PREGAME


def test_legal_actions_of_an_example():
    state = make_state(PAIR, **EXAMPLE)
    avail = np.asarray(PAIR.get_avail_actions(state))
    # player 0: hand groups (2, 1, 0), centre groups (0, 1, 3, 5); it can't
    # swap a card for one of the same rank, and has no fourth hand group.
    # With one team there is nobody to call STOP KEMPS on.
    legal_0 = [0, 1, 2, 3, 4, 6, 7, 9, 10, 11, PASS, KEMPS]
    np.testing.assert_array_equal(np.flatnonzero(avail[0]), legal_0)
    # player 1: hand groups (4, 3), centre groups (3, 0, 1, 5)
    np.testing.assert_array_equal(np.flatnonzero(avail[1]), [0, 1, 2, 3, 5, 6, 7, PASS, KEMPS])
    for kind, legal in ((SIGNAL, [19, 20, 21, 22]), (PREGAME, [23, 24, 25, 26])):
        other_step = make_state(PAIR, **EXAMPLE, step=kind)
        avail = np.asarray(PAIR.get_avail_actions(other_step))
        np.testing.assert_array_equal(np.flatnonzero(avail[0]), legal)
        np.testing.assert_array_equal(avail[0], avail[1])
        assert not PAIR.get_avail_actions(other_step.replace(done=True)).any()
    # two teams: anybody may call STOP KEMPS at a game step
    assert FULL.get_avail_actions(make_state(FULL, **TABLE))[:, [PASS, KEMPS, STOP]].all()


@pytest.mark.parametrize("env", ENVS)
def test_observation_and_legal_actions_ignore_the_ranks(env):
    """Renaming the ranks changes neither any observation nor any mask."""
    states, obs, avail, *_ = random_play(env, 64, 3 * env.horizon, 0, 0.02)
    rng = np.random.default_rng(0)
    for _ in range(5):
        new_rank = rng.permutation(env.num_ranks)
        old_rank = np.argsort(new_rank)
        renamed = states.replace(
            hand_counts=states.hand_counts[..., old_rank],
            center_counts=states.center_counts[..., old_rank],
            stock=new_rank[states.stock],
        )
        np.testing.assert_array_equal(jax.vmap(jax.vmap(env.obs_from_state))(renamed), obs)
        np.testing.assert_array_equal(jax.vmap(jax.vmap(env.get_avail_actions))(renamed), avail)


def test_four_of_a_kind_looks_the_same_in_every_rank():
    obs = []
    for rank in (0, 5):
        other = [r for r in range(6) if r != rank]
        state = make_state(COLLECT, [[rank] * 4, other[:4]], other[:4])
        obs.append(np.asarray(COLLECT.obs_from_state(state))[0])
    np.testing.assert_array_equal(obs[0], obs[1])
    assert obs[0][3] == 1  # hand group 0 has four cards


# ----------------------------------------------------------------------------
# Rules
# ----------------------------------------------------------------------------


def test_swap_moves_one_card_each_way():
    state = make_state(COLLECT, **EXAMPLE)
    # player 0 gives its 2 for the 0; player 1 a 4 for the 3
    nxt, _, reward, _, done, _ = step(COLLECT, state, [0, 0])
    np.testing.assert_array_equal(nxt.hand_counts[:, :6], [[3, 1, 0, 0, 0, 0], [0, 0, 0, 3, 1, 0]])
    np.testing.assert_array_equal(nxt.center_counts[:6], [0, 1, 1, 0, 1, 1])
    assert not done and not reward.any() and nxt.center_age == 1 and nxt.timestep == 2


def test_first_player_in_the_order_gets_a_contested_card():
    state = make_state(COLLECT, [[0, 0, 1, 2], [0, 3, 4, 5]], [0, 1, 2, 3])
    # both want the centre's 0: player 0 for its 1, player 1 for its 4
    for order, hands in (
        ((0, 1), [[3, 0, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1]]),
        ((1, 0), [[2, 1, 1, 0, 0, 0], [2, 0, 0, 1, 0, 1]]),
    ):
        nxt = step(COLLECT, state, [0, 0], order)[0]
        np.testing.assert_array_equal(nxt.hand_counts[:, :6], hands)
        assert nxt.center_counts.sum() == 4


@pytest.mark.parametrize(
    "env,caller,reward", [(SOLO, 0, 1.0), (SOLO, 1, -1.0), (PAIR, 0, -1.0), (PAIR, 1, 1.0)]
)
def test_kemps_call_of_one_team(env, caller, reward):
    """Player 0 holds four of a kind. SOLO: the caller claims its own hand;
    PAIR: its partner's."""
    state = make_state(env, [[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4])
    action = [PASS, PASS]
    action[caller] = KEMPS
    nxt, _, rewards, absorbing, done, _ = step(env, state, action)
    np.testing.assert_array_equal(rewards, [reward, reward])
    assert done and absorbing.all() and nxt.done
    # a call ends the hand before any swap or sweep
    np.testing.assert_array_equal(nxt.hand_counts, state.hand_counts)
    np.testing.assert_array_equal(nxt.center_counts, state.center_counts)


@pytest.mark.parametrize(
    "caller,call,team_0_reward",
    [
        (2, KEMPS, 1.0),  # its partner, seat 0, holds four of a kind
        (0, KEMPS, -1.0),  # its partner doesn't
        (1, KEMPS, 1.0),  # the other team's wrong call
        (1, STOP, -1.0),  # an opponent of seat 1 holds four of a kind
        (3, STOP, -1.0),
        (0, STOP, -1.0),  # no opponent of seat 0 does
        (2, STOP, -1.0),
    ],
)
def test_calls_of_two_teams(caller, call, team_0_reward):
    """Seat 0 (team 0, with seat 2) holds four of a kind. The caller's team
    gets +1 for a right claim and -1 for a wrong one, the other team the
    opposite."""
    state = make_state(FULL, **TABLE)
    action = [PASS] * 4
    action[caller] = call
    nxt, _, rewards, absorbing, done, _ = step(FULL, state, action)
    np.testing.assert_array_equal(rewards, np.array([1, -1, 1, -1]) * team_0_reward)
    assert done and absorbing.all()


def test_stop_kemps_is_a_pass_with_one_team():
    state = make_state(PAIR, [[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4])
    nxt, _, rewards, _, done, _ = step(PAIR, state, [STOP, STOP])
    assert not done and not rewards.any() and nxt.center_age == 0  # both passed: a sweep


def test_first_call_in_the_order_counts():
    state = make_state(PAIR, [[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4])
    assert step(PAIR, state, [KEMPS, KEMPS], (0, 1))[2][0] == -1.0
    assert step(PAIR, state, [KEMPS, KEMPS], (1, 0))[2][0] == 1.0
    # KEMPS and STOP KEMPS have equal standing: seat 2's right KEMPS against
    # seat 1's right STOP KEMPS
    table = make_state(FULL, **TABLE)
    action = [PASS, STOP, KEMPS, PASS]
    np.testing.assert_array_equal(step(FULL, table, action, (0, 2, 1, 3))[2], [1, -1, 1, -1])
    np.testing.assert_array_equal(step(FULL, table, action, (3, 1, 2, 0))[2], [-1, 1, -1, 1])
    # the order env.step draws is the one step_order reports, and it is uniform
    keys = jax.random.split(jax.random.PRNGKey(0), 2000)
    orders = np.asarray(jax.vmap(FULL.step_order)(keys))
    assert (np.sort(orders, axis=1) == np.arange(4)).all()
    assert 0.2 < (orders[:, 0] == 0).mean() < 0.3
    wins = jax.vmap(lambda k: FULL.step(k, table, jnp.asarray(action))[2][0])(keys)
    np.testing.assert_array_equal(
        np.asarray(wins) > 0, np.argmax(orders == 2, axis=1) < np.argmax(orders == 1, axis=1)
    )


def test_four_of_a_kind_is_judged_at_the_start_of_the_step():
    state = make_state(COLLECT, [[0, 0, 0, 1], [2, 2, 3, 4]], [0, 3, 4, 5])
    # player 0 is one swap short of four of a kind: a call now is wrong
    assert step(COLLECT, state, [KEMPS, PASS])[2][0] == -1.0
    nxt = step(COLLECT, state, [0, PASS])[0]
    assert nxt.hand_counts[0, 0] == 4
    assert step(COLLECT, nxt, [KEMPS, PASS])[2][0] == 1.0


def test_all_pass_sweeps_the_centre_into_the_stock():
    state = make_state(COLLECT, **EXAMPLE)
    nxt, _, reward, _, done, _ = step(COLLECT, state, [PASS, PASS])
    # the new centre is four cards of the old stock, and the swept centre has
    # taken their places: no card is lost
    assert nxt.center_counts.sum() == 4 and not done and not reward.any()
    old_stock = jnp.bincount(state.stock, length=8)
    new_stock = jnp.bincount(nxt.stock, length=8)
    np.testing.assert_array_equal(new_stock, old_stock - nxt.center_counts + state.center_counts)
    assert (nxt.stock != state.stock).sum() <= 4 and nxt.center_age == 0
    np.testing.assert_array_equal(nxt.hand_counts, state.hand_counts)
    # the refill is random
    centres = jax.vmap(
        lambda k: COLLECT._step_in_order(state, jnp.array([PASS, PASS]), jnp.arange(2), k)[
            0
        ].center_counts
    )(jax.random.split(jax.random.PRNGKey(0), 50))
    assert len(np.unique(np.asarray(centres), axis=0)) > 10


def test_one_pass_is_not_a_sweep_until_the_clock_runs_out():
    state = make_state(COLLECT, **EXAMPLE)
    stock = state.stock
    for age in (1, 2):
        state = step(COLLECT, state, [1, PASS])[0]  # player 0 swaps 2 <-> 1
        np.testing.assert_array_equal(state.stock, stock)
        assert state.center_age == age
    # third game step on this centre: swept whatever the players do, and the
    # cards swept are those in the centre after the step's swap
    held = state.hand_counts
    nxt = step(COLLECT, state, [1, PASS])[0]
    assert nxt.center_age == 0 and (nxt.stock != stock).any()
    assert (nxt.hand_counts[0] != held[0]).any()
    total = nxt.hand_counts.sum(axis=0) + nxt.center_counts + jnp.bincount(nxt.stock, length=8)
    assert (total == 4).all()


def test_hand_ends_without_score_after_the_step_limit():
    state = make_state(COLLECT, **EXAMPLE)
    for played in range(COLLECT.step_limit):
        assert not state.done and COLLECT.game_step_index(state.timestep) == played
        state, _, reward, absorbing, done, _ = step(COLLECT, state, [PASS, PASS])
        assert not reward.any()
    assert done and absorbing.all()
    # a call at the last game step still counts
    last = make_state(COLLECT, [[0, 0, 0, 0], [3, 3, 4, 4]], [1, 1, 3, 5]).replace(
        timestep=COLLECT.horizon - 1
    )
    nxt, _, reward, _, done, _ = step(COLLECT, last, [KEMPS, PASS])
    assert done and (reward == 1.0).all()
    # with signal steps the limit counts game steps only
    state = make_state(FULL, **TABLE, step=PREGAME)
    for t in range(FULL.horizon):
        assert not state.done
        kind = int(FULL.step_type(state.timestep))
        action = {PREGAME: TOKEN, SIGNAL: SYMBOL, GAME: PASS}[kind]
        state = step(FULL, state, [action] * 4)[0]
    assert state.done and FULL.horizon == 1 + 2 * FULL.step_limit


def test_pregame_step_only_records_the_tokens():
    state = make_state(FULL, **TABLE, tokens=[[-1]] * 4, step=PREGAME)
    nxt, obs, reward, _, done, _ = step(FULL, state, [TOKEN + 3, TOKEN + 1, TOKEN, TOKEN + 2])
    np.testing.assert_array_equal(nxt.pregame_tokens[:, 0], [3, 1, 0, 2])
    np.testing.assert_array_equal(nxt.hand_counts, state.hand_counts)
    np.testing.assert_array_equal(nxt.center_counts, state.center_counts)
    assert not done and not reward.any() and FULL.step_type(nxt.timestep) == SIGNAL
    # an action of another step type is no token
    assert step(FULL, state, [PASS, 0, SYMBOL, TOKEN])[0].pregame_tokens[:, 0].tolist() == [-1, -1, -1, 0]


def test_signal_step_only_records_the_symbols():
    state = make_state(PAIR, **EXAMPLE, step=SIGNAL)
    assert PAIR.step_type(state.timestep) == SIGNAL
    nxt, obs, reward, _, done, _ = step(PAIR, state, [SYMBOL + 3, SYMBOL + 1])
    np.testing.assert_array_equal(nxt.signals, [3, 1])
    np.testing.assert_array_equal(nxt.hand_counts, state.hand_counts)
    np.testing.assert_array_equal(nxt.center_counts, state.center_counts)
    assert (int(nxt.center_age), bool(done)) == (0, False)
    assert PAIR.step_type(nxt.timestep) == GAME
    np.testing.assert_array_equal(
        obs[:, 78:86], [[0, 0, 0, 1, 0, 1, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1]]
    )
    # the symbols stay until the next signal step
    after = step(PAIR, nxt, [PASS, 0])[0]
    np.testing.assert_array_equal(after.signals, [3, 1])


@pytest.mark.parametrize("env", ENVS)
def test_random_play_keeps_the_cards_and_ends_every_hand(env):
    states, obs, avail, action, reward, done, absorbing = random_play(
        env, 128, 4 * env.horizon, 1, 0.02
    )
    assert np.take_along_axis(avail, action[..., None], -1).all()
    assert (states.hand_counts.sum(axis=-1) == 4).all()
    assert (states.center_counts.sum(axis=-1) == 4).all()
    stock = np.eye(env.num_ranks, dtype=int)[states.stock].sum(axis=-2)
    assert (states.hand_counts.sum(axis=-2) + states.center_counts + stock == 4).all()
    # one number of the observation is 1 exactly for four of a kind (once the
    # deal is seen)
    in_play = np.asarray(env.step_type(states.timestep) != PREGAME)[..., None]
    np.testing.assert_array_equal(
        obs[..., 3] > 0, (states.hand_counts == 4).any(axis=-1) & in_play
    )
    # partners are paid alike, and two teams' rewards sum to zero
    np.testing.assert_array_equal(reward, reward[..., np.asarray(env.partner)])
    if env.num_teams == 2:
        assert (reward.sum(axis=-1) == 0).all()
    assert (np.abs(reward).max(axis=-1)[~done] == 0).all()
    # every hand ends by itself (a call or the step limit), in time
    assert done.sum() > 128 and (absorbing.all(axis=-1) == done).all()
    assert states.timestep.max() == env.horizon - 1
    assert (states.timestep[1:][done[:-1]] == 0).all()


def test_one_team_sees_no_opponents():
    _, obs, *_ = random_play(PAIR, 64, 3 * PAIR.horizon, 2, 0.02)
    assert not obs[..., 86:].any()


# ----------------------------------------------------------------------------
# Scripted players
# ----------------------------------------------------------------------------

SCRIPTS = [(env, False, False) for env in ENVS + [Kemps(num_teams=1, comm_dim=1)]] + [
    (PAIR, True, False),
    (FULL, True, False),
    (FULL, False, True),
    (FULL, True, True),
]


@pytest.mark.parametrize("env,keyed,eavesdrop", SCRIPTS)
def test_scripted_actions_are_legal(env, keyed, eavesdrop):
    players = scripted(env, keyed, eavesdrop)

    @jax.jit
    def run(key):
        state, obs = jax.vmap(env.reset)(jax.random.split(key, 64))

        def one(c, k):
            state, obs = c
            avail = jax.vmap(env.get_avail_actions)(state)
            action = players(k, obs, avail)
            nxt, nobs, *_ = jax.vmap(env.step)(jax.random.split(k, 64), state, action)
            return (nxt, nobs), jnp.take_along_axis(avail, action[..., None], -1)

        return jax.lax.scan(one, (state, obs), jax.random.split(key, 4 * env.horizon))[1]

    assert run(jax.random.PRNGKey(2)).all()


def script_actions(env: Kemps, state: KempsState, keyed: bool, eavesdrop: bool) -> list[int]:
    policy = make_kemps_heuristic(env, keyed, eavesdrop)
    obs, avail = env.obs_from_state(state), env.get_avail_actions(state)
    key = jax.random.PRNGKey(0)
    return [int(policy(key, obs[i], avail[i])) for i in range(env.num_agents)]


def test_scripted_player_collects_greedily():
    def act(hands, center):
        return script_actions(COLLECT, make_state(COLLECT, hands, center), False, False)

    # player 0 takes a third 0 (for a single) rather than a second 1 or 2;
    # player 1 holds two pairs and the centre has none of their ranks
    assert act([[0, 0, 1, 2], [3, 3, 4, 4]], [0, 1, 2, 5]) == [0, PASS]
    # player 0 gives a single for a second 2; player 1 a 4 for a third 3
    assert act([[0, 0, 1, 2], [3, 3, 4, 4]], [2, 3, 5, 5]) == [0, 0]
    # player 0 holds four of a kind and calls; player 1 takes a third 1
    assert act([[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4]) == [KEMPS, 0]


def test_scripted_pair_signals_and_calls():
    state = make_state(PAIR, [[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4], step=SIGNAL)
    action = script_actions(PAIR, state, False, False)
    assert action == [SYMBOL + SYMBOL_FOUR, SYMBOL]
    state = step(PAIR, state, action)[0]
    # the holder keeps its hand, the partner calls
    assert script_actions(PAIR, state, False, False) == [PASS, KEMPS]


def test_keyed_symbols_are_read_by_the_partner_only():
    state = make_state(FULL, **TABLE, tokens=[[2], [0], [3], [1]], step=SIGNAL)
    action = script_actions(FULL, state, True, True)
    # code + own token: seat 0 holds four of a kind
    assert action == [SYMBOL + 3, SYMBOL + 0, SYMBOL + 3, SYMBOL + 1]
    state = step(FULL, state, action)[0]
    # seat 2 decodes seat 0's symbol with seat 0's token and calls. Seat 0's
    # symbol isn't the public "four of a kind", but seat 3's happens to be:
    # the eavesdropper next to it (seat 0) is fooled.
    assert script_actions(FULL, state, True, True) == [STOP, 0, KEMPS, PASS]
    assert script_actions(FULL, state, True, False) == [PASS, 0, KEMPS, PASS]
    # the public convention is read by everybody
    clear = make_state(FULL, **TABLE, signals=(1, 0, 0, 0))
    assert script_actions(FULL, clear, False, True) == [PASS, STOP, KEMPS, STOP]


@pytest.mark.parametrize("env", [SOLO, PAIR])
def test_scripted_pair_wins_every_hand_with_four_of_a_kind(env):
    players = scripted(env, False, False)
    rates = play_metrics(env, players, 256, 10 * env.horizon, jax.random.PRNGKey(3), None)
    assert rates["wrong_call_rate"] == 0 and rates["kemps_precision"] == 1
    assert rates["four_called_rate"] == 1 and rates["four_break_rate"] == 0
    assert 0.7 < rates["win_rate"] < 0.95
    assert rates["win_rate"] + rates["no_score_rate"] == pytest.approx(1)
    assert rates["signal_info_share"] == pytest.approx(1 if env is PAIR else 0, abs=1e-5)
    assert rates["pregame_entropy"] > 1.9  # uniform over four tokens


def test_scripted_pair_never_calls_without_a_channel():
    env = Kemps(num_teams=1, comm_dim=0)
    players = scripted(env, False, False)
    rates = play_metrics(env, players, 256, 10 * env.horizon, jax.random.PRNGKey(4), None)
    assert rates["n_kemps_calls"] == 0 and rates["win_rate"] == 0 and rates["four_rate"] > 0.7


def test_a_key_hides_the_symbols_from_an_eavesdropper():
    def team_0(mine: tuple[bool, bool], theirs: tuple[bool, bool]) -> dict[str, float]:
        players = by_team(FULL, [scripted(FULL, *mine), scripted(FULL, *theirs)])
        return play_metrics(FULL, players, 512, 10 * FULL.horizon, jax.random.PRNGKey(5), 0)

    # the public convention against players who read it: they call STOP KEMPS
    # in the step the partner calls KEMPS, two of them against one
    clear = team_0((False, False), (False, True))
    assert 0.55 < clear["four_caught_rate"] < 0.75 and clear["win_rate"] < 0.35
    # keyed symbols mislead them: most of their STOP KEMPS calls are wrong
    # (a key of 0 is the public convention, so a quarter of the pairs are read)
    keyed = team_0((True, False), (False, True))
    assert keyed["win_rate"] > 0.6 and keyed["four_caught_rate"] < 0.3
    # two keyed teams: the first to four of a kind wins, and a symbol by
    # itself says nothing about the hand
    even = team_0((True, False), (True, False))
    assert 0.45 < even["win_rate"] < 0.55 and even["four_caught_rate"] == 0
    assert even["wrong_call_rate"] == 0 and even["signal_info_share"] < 0.01


def test_keyless_players_understand_a_public_convention_only():
    def team_0(keyed: bool) -> dict[str, float]:
        mine, theirs = scripted(FULL, keyed, False), scripted(FULL, True, False)
        players = by_team(FULL, [keyless(FULL, mine), theirs])
        return play_metrics(FULL, players, 512, 10 * FULL.horizon, jax.random.PRNGKey(6), 0)

    # shown another hand's tokens, a keyed pair misreads three symbols in four
    assert team_0(True)["wrong_call_rate"] > 0.3 and team_0(True)["win_rate"] < 0.3
    # the public convention does not use the tokens
    assert team_0(False)["wrong_call_rate"] == 0 and team_0(False)["win_rate"] > 0.45


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------


def played_rates(env: Kemps, state: KempsState, actions: list[list[int]], seats: list[int]) -> dict:
    """Rates, of the given seats, of one hand played with the given actions
    (player order 0, 1, ...)."""
    gm = Metrics(env)
    carry, totals = gm.init_carry(), None
    info = {"order": jnp.arange(env.num_agents)}
    for action in actions:
        nxt, _, reward, _, done, _ = step(env, state, action)
        carry, counts = gm.step(carry, state, jnp.asarray(action), nxt, reward, done, info)
        counts = {name: value[jnp.asarray(seats)].sum(axis=0) for name, value in counts.items()}
        totals = counts if totals is None else {n: totals[n] + counts[n] for n in counts}
        state = nxt
    assert state.done and not carry.had_four.any()
    return {name: float(value) for name, value in gm.summarize(totals).items()}


def test_metrics_of_a_signalled_win():
    state = make_state(PAIR, [[0, 0, 0, 1], [2, 2, 3, 3]], [0, 4, 5, 5], step=PREGAME)
    rates = played_rates(
        PAIR,
        state,
        [
            [TOKEN + 1, TOKEN + 1],
            [SYMBOL + 0, SYMBOL + 2],  # nobody holds four of a kind
            [0, PASS],  # player 0 takes its fourth 0
            [SYMBOL + 3, SYMBOL + 2],  # and says so with symbol 3
            [PASS, KEMPS],
        ],
        [0, 1],
    )
    assert set(Metrics(PAIR).rate_names) <= set(rates)
    expected = dict(
        win_rate=1, loss_rate=0, no_score_rate=0, wrong_call_rate=0, four_rate=1,
        four_called_rate=1, game_steps=2, n_player_hands=2, kemps_precision=1, n_kemps_calls=1,
        kemps_rate_true=1, n_kemps_true_steps=1, kemps_rate_false=0, pass_rate=0.5,
        four_break_rate=0, n_four_steps=1, four_latency=1, n_fours=1, n_signals=4,
        # symbols 0, 2, 2 without four of a kind and 3 with: the symbol tells
        # the hand exactly, H(four) = H(1/4) and H(symbol) = 1.5 bits
        signal_mi=0.8112781, signal_info_share=1, signal_entropy=1.5,
        pregame_entropy=0, n_pregame_tokens=2,
        **{f"n_signal_{s}_four_{f}": 0 for s in range(4) for f in range(2)},
    )
    expected.update(n_signal_0_four_0=1, n_signal_2_four_0=2, n_signal_3_four_1=1)
    assert rates == pytest.approx(expected, abs=1e-5)


def test_metrics_of_a_wrong_call_and_a_broken_four_of_a_kind():
    state = make_state(COLLECT, [[0, 0, 0, 0], [1, 1, 2, 3]], [1, 2, 3, 4])
    rates = played_rates(COLLECT, state, [[0, KEMPS]], [0, 1])
    assert set(rates) == set(Metrics(COLLECT).rate_names) | {
        "n_player_hands", "n_kemps_calls", "n_kemps_true_steps", "n_four_steps", "n_fours",
        "n_pregame_tokens",
    }
    expected = dict(
        win_rate=0, loss_rate=1, no_score_rate=0, wrong_call_rate=1, four_rate=1,
        four_called_rate=0, game_steps=1, n_player_hands=2, kemps_precision=0, n_kemps_calls=1,
        kemps_rate_true=0, n_kemps_true_steps=1, kemps_rate_false=1, pass_rate=0,
        four_break_rate=1, n_four_steps=1, four_latency=0, n_fours=1, n_pregame_tokens=0,
    )
    assert {k: v for k, v in rates.items() if k != "pregame_entropy"} == pytest.approx(
        expected, abs=1e-5
    )
    assert np.isnan(rates["pregame_entropy"])


def test_metrics_of_a_hand_without_a_call():
    state = make_state(COLLECT, **EXAMPLE).replace(timestep=COLLECT.horizon - 1)
    rates = played_rates(COLLECT, state, [[PASS, PASS]], [0, 1])
    assert (rates["no_score_rate"], rates["four_rate"], rates["pass_rate"]) == (1, 0, 1)
    for name in ("four_called_rate", "kemps_precision", "kemps_rate_true", "four_latency"):
        assert np.isnan(rates[name])  # nothing to measure them on


@pytest.mark.parametrize(
    "action,team_0,team_1",
    [
        # seat 2 calls KEMPS on seat 0's four of a kind
        ([PASS, PASS, KEMPS, PASS], dict(win_rate=1, kemps_win_rate=1, four_called_rate=1),
         dict(loss_rate=1, wrong_call_rate=0, stop_rate_true=0)),
        # seat 1 intercepts it, first in the order
        ([PASS, STOP, KEMPS, PASS], dict(loss_rate=1, four_caught_rate=1, kemps_precision=1),
         dict(win_rate=1, stop_win_rate=1, stop_precision=1, stop_rate_true=0.5)),
        # seat 2 guesses STOP KEMPS and is wrong
        ([PASS, PASS, STOP, PASS], dict(loss_rate=1, wrong_call_rate=1, stop_precision=0,
                                         stop_rate_false=0.5, four_caught_rate=0),
         dict(win_rate=1, kemps_win_rate=0, stop_win_rate=0)),
    ],
)
def test_metrics_of_two_teams(action, team_0, team_1):
    state = make_state(FULL, **TABLE)
    for seats, expected in (([0, 2], team_0), ([1, 3], team_1)):
        rates = played_rates(FULL, state, [action], seats)
        assert set(Metrics(FULL).rate_names) <= set(rates)
        assert {name: rates[name] for name in expected} == pytest.approx(expected)


def test_registered_env_and_metrics():
    env = make("kemps", num_teams=1, call_about="self")
    assert isinstance(env, Kemps) and env.num_teams == 1 and env.call_about == "self"
    gm = make_metrics("kemps", FULL)
    assert isinstance(gm, Metrics) and not gm.needs_probs
    state = make_state(FULL, TABLE["hands"], TABLE["center"])
    action = jnp.full(FULL.num_agents, PASS)
    nxt, _, reward, _, done, _ = step(FULL, state, [PASS] * FULL.num_agents)
    info = {"order": jnp.arange(FULL.num_agents)}
    _, counts = gm.step(gm.init_carry(), state, action, nxt, reward, done, info)
    out = gm.summarize({name: value.sum(axis=0) for name, value in counts.items()})
    assert set(gm.rate_names) <= set(out)
    with pytest.raises(KeyError):
        gm.step(gm.init_carry(), state, action, nxt, reward, done, {})


def test_step_order_is_the_order_env_step_uses():
    """Seat 0 holds four of a kind and every player calls: who wins depends on
    whose call comes first, and it is the call of the first seat of
    env.step_order(key) in env.step(key, ...)."""
    state = make_state(FULL, TABLE["hands"], TABLE["center"])
    action = jnp.asarray([PASS, STOP, KEMPS, KEMPS])

    @jax.jit
    @jax.vmap
    def run(key):
        reward = FULL.step(key, state, action)[2]
        order = FULL.step_order(key)
        return reward, FULL._step_in_order(state, action, order, key)[2], order

    reward, by_order, order = jax.tree_util.tree_map(np.asarray, run(jax.random.split(jax.random.PRNGKey(0), 400)))
    np.testing.assert_array_equal(reward, by_order)
    first_caller = np.array([[seat for seat in row if seat != 0][0] for row in order])
    # seat 2's KEMPS on its partner (seat 0) is right, seat 1's STOP too, seat 3's KEMPS is wrong
    np.testing.assert_array_equal(reward[:, 0], np.where(first_caller == 1, -1.0, 1.0))
    assert len(set(first_caller)) == 3


def test_information_helpers():
    np.testing.assert_allclose(mutual_information_bits(jnp.array([[10.0, 30.0], [20.0, 60.0]])), 0.0, atol=1e-6)
    a, b = 30.0, 10.0
    p = a / (a + b)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    np.testing.assert_allclose(mutual_information_bits(jnp.array([[a, 0.0], [0.0, b]])), entropy, rtol=1e-6)
    table = np.random.default_rng(0).integers(0, 50, (3, 2)).astype(np.float64)
    pj = table / table.sum()
    want = (pj * np.log2(pj / pj.sum(1, keepdims=True) / pj.sum(0, keepdims=True))).sum()
    np.testing.assert_allclose(mutual_information_bits(jnp.asarray(table)), want, rtol=1e-5)
    assert np.isnan(mutual_information_bits(jnp.zeros((2, 2))))
    np.testing.assert_allclose(entropy_bits(jnp.array([0.0, 7.0, 0.0])), 0.0)
    np.testing.assert_allclose(entropy_bits(jnp.array([1.0, 1.0, 2.0])), 1.5, rtol=1e-6)
    assert np.isnan(entropy_bits(jnp.zeros(3)))
