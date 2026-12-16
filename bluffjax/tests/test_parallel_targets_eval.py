"""The training targets and the evaluation of the simultaneous-move games
(Goofspiel, Kemps; ParallelEnv):

- selfplay_sc.per_agent_gae and per_agent_q_lambda_targets against a
  brute-force forward reference on training-style Goofspiel and Kemps
  rollouts (auto-resets, rollout cut-offs, team rewards; hands cut off
  without an end, a truncation, by CutOffKemps: no registered
  simultaneous-move game has one) and on crafted trajectories with
  hand-computed values;
- Kemps ends every hand in an absorbing state, the step limit included;
- eval_common: the seat and team rotation, the win / loss / draw accounting
  and the printed summary, the Goofspiel (two and three players) and Kemps
  evaluations.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from bluffjax import make
from bluffjax.environments.kemps.kemps import Kemps

KEY = jax.random.PRNGKey(0)


class CutOffKemps(Kemps):
    """Kemps with a hand cut off after `cut` env steps if it has not ended by
    then: done without absorbing, a truncation."""

    def __init__(self, cut: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.cut = cut

    def step_env(self, rng, state, action):
        next_state, obs, reward, absorbing, done, info = super().step_env(rng, state, action)
        return next_state, obs, reward, absorbing, done | (next_state.timestep >= self.cut), info


@pytest.fixture(scope="module")
def sc():
    """The training code needs the `baselines` extra (distrax, optax, hydra)."""
    for module in ("distrax", "optax", "hydra"):
        pytest.importorskip(module)
    from bluffjax.examples import selfplay_common

    return selfplay_common


@pytest.fixture(scope="module")
def ec():
    from bluffjax.examples import eval_common

    return eval_common


# =============================================================================
# Rollouts as in training (env.step auto-resets)
# =============================================================================


def kemps_policy_logits(env, mask, p_declare):
    """Random legal actions; a declaration is chosen with weight p_declare
    relative to every other legal action (p_declare = 0: never declare)."""
    actions = jnp.arange(env.num_actions)
    declare = (actions == env.action_kemps) | (actions == env.action_stop)
    weight = jnp.where(declare, jnp.log(jnp.maximum(p_declare, 1e-30)), 0.0)
    weight = jnp.where(declare & (p_declare == 0), -jnp.inf, weight)
    return jnp.where(mask, weight, -jnp.inf)


def training_rollout(env, num_envs, num_steps, seed, p_declare=None):
    """Random play with env.step, as in training; returns numpy arrays
    reward (T, N, P), done (T, N), truncated (T, N, P) (selfplay_common.make_train's rule),
    truncated_oracle (T, N) (Kemps: the hand had not ended by itself) and
    game_length (T, N)."""
    is_kemps = isinstance(env, Kemps)

    @jax.jit
    def run(key):
        key_reset, key_play = jax.random.split(key)
        state, _ = jax.vmap(env.reset)(jax.random.split(key_reset, num_envs))

        def one(carry, k):
            s, length = carry
            mask = jax.vmap(env.get_avail_actions)(s)
            k_action, k_step = jax.random.split(k)
            logits = jnp.where(mask, 0.0, -jnp.inf)
            if is_kemps and p_declare is not None:
                logits = kemps_policy_logits(env, mask, p_declare)
            action = jax.random.categorical(k_action, logits, axis=-1)
            keys = jax.random.split(k_step, num_envs)
            ns, _, reward, absorbing, done, _ = jax.vmap(env.step)(keys, s, action)
            truncated = done[:, None] & ~absorbing
            if is_kemps:
                # oracle: the same step (same env rng) without the cut
                step_keys = jax.vmap(lambda k: jax.random.split(k)[0])(keys)
                ended = jax.vmap(lambda k, s, a: Kemps.step_env(env, k, s, a)[4])(step_keys, s, action)
                oracle = done & ~ended
            else:
                oracle = jnp.zeros_like(done)
            length = length + 1
            out = (reward, done, truncated, oracle, length)
            return (ns, jnp.where(done, 0, length)), out

        _, out = jax.lax.scan(
            one,
            (state, jnp.zeros((num_envs,), jnp.int32)),
            jax.random.split(key_play, num_steps),
        )
        return out

    return [np.asarray(x) for x in run(jax.random.PRNGKey(seed))]


@pytest.fixture(scope="module")
def rollouts():
    """Training-style rollouts: Goofspiel with 2 and 3 players, Kemps with
    two teams and with one, cut off early enough for many truncations."""
    out = {}
    out["goofspiel_2p"] = training_rollout(make("goofspiel", num_agents=2), 6, 60, 0)
    out["goofspiel_3p"] = training_rollout(make("goofspiel", num_agents=3), 5, 55, 1)
    out["kemps_2t"] = training_rollout(CutOffKemps(7), 12, 80, 2, p_declare=0.2)
    out["kemps_1t"] = training_rollout(CutOffKemps(9, num_teams=1), 10, 80, 3, p_declare=0.5)
    return out


# =============================================================================
# Brute-force references (forward sums over each agent's own decisions)
# =============================================================================


def brute_force_gae(values, rewards, dones, truncated, last_value, gamma, lam):
    """A_t = sum_u (gamma lam)^(u - t) delta_u over the agent's decisions from
    t to the end of its known stretch: a game end, the step before a
    truncated decision (whose value is bootstrapped, trace cut) or the
    rollout cut-off (bootstrap from last_value)."""
    T = values.shape[0]
    flat = lambda x: x.reshape(T, -1)
    v, r, d, tr = flat(values), flat(rewards), flat(dones), flat(truncated)
    lv = last_value.reshape(-1)
    g, gl = np.float64(gamma), np.float64(gamma * lam)
    adv = np.zeros(v.shape, np.float64)
    valid = np.zeros(v.shape, bool)
    for c in range(v.shape[1]):
        for t in range(T):
            if tr[t, c]:
                continue
            total, coef, u = 0.0, 1.0, t
            while True:
                if d[u, c]:
                    total += coef * (r[u, c] - v[u, c])
                    break
                if u == T - 1:
                    total += coef * (r[u, c] + g * lv[c] - v[u, c])
                    break
                total += coef * (r[u, c] + g * v[u + 1, c] - v[u, c])
                if tr[u + 1, c]:
                    break
                coef *= gl
                u += 1
            adv[t, c] = total
            valid[t, c] = True
    return adv.reshape(values.shape), valid.reshape(values.shape)


def brute_force_q_lambda(q_max, rewards, dones, truncated, traces, last_q, gamma):
    """G_t = sum over u of (prod_{w=t+1..u} gamma c_w) *
    (r_u + gamma (1 - c_{u+1}) q_{u+1}), stopping at a game end (r_u only),
    before a truncated decision (bootstrap q there, no trace) or at the
    rollout cut-off (bootstrap last_q)."""
    T = q_max.shape[0]
    flat = lambda x: x.reshape(T, -1)
    q, r, d, tr, c = flat(q_max), flat(rewards), flat(dones), flat(truncated), flat(traces)
    lq = last_q.reshape(-1)
    g = np.float64(gamma)
    target = np.zeros(q.shape, np.float64)
    valid = np.zeros(q.shape, bool)
    for col in range(q.shape[1]):
        for t in range(T):
            if tr[t, col]:
                continue
            total, coef, u = 0.0, 1.0, t
            while True:
                if d[u, col]:
                    total += coef * r[u, col]
                    break
                if u == T - 1:
                    total += coef * (r[u, col] + g * lq[col])
                    break
                if tr[u + 1, col]:
                    total += coef * (r[u, col] + g * q[u + 1, col])
                    break
                cn = c[u + 1, col]
                total += coef * (r[u, col] + g * (1.0 - cn) * q[u + 1, col])
                coef *= g * cn
                u += 1
            target[t, col] = total
            valid[t, col] = True
    return target.reshape(q_max.shape), valid.reshape(q_max.shape)


def _broadcast_done(done, reward):
    return np.broadcast_to(done[..., None], reward.shape)


def _value_cases(rng, reward, lam):
    """(values, last values, gamma, lambda, atol) to test with. Halves with
    gamma 1 and lambda 0.5 keep float32 arithmetic exact in these short games
    when the rewards are dyadic (2 players, Kemps), so the targets must be
    identical to the float64 reference; otherwise (3 players, random floats)
    they can differ by rounding."""
    dyadic = (reward * 64 == np.round(reward * 64)).all()
    halves = lambda shape: rng.integers(-8, 9, shape).astype(np.float32) / 2
    normal = lambda shape: rng.normal(size=shape).astype(np.float32)
    shape, last = reward.shape, reward.shape[1:]
    return (
        (halves(shape), halves(last), 1.0, 0.5, 0.0 if dyadic else 1e-6),
        (normal(shape), normal(last), 0.99, lam, 2e-5),
        (normal(shape), normal(last), 1.0, 1.0, 2e-5),
    )


def test_rollouts_have_the_cases_we_need(rollouts):
    for name, (reward, done, truncated, oracle, length) in rollouts.items():
        T, N, P = reward.shape
        assert done.sum() > 3 * N, name  # auto-resets
        assert (~done[-1]).any(), name  # unfinished games at the cut-off
        if name.startswith("kemps"):
            cut = truncated.any(-1)
            assert cut.sum() > 20 and (done & ~cut).sum() > 20, name
            np.testing.assert_array_equal(truncated, np.broadcast_to(oracle[..., None], truncated.shape))
            assert (reward[oracle] == 0).all()
            # partners are paid the same; two teams' rewards sum to zero
            k = P // 2
            np.testing.assert_array_equal(reward[..., :k], reward[..., k:])
            if name == "kemps_2t":
                np.testing.assert_array_equal(reward.sum(-1), 0.0)
            assert (reward[done & ~cut] != 0).all(axis=-1).mean() > 0.9
        else:
            assert not truncated.any(), name
            assert (length[done] == 13).all(), name


@pytest.mark.parametrize("name", ["goofspiel_2p", "goofspiel_3p", "kemps_2t", "kemps_1t"])
def test_per_agent_gae_matches_brute_force(sc, rollouts, name):
    reward, done, truncated, _, _ = rollouts[name]
    dones = _broadcast_done(done, reward)
    rng = np.random.default_rng(0)
    for values, last_value, gamma, lam, atol in _value_cases(rng, reward, 0.95):
        adv, targets, valid = sc.per_agent_gae(
            jnp.asarray(values), jnp.asarray(reward), jnp.asarray(dones),
            jnp.asarray(truncated), jnp.asarray(last_value), gamma, lam,
        )
        ref_adv, ref_valid = brute_force_gae(
            values, reward, dones, truncated, last_value, gamma, lam
        )
        np.testing.assert_array_equal(np.asarray(valid), ref_valid)
        np.testing.assert_allclose(np.asarray(adv), ref_adv, rtol=0, atol=atol)
        np.testing.assert_allclose(
            np.asarray(targets)[ref_valid], (ref_adv + values)[ref_valid],
            rtol=0, atol=atol,
        )
        np.testing.assert_array_equal(np.asarray(adv)[~ref_valid], 0.0)
    np.testing.assert_array_equal(ref_valid, ~truncated)


@pytest.mark.parametrize("name", ["goofspiel_2p", "goofspiel_3p", "kemps_2t", "kemps_1t"])
def test_per_agent_q_lambda_matches_brute_force(sc, rollouts, name):
    reward, done, truncated, _, _ = rollouts[name]
    dones = _broadcast_done(done, reward)
    rng = np.random.default_rng(1)
    for q_max, last_q, gamma, lam, atol in _value_cases(rng, reward, 0.9):
        # BR / average-policy agents per game, as in NFSP
        game = np.concatenate([np.zeros((1,) + done.shape[1:], int), np.cumsum(done, 0)[:-1]])
        is_br = rng.random((game.max() + 1,) + reward.shape[1:]) < 0.5
        is_br = np.take_along_axis(is_br, game[..., None].repeat(reward.shape[-1], -1), 0)
        traces = np.float32(lam) * is_br.astype(np.float32)
        targets, valid = sc.per_agent_q_lambda_targets(
            jnp.asarray(q_max), jnp.asarray(reward), jnp.asarray(dones),
            jnp.asarray(truncated), jnp.asarray(traces), jnp.asarray(last_q), gamma,
        )
        ref_t, ref_v = brute_force_q_lambda(
            q_max, reward, dones, truncated, traces, last_q, gamma
        )
        np.testing.assert_array_equal(np.asarray(valid), ref_v)
        np.testing.assert_allclose(np.asarray(targets), ref_t, rtol=0, atol=atol)


def _crafted():
    """One Kemps-like env, 4 agents (team 0 = agents 0, 2; team 1 = 1, 3):
        steps 0-2: a hand that team 0 wins at step 2 (done, rewards +1/-1);
        steps 3-4: a new hand, cut off at the horizon at step 4 (done, 0);
        steps 5-6: a new hand, unfinished at the rollout cut-off.
    """
    T, P = 7, 4
    rewards = np.zeros((T, 1, P), np.float32)
    rewards[2, 0] = [1.0, -1.0, 1.0, -1.0]
    done = np.zeros((T, 1), bool)
    done[[2, 4], 0] = True
    truncated = np.zeros((T, 1, P), bool)
    truncated[4, 0] = True
    values = (np.arange(T)[:, None, None] + 0.25 * np.arange(P)).astype(np.float32)
    values = np.broadcast_to(values, (T, 1, P)).copy()
    return rewards, _broadcast_done(done, rewards), truncated, values


def test_per_agent_gae_crafted(sc):
    rewards, dones, truncated, values = _crafted()
    last_value = np.array([[10.0, 20.0, 30.0, 40.0]], np.float32)
    adv, targets, valid = map(
        np.asarray,
        sc.per_agent_gae(values, rewards, dones, truncated, last_value, 1.0, 1.0),
    )
    np.testing.assert_array_equal(valid[:, 0, 0], [1, 1, 1, 1, 0, 1, 1])
    # first hand: Monte Carlo return of each agent's own (team) reward
    for t in range(3):
        np.testing.assert_array_equal(targets[t, 0], [1.0, -1.0, 1.0, -1.0])
    # the decision before the cut-off bootstraps from the value at the cut
    np.testing.assert_array_equal(targets[3, 0], values[4, 0])
    np.testing.assert_array_equal(adv[4, 0], 0.0)
    # the third hand bootstraps from the value after the last step
    np.testing.assert_array_equal(targets[5, 0], last_value[0])
    np.testing.assert_array_equal(targets[6, 0], last_value[0])
    # lambda = 0.5: A_0 = d0 + d1 / 2 + d2 / 4
    adv, targets, _ = map(
        np.asarray,
        sc.per_agent_gae(values, rewards, dones, truncated, last_value, 1.0, 0.5),
    )
    d = [values[1] - values[0], values[2] - values[1], rewards[2] - values[2]]
    np.testing.assert_allclose(adv[0], d[0] + d[1] / 2 + d[2] / 4, rtol=0, atol=1e-6)
    np.testing.assert_allclose(adv[3], values[4] - values[3], rtol=0, atol=1e-6)


def test_per_agent_q_lambda_crafted(sc):
    rewards, dones, truncated, q_max = _crafted()
    lam = 0.5
    # agents 0 and 1 follow the BR in every hand, agents 2 and 3 the average policy
    traces = np.broadcast_to(np.float32([lam, lam, 0.0, 0.0]), q_max.shape).copy()
    last_q = np.array([[10.0, 20.0, 30.0, 40.0]], np.float32)
    targets, valid = map(
        np.asarray,
        sc.per_agent_q_lambda_targets(
            q_max, rewards, dones, truncated, traces, last_q, 1.0
        ),
    )
    np.testing.assert_array_equal(valid[:, 0, 0], [1, 1, 1, 1, 0, 1, 1])
    r2 = rewards[2, 0]
    np.testing.assert_array_equal(targets[2, 0], r2)  # terminal
    # BR agents: Peng's Q(lambda) through the next (BR) decision
    g1 = (1 - lam) * q_max[2, 0] + lam * r2
    np.testing.assert_allclose(targets[1, 0, :2], g1[:2])
    np.testing.assert_allclose(
        targets[0, 0, :2], ((1 - lam) * q_max[1, 0] + lam * g1)[:2]
    )
    # average-policy agents: one-step Q-learning targets
    np.testing.assert_array_equal(targets[1, 0, 2:], q_max[2, 0, 2:])
    np.testing.assert_array_equal(targets[0, 0, 2:], q_max[1, 0, 2:])
    # before the cut-off: bootstrap from q there without the trace
    np.testing.assert_array_equal(targets[3, 0], q_max[4, 0])
    # rollout cut-off
    np.testing.assert_array_equal(targets[6, 0], last_q[0])
    np.testing.assert_allclose(
        targets[5, 0, :2], ((1 - lam) * q_max[6, 0] + lam * last_q[0])[:2]
    )
    np.testing.assert_array_equal(targets[5, 0, 2:], q_max[6, 0, 2:])


# =============================================================================
# Kemps never truncates
# =============================================================================


@pytest.mark.parametrize("env_kwargs", [{}, {"num_teams": 1}, {"comm_dim": 0}])
def test_kemps_ends_every_hand_in_an_absorbing_state(env_kwargs):
    """Random play that never calls: every hand lasts the horizon and ends at
    the step limit, without reward, absorbing for every player. With calls a
    hand ends earlier, absorbing too."""
    env = make("kemps", **env_kwargs)
    for p_declare, lasts_the_horizon in ((0.0, True), (0.2, False)):
        reward, done, truncated, _, length = training_rollout(env, 16, 3 * env.horizon, 4, p_declare)
        assert done.sum() >= 2 * 16 and not truncated.any()
        assert (length[done] <= env.horizon).all()
        if lasts_the_horizon:
            assert (length[done] == env.horizon).all() and (reward == 0).all()
        else:
            assert (length[done] < env.horizon).any() and (reward != 0).any()


# =============================================================================
# Evaluation
# =============================================================================


def test_rotating_seats_and_teams(ec):
    seats = np.asarray(ec.rotating_seats(KEY, 10, 3))
    assert (seats.sum(1) == 1).all()
    idx = seats.argmax(1)
    np.testing.assert_array_equal(idx, (idx[0] + np.arange(10)) % 3)
    env = make("kemps")
    teams = np.asarray(ec.rotating_teams(KEY, 9, env.team, env.num_teams))
    assert (teams.sum(1) == 2).all()
    for g in range(9):
        a, b = np.flatnonzero(teams[g])
        assert int(env.partner[a]) == b  # the learner plays a team of partners
    first = np.flatnonzero(teams[:, 0])
    np.testing.assert_array_equal(np.diff(first), 2)
    # three teams of two (seat i in team i % 3)
    teams = np.asarray(ec.rotating_teams(KEY, 9, jnp.arange(6) % 3, 3))
    assert (teams.sum(1) == 2).all()
    for g in range(9):
        a, b = np.flatnonzero(teams[g])
        assert b == a + 3
    np.testing.assert_array_equal(np.diff(np.flatnonzero(teams[:, 0])), 3)
    # one team: the learner plays every seat
    np.testing.assert_array_equal(np.asarray(ec.rotating_teams(KEY, 3, jnp.zeros(2, jnp.int32), 1)), 1)


def test_eval_metrics(ec):
    """{stat}_{name}: means over the games, win_rate_decided over the decided
    ones (NaN when every game was a draw); format_eval prints every policy."""
    f32 = jnp.float32
    result = ec.EvalResult(
        win=jnp.array([1, 0, 0, 1], f32),
        loss=jnp.array([0, 1, 0, 0], f32),
        draw=jnp.array([0, 0, 1, 0], f32),
        ret=jnp.array([2.0, -1.0, 0.0, 1.0]),
        length=jnp.array([3.0, 4.0, 5.0, 4.0]),
    )
    metrics = {k: float(v) for k, v in ec.eval_metrics("vs_random", result).items()}
    assert metrics == pytest.approx({
        "win_rate_vs_random": 0.5,
        "loss_rate_vs_random": 0.25,
        "draw_rate_vs_random": 0.25,
        "win_rate_decided_vs_random": 2 / 3,
        "avg_return_vs_random": 0.5,
        "avg_episode_length_vs_random": 4.0,
    })
    zeros = jnp.zeros(4, f32)
    all_draws = result._replace(win=zeros, loss=zeros, draw=jnp.ones(4, f32))
    br = {k: float(v) for k, v in ec.eval_metrics("br_vs_random", all_draws).items()}
    assert np.isnan(br["win_rate_decided_br_vs_random"])
    assert br["draw_rate_br_vs_random"] == 1.0 and br["win_rate_br_vs_random"] == 0.0
    line = ec.format_eval(metrics | br)
    assert line.startswith("br_vs_random W/L/D 0.000/0.000/1.000 (win rate of decided games nan)")
    assert "; vs_random W/L/D 0.500/0.250/0.250 (win rate of decided games 0.667)" in line


def _random_policy(ec):
    return lambda params, obs, mask, rng: ec.sample_random_legal(mask, rng)


def test_goofspiel_evaluation(ec):
    env = make("goofspiel", num_agents=2)
    rand = _random_policy(ec)

    def match_prize(params, obs, mask, rng):
        """Bid the card equal to the prize (always still in hand)."""
        prize = jnp.argmax(obs[..., :13], axis=-1)
        return jnp.where(jnp.take_along_axis(mask, prize[..., None], -1)[..., 0], prize, -1)

    n = 2000
    result = jax.jit(
        lambda k: ec.evaluate_goofspiel(env, rand, None, rand, None, n, k)
    )(KEY)
    win, loss, draw = map(np.asarray, (result.win, result.loss, result.draw))
    np.testing.assert_array_equal(win + loss + draw, 1.0)
    assert (np.asarray(result.length) == 13).all()
    se = np.sqrt(0.25 / n)
    assert abs(win.mean() - loss.mean()) < 5 * 2 * se and 0 < draw.mean() < 0.1
    assert abs(np.asarray(result.ret).mean()) < 5 * np.asarray(result.ret).std() / np.sqrt(n)
    # outcome vs return: with two players a win is a positive point difference
    ret = np.asarray(result.ret)
    np.testing.assert_array_equal(win, ret > 0)
    np.testing.assert_array_equal(loss, ret < 0)
    # the zero-sum record of every seat
    seats = ec.rotating_seats(KEY, 64, 2)
    record = jax.jit(
        lambda k: ec.play_games(env, match_prize, None, rand, None, seats, k)
    )(KEY)
    np.testing.assert_allclose(np.asarray(record.returns).sum(-1), 0.0, atol=1e-5)
    result = jax.jit(
        lambda k: ec.evaluate_goofspiel(env, match_prize, None, rand, None, n, k)
    )(KEY)
    assert float(result.win.mean()) > 0.6 and float(result.ret.mean()) > 10.0


def test_goofspiel_evaluation_three_players(ec):
    """With three players two opponents can tie for the top score above the
    learner: a loss, although no player is the unique top scorer."""
    env = make("goofspiel", num_agents=3)
    rand = _random_policy(ec)
    n = 4000
    result = jax.jit(
        lambda k: ec.evaluate_goofspiel(env, rand, None, rand, None, n, k)
    )(KEY)
    # the same games, as evaluate_goofspiel plays them
    rng_seats, rng_play = jax.random.split(KEY)
    seats = ec.rotating_seats(rng_seats, n, 3)
    record = jax.jit(
        lambda k: ec.play_games(env, rand, None, rand, None, seats, k)
    )(rng_play)
    seats = np.asarray(seats)
    counts = np.sort(np.bincount(seats.argmax(1), minlength=3))
    np.testing.assert_array_equal(counts, [n // 3, n // 3, n // 3 + 1])
    points = np.asarray(record.info["points"])
    mine = (points * seats).sum(1)
    others = np.where(seats, -np.inf, points).max(1)
    win, loss, draw = map(np.asarray, (result.win, result.loss, result.draw))
    np.testing.assert_array_equal(win, mine > others)
    np.testing.assert_array_equal(loss, mine < others)
    np.testing.assert_array_equal(draw, mine == others)
    np.testing.assert_allclose(np.asarray(result.ret), (np.asarray(record.returns) * seats).sum(1))
    # returns are points minus the opponents' mean points
    np.testing.assert_allclose(
        np.asarray(result.ret), mine - (points.sum(1) - mine) / 2, rtol=0, atol=1e-4
    )
    tied_above = (mine < others) & ~np.asarray(record.info["game_winner"]).any(1)
    assert tied_above.sum() > 0 and (loss[tied_above] == 1).all()
    assert abs(win.mean() - 1 / 3) < 0.05


def test_kemps_evaluation(ec):
    env = make("kemps")
    horizon = env.horizon  # env steps
    rand = _random_policy(ec)

    def never_declare(params, obs, mask, rng):
        return jax.random.categorical(rng, kemps_policy_logits(env, mask, 0.0))

    n = 1000
    result = jax.jit(
        lambda k: ec.evaluate_kemps(env, rand, None, rand, None, n, k)
    )(KEY)
    win, loss, draw = map(np.asarray, (result.win, result.loss, result.draw))
    np.testing.assert_array_equal(win + loss + draw, 1.0)
    assert (np.asarray(result.length) <= horizon).all()
    np.testing.assert_array_equal(np.asarray(result.ret)[draw == 1], 0.0)
    assert abs(win.mean() - loss.mean()) < 5 * 2 * np.sqrt(0.25 / n)
    result = jax.jit(
        lambda k: ec.evaluate_kemps(env, never_declare, None, never_declare, None, 64, k)
    )(KEY)
    # nobody declares: every hand reaches the step limit, a draw
    np.testing.assert_array_equal(np.asarray(result.draw), 1.0)
    np.testing.assert_array_equal(np.asarray(result.length), horizon)
    result = jax.jit(
        lambda k: ec.evaluate_kemps(env, never_declare, None, rand, None, n, k)
    )(KEY)
    # random players' calls are almost always wrong
    assert float(result.win.mean()) > 0.9
    # partners are paid the same, the teams opposite amounts
    seats = ec.rotating_teams(KEY, 64, env.team, 2)
    record = jax.jit(
        lambda k: ec.play_games(env, never_declare, None, rand, None, seats, k)
    )(KEY)
    returns = np.asarray(record.returns)
    np.testing.assert_array_equal(returns[:, :2], returns[:, 2:])
    np.testing.assert_array_equal(returns[:, 0], -returns[:, 1])


def test_kemps_evaluation_of_one_team(ec):
    """With one team the learner plays every seat: the pair's own hands."""
    env = make("kemps", num_teams=1)
    rand = _random_policy(ec)

    def never_declare(params, obs, mask, rng):
        return jax.random.categorical(rng, kemps_policy_logits(env, mask, 0.0))

    # the baseline has no seat: the result is the learner's whoever it is
    result = jax.jit(lambda k: ec.evaluate_kemps(env, rand, None, never_declare, None, 500, k))(KEY)
    win, loss, draw = map(np.asarray, (result.win, result.loss, result.draw))
    np.testing.assert_array_equal(win + loss + draw, 1.0)
    assert loss.mean() > 0.5  # a random pair's calls are mostly wrong
    result = jax.jit(lambda k: ec.evaluate_kemps(env, never_declare, None, rand, None, 64, k))(KEY)
    np.testing.assert_array_equal(np.asarray(result.draw), 1.0)
