"""Checks for the Kuhn self-play training targets
(bluffjax/examples/selfplay_common.py), the Kuhn NFSP scripts' exact
evaluation and the network-to-policy helpers of kuhn_exploitability.

- per_player_gae and per_player_q_lambda_targets match a brute-force reference
  that lists every player's decisions hand by hand, on a scripted Kuhn
  trajectory, on random Kuhn rollouts with extra non-terminal rewards and on
  random turn sequences in which the same player can act several times in a
  row.
- A short run of kuhn_ppo_nfsp's and kuhn_pqn_nfsp's configs logs the exact
  evaluation of the average policy (exploitability, value_vs_random, game/
  policy metrics) and the BR's br_exploitability at exactly the exact-eval
  updates, and the evaluation against random of both policies (complete
  hands, compare_episodes of them) at the compare updates.
- The network-to-policy helpers of kuhn_exploitability: rows follow the env's
  observations for both start players, the Q-network policy is greedy, and the
  exploitability of known policies is unchanged.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import os

from omegaconf import OmegaConf

from bluffjax import make
from bluffjax.examples import selfplay_common
from bluffjax.examples.nfsp_common import PPONFSP, PQNNFSP
from bluffjax.examples.run_utils import read_results
from bluffjax.networks.mlp import (
    ActorCriticDiscreteMLP,
    ActorDiscreteMLP,
    QNetworkDiscreteMLP,
)
from bluffjax.utils.game_utils import kuhn_exploitability as ke
from bluffjax.utils.paths import register_resolvers



def _no_cutoff(fn, rewards_arg: int):
    """selfplay_common's targets without games cut off at the horizon."""

    def wrapped(*args):
        rewards = args[rewards_arg]
        return fn(*args[:3], jnp.zeros(rewards.shape, bool), *args[3:])

    return wrapped


GAE_FNS = {"selfplay": _no_cutoff(selfplay_common.per_player_gae, 1)}
Q_FNS = {"selfplay": _no_cutoff(selfplay_common.per_player_q_lambda_targets, 1)}
PASS, BET = 0, 1


# ------------------------------------------------------------------ reference
def _decisions(rewards, dones, players, last_player, n):
    """Every decision of env n as (t, kind, R), listed hand by hand.

    R is the acting player's reward summed from its decision up to (excluding)
    its next decision in the same hand, or up to the end of the hand. kind is
    "next" (the player acts again in this hand; the index of that decision is
    returned too), "terminal" (the hand ends first), "cutoff" (the rollout ends
    first and the player is the one to act next) or "unknown".
    """
    T = rewards.shape[0]
    out = {}
    start = 0
    while start < T:
        end = start
        while end < T - 1 and not dones[end, n]:
            end += 1
        finished = bool(dones[end, n])
        steps = list(range(start, end + 1))
        for p in set(int(players[t, n]) for t in steps):
            own = [t for t in steps if players[t, n] == p]
            for i, t in enumerate(own):
                stop = own[i + 1] if i + 1 < len(own) else end + 1
                R = sum(float(rewards[k, n, p]) for k in range(t, stop))
                if i + 1 < len(own):
                    out[t] = ("next", own[i + 1], R)
                elif finished:
                    out[t] = ("terminal", None, R)
                elif last_player[n] == p:
                    out[t] = ("cutoff", None, R)
                else:
                    out[t] = ("unknown", None, R)
        start = end + 1
    return out


def ref_gae(values, rewards, dones, players, last_value, last_player, gamma, lam):
    T, N = values.shape
    adv = np.zeros((T, N))
    valid = np.zeros((T, N), dtype=bool)
    for n in range(N):
        dec = _decisions(rewards, dones, players, last_player, n)
        A = {}
        for t in reversed(range(T)):
            kind, s, R = dec[t]
            v = values[t, n]
            if kind == "terminal":
                A[t] = R - v
            elif kind == "cutoff":
                A[t] = R + gamma * last_value[n] - v
            elif kind == "next":
                trace = A[s] if A[s] is not None else 0.0
                A[t] = R + gamma * values[s, n] - v + gamma * lam * trace
            else:
                A[t] = None
            valid[t, n] = A[t] is not None
            adv[t, n] = A[t] if A[t] is not None else 0.0
    return adv, adv + values, valid


def ref_q_lambda(q_max, rewards, dones, players, traces, last_q, last_player, gamma):
    T, N = q_max.shape
    out = np.zeros((T, N))
    valid = np.zeros((T, N), dtype=bool)
    for n in range(N):
        dec = _decisions(rewards, dones, players, last_player, n)
        G = {}
        for t in reversed(range(T)):
            kind, s, R = dec[t]
            if kind == "terminal":
                G[t] = R
            elif kind == "cutoff":
                G[t] = R + gamma * last_q[n]
            elif kind == "next" and G[s] is None:
                G[t] = R + gamma * q_max[s, n]
            elif kind == "next":
                c = traces[s, n]
                G[t] = R + gamma * ((1 - c) * q_max[s, n] + c * G[s])
            else:
                G[t] = None
            valid[t, n] = G[t] is not None
            out[t, n] = G[t] if G[t] is not None else 0.0
    return out, valid


def _run_gae(fn, values, rewards, dones, players, last_value, last_player, g, lam):
    out = fn(
        jnp.asarray(values, jnp.float32),
        jnp.asarray(rewards, jnp.float32),
        jnp.asarray(dones),
        jnp.asarray(players, jnp.int32),
        jnp.asarray(last_value, jnp.float32),
        jnp.asarray(last_player, jnp.int32),
        g,
        lam,
    )
    return [np.asarray(x) for x in out]


def _run_q(fn, q_max, rewards, dones, players, traces, last_q, last_player, g):
    out = fn(
        jnp.asarray(q_max, jnp.float32),
        jnp.asarray(rewards, jnp.float32),
        jnp.asarray(dones),
        jnp.asarray(players, jnp.int32),
        jnp.asarray(traces, jnp.float32),
        jnp.asarray(last_q, jnp.float32),
        jnp.asarray(last_player, jnp.int32),
        g,
    )
    return [np.asarray(x) for x in out]


def _check_all(values, q_max, traces, rewards, dones, players, last_player, rs):
    """All four target functions vs the reference for several (gamma, lambda)."""
    last_value = rs.randn(values.shape[1])
    last_q = rs.randn(values.shape[1])
    for gamma, lam in [(1.0, 1.0), (1.0, 0.95), (1.0, 0.0), (0.9, 0.5)]:
        ra, rt, rv = ref_gae(
            values, rewards, dones, players, last_value, last_player, gamma, lam
        )
        for name, fn in GAE_FNS.items():
            a, tg, v = _run_gae(
                fn, values, rewards, dones, players, last_value, last_player, gamma, lam
            )
            np.testing.assert_array_equal(v, rv, err_msg=name)
            np.testing.assert_allclose(a, ra, atol=1e-5, err_msg=name)
            np.testing.assert_allclose(tg[v], rt[rv], atol=1e-5, err_msg=name)
        tr = lam * traces
        rq, rqv = ref_q_lambda(
            q_max, rewards, dones, players, tr, last_q, last_player, gamma
        )
        for name, fn in Q_FNS.items():
            tq, vq = _run_q(
                fn, q_max, rewards, dones, players, tr, last_q, last_player, gamma
            )
            np.testing.assert_array_equal(vq, rqv, err_msg=name)
            np.testing.assert_allclose(tq[vq], rq[rqv], atol=1e-5, err_msg=name)
            assert (tq[~vq] == 0).all(), name


# ------------------------------------------------------------- Kuhn rollouts
@pytest.fixture(scope="module")
def env():
    return make("kuhn_poker")


def _scripted(env, script, seed):
    """Plays the actions in script (auto-resetting) with a fixed deal sequence."""
    step = jax.jit(env.step)
    state, _ = env.reset(jax.random.PRNGKey(seed))
    players, rewards, dones = [], [], []
    for t, a in enumerate(script):
        players.append(int(state.current_player_idx))
        state, _, r, _, d, _ = step(jax.random.PRNGKey(1000 + t), state, jnp.int32(a))
        rewards.append(np.asarray(r))
        dones.append(bool(d))
    return (
        np.array(players)[:, None],
        np.array(rewards)[:, None, :],
        np.array(dones)[:, None],
        np.array([int(state.current_player_idx)]),
    )


def test_targets_scripted_kuhn(env) -> None:
    """Pass-bet-call, bet-fold, pass-pass, then a cut after pass-bet."""
    script = [PASS, BET, BET, BET, PASS, PASS, PASS, PASS, BET]
    players, rewards, dones, last_player = _scripted(env, script, seed=3)
    np.testing.assert_array_equal(dones[:, 0], [0, 0, 1, 0, 1, 0, 1, 0, 0])
    # the cut: the opener passed, the other player bet, the opener is to act
    assert last_player[0] == players[7, 0] != players[8, 0]
    T = len(script)
    rs = np.random.RandomState(0)
    values = 0.1 * np.arange(1, T + 1)[:, None]
    q_max = np.arange(1, T + 1, dtype=np.float64)[:, None]
    traces = np.ones((T, 1))
    traces[2, 0] = 0.0  # cut the trace at the call
    _check_all(values, q_max, traces, rewards, dones, players, last_player, rs)
    # extra non-terminal rewards for both players on every step
    extra = rs.randn(*rewards.shape)
    _check_all(values, q_max, traces, rewards + extra, dones, players, last_player, rs)

    # Q(lambda = 0) by hand: the opener's pass bootstraps from its own call
    # (q_max[2] = 3), not from the next state; the bettor in the cut-off hand
    # has an unknown outcome.
    tq, vq = _run_q(
        Q_FNS["selfplay"], q_max, rewards, dones, players,
        np.zeros((T, 1)), np.array([10.0]), last_player, 1.0,
    )
    r = rewards[:, 0, :]
    p = players[:, 0]
    expected = [
        3.0,  # opener's pass -> its call at t = 2
        r[2, p[1]],
        r[2, p[2]],
        r[4, p[3]],
        r[4, p[4]],
        r[6, p[5]],
        r[6, p[6]],
        10.0,  # opener's pass in the cut hand -> last_q
    ]
    np.testing.assert_allclose(tq[:8, 0], expected, atol=1e-6)
    np.testing.assert_array_equal(vq[:, 0], [1] * 8 + [0])


def _random_rollout(env, num_envs, num_steps, seed):
    rng = jax.random.PRNGKey(seed)
    state, _ = jax.vmap(env.reset)(jax.random.split(rng, num_envs))

    def body(state, key):
        k1, k2 = jax.random.split(key)
        mask = jax.vmap(env.get_avail_actions)(state)
        action = jax.random.categorical(k1, jnp.where(mask, 0.0, -jnp.inf))
        player = state.current_player_idx
        state, _, reward, _, done, _ = jax.vmap(env.step)(
            jax.random.split(k2, num_envs), state, action
        )
        return state, (player, reward, done)

    state, (players, rewards, dones) = jax.lax.scan(
        body, state, jax.random.split(rng, num_steps)
    )
    return (
        np.asarray(players),
        np.asarray(rewards),
        np.asarray(dones),
        np.asarray(state.current_player_idx),
    )


@pytest.mark.parametrize("seed", range(4))
def test_targets_random_kuhn(env, seed: int) -> None:
    """Random Kuhn rollouts, with extra non-terminal rewards on 20% of steps."""
    players, rewards, dones, last_player = _random_rollout(env, 48, 37, seed)
    rs = np.random.RandomState(seed)
    T, N = players.shape
    extra = (rs.rand(T, N, 2) < 0.2) * rs.randn(T, N, 2)
    traces = (rs.rand(T, N) < 0.7).astype(np.float64)
    _check_all(
        rs.randn(T, N), rs.randn(T, N), traces, rewards + extra, dones, players,
        last_player, rs,
    )


@pytest.mark.parametrize("seed", range(4))
def test_targets_random_turns(seed: int) -> None:
    """Arbitrary turn orders (the same player may act several times in a row)."""
    rs = np.random.RandomState(100 + seed)
    T, N = 29, 32
    players = rs.randint(0, 2, size=(T, N))
    dones = rs.rand(T, N) < 0.25
    rewards = (rs.rand(T, N, 2) < 0.4) * rs.randn(T, N, 2)
    last_player = rs.randint(0, 2, size=N)
    traces = (rs.rand(T, N) < 0.7).astype(np.float64)
    _check_all(
        rs.randn(T, N), rs.randn(T, N), traces, rewards, dones, players,
        last_player, rs,
    )


# ------------------------------------------------------------ NFSP runs
EXAMPLES = os.path.dirname(selfplay_common.__file__)


@pytest.mark.parametrize("method", ["ppo", "pqn"])
def test_nfsp_run_exact_and_vs_random(tmp_path, method: str) -> None:
    """6 updates, exact evaluation every 2 (and after the last), evaluation
    against random every 4 (and after the last)."""
    register_resolvers()
    cfg = OmegaConf.load(os.path.join(EXAMPLES, "kuhn", f"config_{method}_nfsp.yaml"))
    del cfg["hydra"]
    cfg.merge_with_dotlist([
        "num_seeds=1", "num_timesteps=768", "num_envs=8",
        "num_steps_per_env_per_update=16", "num_minibatches=2", "num_epochs=1",
        "fc_dim_size=16", "sl_reservoir_capacity=200", "sl_batch_size=8",
        "sl_num_steps_per_update=2", "exact_eval_interval=2", "compare_episodes=4",
        "compare_interval=4", "save_checkpoints=false", f"save_dir={tmp_path}",
    ])
    config = OmegaConf.to_container(cfg, resolve=True)
    algorithm = PPONFSP if method == "ppo" else PQNNFSP
    rows = read_results(selfplay_common.run(config, selfplay_common.kuhn_game, algorithm))
    assert [r["update_step"] for r in rows] == list(range(6))
    for r in rows:
        u = r["update_step"]
        exact = u % 2 == 0 or u == 5
        assert ("exploitability" in r) == ("br_exploitability" in r) == exact
        assert ("value_vs_random" in r) == ("game/p0_bet_jack" in r) == exact
        if exact:
            assert 0.0 <= r["exploitability"] < 1.0
            assert 0.0 <= r["br_exploitability"] <= 2.0  # payoffs are at most 2
        sampled = {k for k in r if selfplay_common.is_eval_metric(k)}
        own = {k for k in sampled if "_br_vs_" not in k}
        br = {k[: -len("_br_vs_random")] + "_vs_random" for k in sampled - own}
        assert (len(own) > 0) == (u % 4 == 0 or u == 5)
        assert br == own
        if own:
            for name in ("vs_random", "br_vs_random"):
                _check_vs_random(r, name, 4)


def _check_vs_random(record: dict, name: str, n: int) -> None:
    """The evaluation against random of one policy: n complete Kuhn hands."""
    win, loss, draw = (record[f"{k}_rate_{name}"] for k in ("win", "loss", "draw"))
    assert win + loss + draw == pytest.approx(1.0)
    assert draw == 0.0  # no ties in Kuhn
    assert win * n == pytest.approx(round(win * n), abs=1e-4)  # n hands
    assert record[f"win_rate_decided_{name}"] == pytest.approx(win)
    assert 2.0 <= record[f"avg_episode_length_{name}"] <= 3.0  # complete hands
    ret = record[f"avg_return_{name}"]
    assert -2.0 <= ret <= 2.0 and ret * n == pytest.approx(round(ret * n), abs=1e-4)


# ------------------------------------------------------- policy helpers
def _env_infosets(env):
    """(obs, infoset key) for every decision of every deal and start player."""
    step = jax.jit(env.step_env)
    out = []
    for hands, start in itertools.product(itertools.permutations(range(3), 2), (0, 1)):
        for history in [(), (PASS,), (BET,), (PASS, BET)]:
            state, _ = env.reset(jax.random.PRNGKey(0))
            state = state.replace(
                agent_hands=jnp.array(hands, jnp.int32),
                start_player_idx=jnp.int32(start),
                current_player_idx=jnp.int32(start),
            )
            for a in history:
                state, *_ = step(jax.random.PRNGKey(0), state, jnp.int32(a))
            card = hands[int(state.current_player_idx)]
            out.append(
                (np.asarray(env.obs_from_state(state)), ke.infoset_key(card, history))
            )
    return out


def test_infoset_obs_match_env(env) -> None:
    """Row i of INFOSET_OBS is the env observation at INFOSETS[i] for either
    start player (the model's player 0 is the env player who acts first)."""
    seen = set()
    for obs, key in _env_infosets(env):
        np.testing.assert_array_equal(obs, ke.INFOSET_OBS[ke.INFOSETS.index(key)])
        seen.add(key)
    assert seen == set(ke.INFOSETS)


def test_policy_array_from_qnetwork_is_greedy() -> None:
    rs = np.random.RandomState(0)
    q_table = rs.randn(len(ke.INFOSETS), 2).astype(np.float32)
    rows = {tuple(o): q for o, q in zip(ke.INFOSET_OBS, q_table)}

    def apply(params, obs):
        return jnp.asarray(np.stack([rows[tuple(o)] for o in np.asarray(obs)]))

    policy = np.asarray(ke.policy_array_from_qnetwork(apply, None))
    np.testing.assert_array_equal(policy, np.eye(2)[q_table.argmax(-1)])

    # a real Q-network, inside jit
    net = QNetworkDiscreteMLP(action_dim=2, hidden_dim=16)
    params = net.init(jax.random.PRNGKey(0), jnp.zeros((1, 9)))
    policy = np.asarray(
        jax.jit(lambda p: ke.policy_array_from_qnetwork(net.apply, p))(params)
    )
    q = np.asarray(net.apply(params, jnp.asarray(ke.INFOSET_OBS)))
    np.testing.assert_array_equal(policy, np.eye(2)[q.argmax(-1)])
    assert set(np.unique(policy)) <= {0.0, 1.0}


def test_policy_array_from_network() -> None:
    """softmax(logits) at every infoset, for actor-critic and actor networks."""
    for net in (
        ActorCriticDiscreteMLP(action_dim=2, hidden_dim=16),
        ActorDiscreteMLP(action_dim=2, hidden_dim=16),
    ):
        params = net.init(jax.random.PRNGKey(1), jnp.zeros((1, 9)))
        params = jax.tree_util.tree_map(lambda x: x * 3.0, params)  # not uniform
        policy = np.asarray(
            jax.jit(lambda p: ke.policy_array_from_network(net.apply, p))(params)
        )
        for i, key in enumerate(ke.INFOSETS):
            out = net.apply(params, jnp.asarray(ke._infoset_to_obs(key)))
            logits = np.asarray(out[0] if isinstance(out, tuple) else out, np.float64)
            probs = np.exp(logits - logits.max())
            np.testing.assert_allclose(policy[i], probs / probs.sum(), atol=1e-6)


def test_exploitability_from_policy_array() -> None:
    uniform = np.full((len(ke.INFOSETS), 2), 0.5)
    assert abs(ke.exploitability_from_policy_array(uniform) - 0.458333) < 1e-6
    for alpha in (0.0, 0.1, 1.0 / 3.0):
        nash = ke.nash_equilibrium(alpha)
        table = np.stack([nash(k) for k in ke.INFOSETS])
        assert abs(ke.exploitability_from_policy_array(table)) < 1e-12
    rs = np.random.RandomState(0)
    for _ in range(5):
        p_bet = rs.rand(len(ke.INFOSETS))
        table = np.stack([1 - p_bet, p_bet], axis=-1)
        direct = ke.exploitability(lambda k: table[ke.INFOSETS.index(k)])
        assert ke.exploitability_from_policy_array(table) == pytest.approx(direct)
