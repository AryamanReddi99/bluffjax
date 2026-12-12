"""Exact best-response quality of Leduc NFSP (bluffjax/utils/game_utils/
leduc_br_gap.py) and NFSP's log_br_gap (bluffjax/examples/nfsp_common.py):

- hand_mixture is the behaviour strategy of the per-hand mixture: against any
  fixed policy its value equals (1 - eta) * value vs avg + eta * value vs BR
  (values are linear in realization plans), and it reduces to avg / br at
  eta = 0 / 1 on the infosets those policies reach;
- an exact best-response table has gap 0 (also against the mixture at
  eta = 0, where it is the average policy), a softened one a positive gap,
  a uniform table a positive gap, and the exact BR value against the average
  policy is its exploitability;
- a short Leduc PPO-NFSP and PQN-NFSP run with log_br_gap logs the gap
  metrics at exactly the exact-evaluation updates, br_value_vs_avg equal to
  the logged exploitability and learned_value_vs_avg to the value of the
  checkpointed BR's table against the checkpointed average policy;
- log_br_gap is refused without an exact best-response gap (Kuhn) and with
  br_mode_scheme learner_seat.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from omegaconf import OmegaConf

from bluffjax.examples import selfplay_common
from bluffjax.examples.nfsp_common import PPONFSP, PQNNFSP
from bluffjax.examples.run_utils import load_params, read_results
from bluffjax.networks.mlp import (
    ActorCriticDiscreteMLP,
    ActorDiscreteMLP,
    QNetworkDiscreteMLP,
)
from bluffjax.utils.game_utils import leduc_exploitability as L
from bluffjax.utils.game_utils.leduc_br_gap import br_gap_metrics, hand_mixture
from bluffjax.utils.paths import register_resolvers

LEGAL = L._infoset_inputs(L._INFOSET_LIST)[1]


def _random_table(seed: int, sharp: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=LEGAL.shape) * sharp
    logits = np.where(LEGAL, logits, -np.inf)
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _value(table_i: np.ndarray, table_opp: np.ndarray, i: int) -> float:
    f_i = L._policy_from_array_callable(table_i, L._KEY_TO_IDX)
    f_o = L._policy_from_array_callable(table_opp, L._KEY_TO_IDX)
    root = L.initial_state()
    return L._state_values(root, lambda s: f_i(s) if s.current_player == i else f_o(s))[i]


def _exact_br_table(avg: np.ndarray) -> np.ndarray:
    table = np.zeros_like(avg)
    f = L._policy_from_array_callable(avg, L._KEY_TO_IDX)
    for i in (0, 1):
        solver = L.BestResponseSolver(L.initial_state(), i, f)
        for key in solver.infosets:
            table[L._KEY_TO_IDX[key], solver.best_response_action(key)] = 1.0
    # infosets no opponent action reaches: any legal action
    empty = table.sum(1) == 0
    table[empty] = LEGAL[empty] / LEGAL[empty].sum(1, keepdims=True)
    return table


@pytest.mark.parametrize("eta", [0.1, 0.5])
def test_hand_mixture_is_per_hand_mixing(eta):
    avg, br, me = _random_table(0), _random_table(1, sharp=3.0), _random_table(2)
    mix = hand_mixture(avg, br, eta)
    assert np.allclose(mix.sum(1), 1.0) and np.all(mix[~LEGAL] == 0)
    for i in (0, 1):
        want = (1 - eta) * _value(me, avg, i) + eta * _value(me, br, i)
        assert _value(me, mix, i) == pytest.approx(want, abs=1e-10)
    # a per-infoset average is not the same strategy
    naive = (1 - eta) * avg + eta * br
    assert not np.allclose(naive, mix)


def test_hand_mixture_limits():
    avg, br = _random_table(3), _random_table(4)
    assert np.allclose(hand_mixture(avg, br, 0.0), avg)
    assert np.allclose(hand_mixture(avg, br, 1.0), br)  # br reaches every infoset
    assert np.allclose(hand_mixture(avg, avg, 0.3), avg)


def test_br_gap_metrics():
    avg = _random_table(5)
    exact = _exact_br_table(avg)
    m = br_gap_metrics(avg, exact, 0.1)
    assert m["br_value_vs_avg"] == pytest.approx(
        L.exploitability_from_policy_array(avg, L._KEY_TO_IDX), abs=1e-10
    )
    assert m["br_gap_vs_avg"] == pytest.approx(0.0, abs=1e-10)
    assert m["learned_value_vs_avg"] == pytest.approx(m["br_value_vs_avg"], abs=1e-10)
    assert m["br_gap_vs_mix"] >= -1e-10
    uniform = LEGAL / LEGAL.sum(1, keepdims=True)
    m_u = br_gap_metrics(avg, uniform, 0.1)
    assert m_u["br_gap_vs_avg"] > 0.1 and m_u["br_gap_vs_mix"] > 0.1
    assert m_u["br_value_vs_avg"] == pytest.approx(m["br_value_vs_avg"], abs=1e-10)


def test_br_gap_metrics_soft_and_eta_zero():
    """At eta = 0 the mixture is the average policy; softening an exact BR
    loses value against it."""
    avg = _random_table(6)
    exact = _exact_br_table(avg)
    m = br_gap_metrics(avg, exact, 0.0)
    assert m["br_gap_vs_mix"] == pytest.approx(0.0, abs=1e-10)
    uniform = LEGAL / LEGAL.sum(1, keepdims=True)
    soft = br_gap_metrics(avg, 0.6 * exact + 0.4 * uniform, 0.0)
    assert soft["br_gap_vs_avg"] > 1e-3
    expl = L.exploitability_from_policy_array(uniform, L._KEY_TO_IDX)
    m_u = br_gap_metrics(uniform, uniform, 0.1)  # uniform's value against itself is 0
    assert m_u["br_gap_vs_avg"] == pytest.approx(expl, abs=1e-9)
    assert m_u["br_gap_vs_mix"] == pytest.approx(expl, abs=1e-9)


EXAMPLES = os.path.dirname(selfplay_common.__file__)
GAP_KEYS = {f"{p}_vs_{o}" for p in ("br_value", "learned_value", "br_gap") for o in ("avg", "mix")}


def _config(game, method, tmp_path, **kw):
    register_resolvers()
    cfg = OmegaConf.load(os.path.join(EXAMPLES, game, f"config_{method}_nfsp.yaml"))
    del cfg["hydra"]
    config = OmegaConf.to_container(cfg, resolve=True)
    config.update(
        num_seeds=1, num_timesteps=4 * 64, num_envs=8, num_steps_per_env_per_update=8,
        num_epochs=1, num_minibatches=2, lr=1e-3, fc_dim_size=16,
        sl_reservoir_capacity=64, sl_batch_size=8, sl_num_steps_per_update=2,
        sl_lr=1e-3, anticipatory_eta=0.3, exact_eval_interval=2, compare=False,
        save_checkpoints=True, save_dir=str(tmp_path), log_br_gap=True,
    )
    config.update(kw)
    return config


@pytest.mark.parametrize("method", ["ppo", "pqn"])
def test_log_br_gap_run(tmp_path, method):
    algorithm = PPONFSP if method == "ppo" else PQNNFSP
    config = _config("leduc", method, tmp_path)
    run_dir = selfplay_common.run(config, selfplay_common.leduc_game, algorithm)
    rows = read_results(run_dir)
    assert [r["update_step"] for r in rows] == [0, 1, 2, 3]
    for r in rows:
        if r["update_step"] in (0, 2, 3):  # exact_eval_interval 2 and the last
            assert GAP_KEYS <= set(r)
            assert r["br_value_vs_avg"] == pytest.approx(r["exploitability"], abs=1e-6)
            assert r["br_gap_vs_avg"] >= -1e-9 and r["br_gap_vs_mix"] >= -1e-9
            for o in ("avg", "mix"):
                assert r[f"br_gap_vs_{o}"] == pytest.approx(
                    r[f"br_value_vs_{o}"] - r[f"learned_value_vs_{o}"], abs=1e-9
                )
        else:
            assert not GAP_KEYS & set(r)
    # the last update's gaps are those of the full checkpoints' tables
    obs = jnp.zeros((24,))
    avg_net = ActorDiscreteMLP(3, 16)
    avg = load_params(
        os.path.join(run_dir, "full", "avg_policy_0.msgpack"),
        avg_net.init(jax.random.PRNGKey(0), obs),
    )
    avg_table = np.asarray(L.policy_array_from_network(
        lambda p, o: (avg_net.apply(p, o), None), avg, L._INFOSET_LIST
    ), np.float64)
    if method == "ppo":
        br_net = ActorCriticDiscreteMLP(3, 16)
        br = load_params(
            os.path.join(run_dir, "full", "br_0.msgpack"), br_net.init(jax.random.PRNGKey(0), obs)
        )
        br_table = L.policy_array_from_network(br_net.apply, br, L._INFOSET_LIST)
    else:
        br_net = QNetworkDiscreteMLP(3, 16)
        br = load_params(
            os.path.join(run_dir, "full", "br_0.msgpack"), br_net.init(jax.random.PRNGKey(0), obs)
        )
        br_table = L.policy_array_from_qnetwork(br_net.apply, br, L._INFOSET_LIST)
    want = br_gap_metrics(avg_table, np.asarray(br_table, np.float64), 0.3)
    for k in GAP_KEYS:
        assert rows[-1][k] == pytest.approx(want[k], abs=1e-4), k


def test_log_br_gap_refused(tmp_path):
    config = _config("kuhn", "ppo", tmp_path)
    with pytest.raises(ValueError, match="log_br_gap"):
        selfplay_common.run(config, selfplay_common.kuhn_game, PPONFSP)
    config = _config("leduc", "ppo", tmp_path, br_mode_scheme="learner_seat")
    with pytest.raises(ValueError, match="log_br_gap"):
        selfplay_common.run(config, selfplay_common.leduc_game, PPONFSP)
