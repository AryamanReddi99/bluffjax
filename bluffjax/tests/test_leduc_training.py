"""Run directory, results log, game metrics and half/full checkpoints of the
Leduc CFR and Deep CFR scripts (bluffjax/examples/leduc), from tiny CPU runs
of their main() (argparse, exactly as from the command line).

- CFR and Deep CFR evaluate after iteration 1, every eval_interval, at the
  half point and at the end, and have the flags, config.yaml and wandb names
  shared with the Kuhn scripts and the RL scripts; the logged game metrics
  are those of the saved policies.
(The self-play PPO / PQN / MMD scripts are checked in
bluffjax/tests/test_selfplay.py, the NFSP ones in bluffjax/tests/test_nfsp.py.)
"""

import glob
import os

import yaml

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.examples.leduc import leduc_cfr, leduc_deep_cfr
from bluffjax.examples.run_utils import load_params, read_results
from bluffjax.metrics.leduc_holdem import TOTAL_NAMES, log_metrics
from bluffjax.utils.game_utils import leduc_exploitability as leduc


def _max_diff(a, b):
    leaves = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in leaves)


def _assert_same(a, b):
    """Equal networks (up to the rounding of differently compiled programs)."""
    assert _max_diff(a, b) < 1e-6, _max_diff(a, b)


def _assert_different(a, b):
    assert _max_diff(a, b) > 1e-4, _max_diff(a, b)


def _assert_logged(record, prefix, policy):
    for key, want in log_metrics(prefix, policy).items():
        got = record[key]
        if np.isnan(want):
            assert np.isnan(got), key
        else:
            assert got == pytest.approx(want, rel=1e-5, abs=1e-6), key


def test_cfr_run(tmp_path):
    leduc_cfr.main(
        ["--iterations", "6", "--eval_interval", "4", "--save_dir", str(tmp_path),
         "--save_checkpoints"]
    )
    (run_dir,) = glob.glob(f"{tmp_path}/leduc_cfr_*")
    records = read_results(run_dir)
    assert [r["iteration"] for r in records] == [1, 3, 4, 6]  # 1, half, every 4, last
    assert all(r["seed_index"] == 0 for r in records)
    found = {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir) for f in files
    }
    assert found == {
        "config.yaml", "results.jsonl",
        "half/average_policy.msgpack", "full/average_policy.msgpack",
    }
    half = leduc_cfr.load_average_policy(os.path.join(run_dir, "half", "average_policy.msgpack"))
    full = leduc_cfr.load_average_policy(os.path.join(run_dir, "full", "average_policy.msgpack"))
    # CFR is deterministic: a solver run for 3 / 6 iterations has these strategies
    for iterations, policy, record in ((3, half, records[1]), (6, full, records[3])):
        solver = leduc_cfr.run_cfr(iterations, 100)
        np.testing.assert_array_equal(policy, solver.average_policy_array())
        assert record["exploitability"] == pytest.approx(solver.exploitability(), abs=1e-12)
        assert record["value_vs_random"] == pytest.approx(
            leduc.value_vs_random_from_policy_array(policy, leduc._KEY_TO_IDX), abs=1e-12
        )
        _assert_logged(record, "game", policy)
    assert not np.array_equal(half, full)


def test_cfr_policy_array_matches_average_policy():
    """The array is the solver's average strategy at every infoset (state by
    state over the whole tree), so its exploitability is the solver's."""
    solver = leduc_cfr.run_cfr(2, 100)
    policy = solver.average_policy_array()
    np.testing.assert_allclose(policy.sum(axis=1), 1.0)

    def visit(state):
        if state.is_terminal():
            return
        if not state.is_chance_node():
            row = policy[leduc._KEY_TO_IDX[state.info_state_key(state.current_player)]]
            for a, p in solver.average_policy(state).items():
                assert row[a] == pytest.approx(p, abs=1e-15)
        for action in state.legal_actions():
            visit(state.child(action))

    visit(leduc.initial_state())
    expl = leduc.exploitability_from_policy_array(policy, leduc._KEY_TO_IDX)
    assert expl == pytest.approx(solver.exploitability(), abs=1e-12)


def test_cfr_checkpoint_rows_identify_infosets(tmp_path):
    """Rows are matched by their infoset fields, not by position."""
    from bluffjax.examples.run_utils import save_params

    policy = np.random.default_rng(0).dirichlet(np.ones(3), size=len(leduc._INFOSET_LIST))
    tree = leduc_cfr.policy_checkpoint(policy, 5)
    perm = np.random.default_rng(1).permutation(len(policy))
    shuffled = {k: (v[perm] if v.ndim else v) for k, v in tree.items()}
    path = save_params(str(tmp_path), "full", "average_policy", shuffled)
    np.testing.assert_array_equal(leduc_cfr.load_average_policy(path), policy)
    # a duplicated infoset is refused
    shuffled["player"] = shuffled["player"].copy()
    shuffled["player"][0] = 1 - shuffled["player"][0]
    path = save_params(str(tmp_path), "full", "average_policy", shuffled)
    with pytest.raises(KeyError):
        leduc_cfr.load_average_policy(path)


# Flags, config.yaml and wandb names shared by the CFR and Deep CFR scripts of
# Kuhn and Leduc (bluffjax/tests/test_kuhn_runs.py checks the Kuhn ones)
SHARED_FLAGS = {
    "iterations", "eval_interval", "seed", "save_dir", "job_type", "wandb",
    "project", "save_checkpoints",
}


class _WandbRun:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def log(self, metrics):
        pass

    def finish(self):
        pass


@pytest.mark.parametrize("name", ["leduc_cfr", "leduc_deep_cfr"])
def test_cfr_flags_config_and_wandb(monkeypatch, tmp_path, name):
    mod = {"leduc_cfr": leduc_cfr, "leduc_deep_cfr": leduc_deep_cfr}[name]
    defaults = vars(mod.parse_args([]))
    deep = name == "leduc_deep_cfr"
    assert SHARED_FLAGS | ({"num_seeds"} if deep else set()) <= set(defaults)
    assert defaults["job_type"] == name and defaults["project"] == "bluffjax"
    assert defaults["seed"] == 0 and defaults["wandb"] is False
    assert defaults["save_checkpoints"] is True
    assert (defaults["iterations"], defaults["eval_interval"]) == ((1000, 250) if deep else (2000, 100))
    assert defaults["save_dir"].endswith(os.path.join("checkpoints", "leduc"))
    assert mod.parse_args(["--wandb"]).wandb and not mod.parse_args(["--no-wandb"]).wandb
    runs = []
    monkeypatch.setattr(mod.wandb, "init", lambda **kw: runs.append(_WandbRun(**kw)) or runs[-1])
    argv = ["--iterations", "2", "--seed", "3", "--save_dir", str(tmp_path), "--wandb"]
    if deep:
        argv += ["--num_seeds", "2", "--traversals", "2", "--hidden_sizes", "4",
                 "--batch_size", "4", "--advantage_train_steps", "1",
                 "--policy_train_steps", "1", "--memory_capacity", "50"]
    mod.main(argv)
    (run_dir,) = glob.glob(f"{tmp_path}/{name}_*")
    with open(os.path.join(run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    assert config["env_name"] == "leduc_poker" and config["seed"] == 3
    assert config["num_seeds"] == (2 if deep else 1) and config["half_iterations"] == 1
    assert SHARED_FLAGS <= set(config)
    assert [r.kwargs["name"] for r in runs] == (["3_0", "3_1"] if deep else ["3_0"])
    for r in runs:
        assert r.kwargs["project"] == "bluffjax" and r.kwargs["mode"] is None
        assert r.kwargs["job_type"] == f"{name}_leduc_poker"
        assert r.kwargs["group"].startswith("leduc_poker_")
        assert r.kwargs["config"]["env_name"] == "leduc_poker"


DEEP_CFR_ARGS = [
    "--traversals", "5", "--eval_interval", "3", "--policy_train_steps", "20",
    "--advantage_train_steps", "10", "--batch_size", "16", "--memory_capacity", "500",
    "--hidden_sizes", "8", "8", "--save_checkpoints",
    # without SD-CFR and with the strategy memory as large as the advantage
    # memories (the defaults are the Leduc push's full scale)
    "--no-sd_cfr", "--strategy_memory_capacity", "500",
]


def test_deep_cfr_run(tmp_path):
    leduc_deep_cfr.main(
        ["--iterations", "4", "--num_seeds", "2", "--save_dir", f"{tmp_path}/runs", *DEEP_CFR_ARGS]
    )
    (run_dir,) = glob.glob(f"{tmp_path}/runs/leduc_deep_cfr_*")
    records = read_results(run_dir)
    for i in range(2):
        rows = [r for r in records if r["seed_index"] == i]
        assert [r["iteration"] for r in rows] == [1, 2, 3, 4]
        assert [r["traversals"] for r in rows] == [10, 20, 30, 40]
        for row in rows:  # 1, half (2), every 3, last: all evaluated
            assert {f"game/{n}" for n in TOTAL_NAMES} <= set(row)
            assert "exploitability" in row and "advantage_loss_p1" in row
            assert "value_vs_random" in row
    found = {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir) for f in files
    }
    assert found == {"config.yaml", "results.jsonl"} | {
        f"{stage}/avg_policy_{i}.msgpack" for stage in ("half", "full") for i in range(2)
    }
    template = leduc_deep_cfr.policy_network([8, 8]).init(
        jax.random.PRNGKey(0), jnp.zeros((1, leduc_deep_cfr.INFO_STATE_SIZE))
    )
    loaded = {
        (stage, i): load_params(os.path.join(run_dir, stage, f"avg_policy_{i}.msgpack"), template)
        for stage in ("half", "full") for i in range(2)
    }
    for i in range(2):
        rows = {r["iteration"]: r for r in records if r["seed_index"] == i}
        for stage, it in (("half", 2), ("full", 4)):
            policy = leduc_deep_cfr.policy_array(loaded[stage, i], [8, 8])
            assert rows[it]["exploitability"] == pytest.approx(
                leduc_deep_cfr.exploitability(policy), rel=1e-5
            )
            assert rows[it]["value_vs_random"] == pytest.approx(
                leduc.value_vs_random_from_policy_array(policy, leduc._KEY_TO_IDX),
                abs=1e-5,
            )
            _assert_logged(rows[it], "game", policy)
    _assert_different(loaded["full", 0], loaded["full", 1])

    # seed index 1 is seed 0 + 1, and its half checkpoint is the network of
    # a run stopped after 2 iterations
    config = leduc_deep_cfr.parse_args(["--iterations", "2", "--seed", "1", *DEEP_CFR_ARGS])
    os.makedirs(tmp_path / "short")
    leduc_deep_cfr.run_deep_cfr(config, 0, None, str(tmp_path / "short"))
    short = load_params(str(tmp_path / "short" / "full" / "avg_policy_0.msgpack"), template)
    _assert_same(short, loaded["half", 1])
