"""Short real runs of the Kuhn Poker CFR, Deep CFR and ReBeL training scripts
(CPU): the run directory, results.jsonl and the half / full checkpoints.
(The self-play PPO / PQN / MMD scripts are checked in
bluffjax/tests/test_selfplay.py, the NFSP ones in bluffjax/tests/test_nfsp.py.)

- CFR: the half / full checkpoints hold the average strategy after
  iterations // 2 and all iterations with the fields that identify each row's
  infoset (load_average_policy matches rows by them, in any order), the
  iteration count is a flag (default 100), evaluations come after iteration
  1, every eval_interval, at the half point and at the end, and the logged
  metrics (exploitability, value against random, game/) are those of the
  logged tables.
- Deep CFR: seeds run one after the other with seed + i; the policy network is
  also trained (and evaluated) at iterations // 2; the half checkpoint is the
  final policy network of a run of iterations // 2 iterations.
- CFR and Deep CFR: the flags, config.yaml and wandb names are those shared
  with the Leduc scripts and the RL scripts.
- ReBeL: the half value network equals the final one of a run of
  num_update_steps // 2 updates, and the logged metrics (exploitability,
  value against random, game/) are those of the test-time policy of the
  checkpointed networks.
"""

import os

import yaml

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from bluffjax.examples import run_utils
from bluffjax.examples.kuhn import kuhn_cfr, kuhn_deep_cfr, kuhn_rebel
from bluffjax.metrics.kuhn_poker import METRIC_NAMES, policy_metrics
from bluffjax.utils.game_utils import kuhn_exploitability as ke

GAME = [f"game/{name}" for name in METRIC_NAMES]


def _files(run_dir: str) -> set[str]:
    return {
        os.path.relpath(os.path.join(d, f), run_dir)
        for d, _, files in os.walk(run_dir)
        for f in files
    }


def _max_diff(a, b) -> float:
    leaves = zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b))
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in leaves)


def _assert_metrics_close(record: dict, prefix: str, expected: dict, atol: float):
    for name in METRIC_NAMES:
        assert record[f"{prefix}/{name}"] == pytest.approx(expected[name], abs=atol), name


def _by_seed(records: list[dict], key: str) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in records:
        out.setdefault(r["seed_index"], []).append(r)
    return {i: sorted(rs, key=lambda r: r[key]) for i, rs in out.items()}


# ------------------------------------------------------------------ CFR
def test_cfr_run(tmp_path):
    assert kuhn_cfr.parse_args([]).iterations == 2000
    args = [
        "--iterations", "10", "--eval_interval", "3", "--save_dir", str(tmp_path),
        "--save_checkpoints",
    ]
    run_dir = kuhn_cfr.run(kuhn_cfr.parse_args(args))
    assert _files(run_dir) == {
        "config.yaml",
        "results.jsonl",
        "half/average_policy.msgpack",
        "full/average_policy.msgpack",
    }
    paths = {stage: os.path.join(run_dir, f"{stage}/average_policy.msgpack")
             for stage in ("half", "full")}
    half = kuhn_cfr.load_average_policy(paths["half"])
    full = kuhn_cfr.load_average_policy(paths["full"])
    np.testing.assert_array_equal(half, kuhn_cfr.run_cfr(5, eval_interval=100).full_policy)
    np.testing.assert_array_equal(full, kuhn_cfr.run_cfr(10, eval_interval=100).full_policy)
    assert np.abs(half - full).max() > 1e-4
    for stage, iterations in (("half", 5), ("full", 10)):
        tree = run_utils.load_params(paths[stage], kuhn_cfr.policy_checkpoint(half, 0))
        assert int(tree["iterations"]) == iterations
    # after iteration 1, every eval_interval, at the half point and at the end
    records = run_utils.read_results(run_dir)
    assert [r["iteration"] for r in records] == [1, 3, 5, 6, 9, 10]
    assert all(r["seed_index"] == 0 for r in records)
    first = kuhn_cfr.run_cfr(1, eval_interval=100).full_policy
    for record, table in ((records[0], first), (records[2], half), (records[-1], full)):
        _assert_metrics_close(record, "game", policy_metrics(table), 0.0)
        assert record["exploitability"] == ke.exploitability_from_policy_array(table)
        assert record["value_vs_random"] == pytest.approx(
            ke.value_vs_random_from_policy_array(table), abs=1e-12
        )
    # an odd count: the half table after 3 of 7 iterations
    run_dir = kuhn_cfr.run(
        kuhn_cfr.parse_args(
            ["--iterations", "7", "--save_dir", str(tmp_path), "--save_checkpoints"]
        )
    )
    half = kuhn_cfr.load_average_policy(os.path.join(run_dir, "half/average_policy.msgpack"))
    np.testing.assert_array_equal(half, kuhn_cfr.run_cfr(3, eval_interval=100).full_policy)
    records = run_utils.read_results(run_dir)
    assert [r["iteration"] for r in records] == [1, 3, 7]


def test_cfr_checkpoint_rows_identify_infosets(tmp_path):
    """Rows are matched by their infoset fields, not by position."""
    policy = np.random.default_rng(0).dirichlet(np.ones(2), size=len(ke.INFOSETS))
    tree = kuhn_cfr.policy_checkpoint(policy, 5)
    for i, key in enumerate(ke.INFOSETS):  # the fields of the INFOSETS key
        betting = "".join("pb"[a] for a in tree["betting"][i] if a >= 0)
        assert f"{tree['private_card'][i]}{betting}" == key
        assert tree["player"][i] == len(betting) % 2
    assert tree["legal"].all() and int(tree["iterations"]) == 5
    perm = np.random.default_rng(1).permutation(len(policy))
    shuffled = {k: (v[perm] if v.ndim else v) for k, v in tree.items()}
    path = run_utils.save_params(str(tmp_path), "full", "average_policy", shuffled)
    np.testing.assert_array_equal(kuhn_cfr.load_average_policy(path), policy)
    # a duplicated infoset is refused
    shuffled["private_card"] = shuffled["private_card"].copy()
    shuffled["private_card"][0] = (shuffled["private_card"][0] + 1) % 3
    path = run_utils.save_params(str(tmp_path), "full", "average_policy", shuffled)
    with pytest.raises(KeyError):
        kuhn_cfr.load_average_policy(path)


# Flags, config.yaml and wandb names shared by the CFR and Deep CFR scripts of
# Kuhn and Leduc (bluffjax/tests/test_leduc_training.py checks the Leduc ones)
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


@pytest.mark.parametrize("name", ["kuhn_cfr", "kuhn_deep_cfr"])
def test_cfr_flags_config_and_wandb(monkeypatch, tmp_path, name):
    mod = {"kuhn_cfr": kuhn_cfr, "kuhn_deep_cfr": kuhn_deep_cfr}[name]
    defaults = vars(mod.parse_args([]))
    deep = name == "kuhn_deep_cfr"
    assert SHARED_FLAGS | ({"num_seeds"} if deep else set()) <= set(defaults)
    assert defaults["job_type"] == name and defaults["project"] == "bluffjax"
    assert defaults["seed"] == 0 and defaults["wandb"] is False
    assert defaults["save_checkpoints"] is True
    assert (defaults["iterations"], defaults["eval_interval"]) == ((1000, 250) if deep else (2000, 100))
    assert defaults["save_dir"].endswith(os.path.join("checkpoints", "kuhn"))
    assert mod.parse_args(["--wandb"]).wandb and not mod.parse_args(["--no-wandb"]).wandb
    runs = []
    monkeypatch.setattr(mod.wandb, "init", lambda **kw: runs.append(_WandbRun(**kw)) or runs[-1])
    argv = ["--iterations", "2", "--seed", "3", "--save_dir", str(tmp_path), "--wandb"]
    if deep:
        argv += ["--num_seeds", "2", "--traversals", "2", "--hidden_sizes", "4",
                 "--batch_size", "4", "--advantage_train_steps", "1",
                 "--policy_train_steps", "1", "--memory_capacity", "50"]
    mod.main(argv)
    (run_dir,) = os.listdir(tmp_path)
    assert run_dir.startswith(f"{name}_")
    with open(os.path.join(tmp_path, run_dir, "config.yaml")) as f:
        config = yaml.safe_load(f)
    assert config["env_name"] == "kuhn_poker" and config["seed"] == 3
    assert config["num_seeds"] == (2 if deep else 1) and config["half_iterations"] == 1
    assert SHARED_FLAGS <= set(config)
    assert [r.kwargs["name"] for r in runs] == (["3_0", "3_1"] if deep else ["3_0"])
    for r in runs:
        assert r.kwargs["project"] == "bluffjax" and r.kwargs["mode"] is None
        assert r.kwargs["job_type"] == f"{name}_kuhn_poker"
        assert r.kwargs["group"].startswith("kuhn_poker_")
        assert r.kwargs["config"]["env_name"] == "kuhn_poker"


# ------------------------------------------------------------- Deep CFR
def _deep_cfr_args(tmp_path, *extra):
    return kuhn_deep_cfr.parse_args(
        [
            "--traversals", "4",
            "--hidden_sizes", "8", "8",
            "--batch_size", "16",
            "--advantage_train_steps", "5",
            "--policy_train_steps", "10",
            "--memory_capacity", "500",
            # small run without SD-CFR and the strategy memory as large as the
            # advantage memories (the defaults are the Leduc push's full scale)
            "--no-sd_cfr", "--strategy_memory_capacity", "500",
            "--save_dir", str(tmp_path),
            "--save_checkpoints",
            *extra,
        ]
    )


def test_deep_cfr_run(tmp_path):
    assert kuhn_deep_cfr.parse_args([]).num_seeds == 5
    config = _deep_cfr_args(
        tmp_path, "--iterations", "6", "--eval_interval", "4", "--num_seeds", "2"
    )
    run_dir = kuhn_deep_cfr.run(config)
    assert _files(run_dir) == {"config.yaml", "results.jsonl"} | {
        f"{stage}/avg_policy_{i}.msgpack" for stage in ("half", "full") for i in range(2)
    }
    records = _by_seed(run_utils.read_results(run_dir), "iteration")
    assert sorted(records) == [0, 1]
    network = kuhn_deep_cfr.MLP((8, 8), 2)
    template = network.init(jax.random.PRNGKey(0), kuhn_deep_cfr.INFOSET_TENSORS[:1])
    for i, rows in records.items():
        assert [r["iteration"] for r in rows] == list(range(1, 7))
        assert [r["traversals"] for r in rows] == [8 * it for it in range(1, 7)]
        evaluated = [r["iteration"] for r in rows if "exploitability" in r]
        assert evaluated == [1, 3, 4, 6]  # first, half, eval_interval, last
        for r in rows:
            assert (set(GAME) <= set(r)) == ("exploitability" in r)
            assert ("value_vs_random" in r) == ("exploitability" in r)
        for stage, it in (("half", 3), ("full", 6)):
            params = run_utils.load_params(
                run_utils.checkpoint_path(run_dir, stage, "avg_policy", i), template
            )
            table = kuhn_deep_cfr.policy_array(params, (8, 8))
            _assert_metrics_close(rows[it - 1], "game", policy_metrics(table), 1e-6)
            assert rows[it - 1]["exploitability"] == pytest.approx(
                ke.exploitability_from_policy_array(table), abs=1e-6
            )
            assert rows[it - 1]["value_vs_random"] == pytest.approx(
                ke.value_vs_random_from_policy_array(table), abs=1e-6
            )

    # the half network is the final one of a 3-iteration run with the same
    # seeds, and seed index i uses seed + i
    short = kuhn_deep_cfr.run(
        _deep_cfr_args(tmp_path, "--iterations", "3", "--eval_interval", "4", "--num_seeds", "2")
    )
    seed1 = kuhn_deep_cfr.run(
        _deep_cfr_args(
            tmp_path, "--iterations", "3", "--eval_interval", "4", "--num_seeds", "1",
            "--seed", "1"
        )
    )

    def load(d, stage, i):
        return run_utils.load_params(run_utils.checkpoint_path(d, stage, "avg_policy", i), template)

    for i in range(2):
        assert _max_diff(load(run_dir, "half", i), load(short, "full", i)) == 0.0
        assert _max_diff(load(run_dir, "half", i), load(run_dir, "full", i)) > 1e-4
    assert _max_diff(load(seed1, "full", 0), load(short, "full", 1)) == 0.0
    assert _max_diff(load(short, "full", 0), load(short, "full", 1)) > 1e-4


# ---------------------------------------------------------------- ReBeL
def rebel_config(save_dir: str, num_update_steps: int) -> dict:
    return dict(
        num_update_steps=num_update_steps,
        num_subgames_per_update=4,
        cfr_iters=4,
        max_depth=1,
        explore_prob=0.25,
        value_lr=1e-3,
        value_lr_halving_interval=0,
        value_hidden_dim=8,
        max_grad_norm=5.0,
        replay_capacity=32,
        batch_size=8,
        num_value_train_steps=2,
        eval_interval=2,
        save_checkpoints=True,
        save_dir=save_dir,
        env_name="kuhn_poker",
        seed=0,
        num_seeds=2,
        env_kwargs={},
        project="bluffjax",
        job_type="kuhn_rebel",
        wandb=False,
    )


def test_rebel_eval_cfr_iters(tmp_path):
    """eval_cfr_iters and eval_matmul_precision set the test-time solve: the
    logged exploitability is that of the trained network's policy with
    eval_cfr_iters CFR iterations (self play keeps cfr_iters)."""
    config = rebel_config(str(tmp_path), 2)
    config.update(eval_cfr_iters=6, eval_matmul_precision="highest", num_seeds=1)
    run_dir = kuhn_rebel.run(config)
    final = [r for r in run_utils.read_results(run_dir) if "exploitability" in r][-1]
    network = kuhn_rebel.ValueNetwork(hidden_dim=8)
    template = network.init(jax.random.PRNGKey(0), jnp.zeros(kuhn_rebel.PBS_DIM))
    params = run_utils.load_params(
        run_utils.checkpoint_path(run_dir, "full", "value_net", 0), template
    )
    structure = kuhn_rebel.subgame_structure(1)
    with jax.default_matmul_precision("highest"):
        policies = {
            n: np.asarray(jax.jit(lambda p, n=n: kuhn_rebel.test_time_policy(
                kuhn_rebel.network_value_fn(network, p), structure, n))(params))
            for n in (4, 6)
        }
    assert final["exploitability"] == pytest.approx(
        kuhn_rebel.policy_exploitability(policies[6]), abs=1e-6
    )
    assert not np.allclose(policies[4], policies[6])


@pytest.mark.slow
def test_rebel_run(tmp_path):
    config = rebel_config(str(tmp_path), 4)
    run_dir = kuhn_rebel.run(config)
    assert config["half_update_steps"] == 2
    assert _files(run_dir) == {"config.yaml", "results.jsonl", "curves.json"} | {
        f"{stage}/value_net_{i}.msgpack" for stage in ("half", "full") for i in range(2)
    }
    records = _by_seed(run_utils.read_results(run_dir), "num_subgames")
    network = kuhn_rebel.ValueNetwork(hidden_dim=8)
    template = network.init(jax.random.PRNGKey(0), jnp.zeros(kuhn_rebel.PBS_DIM))
    structure = kuhn_rebel.subgame_structure(1)

    @jax.jit
    def table_of(params):
        value_fn = kuhn_rebel.network_value_fn(network, params)
        return kuhn_rebel.test_time_policy(value_fn, structure, 4)

    short = kuhn_rebel.run(rebel_config(str(tmp_path), 2))
    for i, rows in records.items():
        assert [r["num_subgames"] for r in rows] == [0, 8, 16]
        assert [r["updates_completed"] for r in rows] == [0, 2, 4]
        assert "value_loss" not in rows[0] and "value_loss" in rows[1]
        for r in rows:
            assert set(GAME) <= set(r) and "value_vs_random" in r
        loaded = {}
        for stage, row in (("half", rows[1]), ("full", rows[2])):
            params = run_utils.load_params(
                run_utils.checkpoint_path(run_dir, stage, "value_net", i), template
            )
            loaded[stage] = params
            table = kuhn_rebel.policy_array(np.asarray(table_of(params)))
            _assert_metrics_close(row, "game", policy_metrics(table), 1e-5)
            assert row["exploitability"] == pytest.approx(
                ke.exploitability_from_policy_array(table), abs=1e-5
            )
            assert row["value_vs_random"] == pytest.approx(
                ke.value_vs_random_from_policy_array(table), abs=1e-5
            )
        short_full = run_utils.load_params(
            run_utils.checkpoint_path(short, "full", "value_net", i), template
        )
        assert _max_diff(loaded["half"], short_full) < 1e-6
        assert _max_diff(loaded["half"], loaded["full"]) > 1e-4


def test_rebel_policy_array():
    """policy_array maps (public node, card) to the INFOSETS rows."""
    rs = np.random.RandomState(0)
    policy = rs.rand(kuhn_rebel.NUM_NODES, 3, 2)
    table = kuhn_rebel.policy_array(policy)
    for i, key in enumerate(ke.INFOSETS):
        history = tuple(ke.ACTION_PASS if c == "p" else ke.ACTION_BET for c in key[1:])
        row = policy[kuhn_rebel.HISTORIES.index(history), int(key[0])]
        np.testing.assert_allclose(table[i], row / row.sum())
    assert kuhn_rebel.policy_exploitability(policy) == ke.exploitability(
        lambda k: table[ke.INFOSETS.index(k)]
    )
