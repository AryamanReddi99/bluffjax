"""Final evaluation pipeline (bluffjax/benchmarking/final/).

End to end, on tiny runs of every method made by the training scripts' own
run functions and configs (with tiny overrides) in Kuhn Poker, 4-card
Goofspiel (simultaneous moves, exact evaluation) and Kemps (teams,
simultaneous moves), Kuhn PPO with two runs:
- the manifest is checked (wrong method, card count, env, missing
  checkpoint, sweep);
- plan writes the head-to-head manifests and job lists; the exploiter jobs
  are the full checkpoints of every seed and the half ones of the subset,
  and their Hydra overrides compose into the exploiter config with the
  frozen checkpoint and the run's exact env_kwargs; jobs of every method
  run (one through its shell command) and are found again by aggregate;
- evaluate: the exact exploitability of every checkpoint agrees with the
  training run's own record where it has one (the full step; at the half
  step only when exact_eval_interval divides it) and the policy is the
  method's (a uniform-random check in Goofspiel); self-play strategy
  metrics are rates over exactly the requested number of complete games,
  the same deals for every checkpoint;
- head-to-head runs from the planned manifests, and aggregate's tables hold
  mean and Student-t interval over the seeds of every value.
Unit checks of the statistics: mean_ci, fmt, per_seed_rows, field_rows
and exploiter_records against hand-computed values.
"""

import gzip
import json
import math
import os
import shlex
import subprocess
import sys

import jax
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from bluffjax.benchmarking.final import aggregate as A
from bluffjax.benchmarking.final import checkpoints as C
from bluffjax.benchmarking.final import jobs as J
from bluffjax.benchmarking.final import runs as R
from bluffjax.examples import exploiter_common as EC
from bluffjax.examples import rnad_common as rc
from bluffjax.examples import selfplay_common as SC
from bluffjax.examples.goofspiel.goofspiel_rnad import GOOFSPIEL
from bluffjax.examples.head_to_head import evaluate as H
from bluffjax.examples.head_to_head.participants import RANDOM
from bluffjax.examples.kemps.kemps_rnad import KEMPS
from bluffjax.examples.kuhn.kuhn_rnad import KUHN
from bluffjax.examples.mmd_common import MMD
from bluffjax.examples.nfsp_common import PPONFSP, PQNNFSP
from bluffjax.examples.ppo_common import PPO
from bluffjax.examples.pqn_common import PQN
from bluffjax.utils.game_utils import kuhn_exploitability as KE
from bluffjax.utils.paths import REPO_ROOT, register_resolvers

EXAMPLES = os.path.dirname(SC.__file__)
REPO = str(REPO_ROOT)
ALGOS = {"ppo": PPO, "pqn": PQN, "mmd": MMD, "ppo_nfsp": PPONFSP, "pqn_nfsp": PQNNFSP}
RNAD = {"kuhn_poker": KUHN, "goofspiel": GOOFSPIEL, "kemps": KEMPS}
# setting -> (game, num_cards, env overrides)
SETTINGS = {
    "kuhn_poker": ("kuhn_poker", None, []),
    "goofspiel_4": ("goofspiel", 4, ["env_kwargs.num_cards=4"]),
    "kemps": ("kemps", None, ["env_kwargs.max_game_steps=12"]),
}
U, ENVS, STEPS = 5, 8, 8  # self-play updates (half after 2), envs, steps per update
SELFPLAY = [
    "wandb=false", "num_seeds=2", f"num_timesteps={U * ENVS * STEPS}", f"num_envs={ENVS}",
    f"num_steps_per_env_per_update={STEPS}", "num_epochs=1", "num_minibatches=2",
    "fc_dim_size=16", "compare_episodes=4", "compare_interval=2", "save_checkpoints=true",
    "seed=0",
]
NFSP = ["sl_reservoir_capacity=64", "sl_batch_size=8", "sl_num_steps_per_update=2"]
RNAD_TINY = [
    "wandb=false", "num_seeds=2", "num_update_steps=4", "eval_interval=2", "num_envs=4",
    "num_steps_per_env_per_update=3", "compare_episodes=4", "policy_network_layers=[16]",
]
# small exploiter runs: 2 updates of 16 envs x 8 steps
EXPLOITER_TINY = [
    "num_envs=16", "num_steps_per_env_per_update=8", "num_epochs=1", "num_minibatches=2",
    "fc_dim_size=16", "eval_games=256", "save_checkpoints=false",
]
EXPLOITER_STEPS = 2 * 16 * 8
GAMES_PER_CHECKPOINT = 64


def _config(folder: str, method: str, overrides: list[str]) -> dict:
    register_resolvers()
    config = OmegaConf.load(os.path.join(EXAMPLES, folder, f"config_{method}.yaml"))
    del config["hydra"]
    config.merge_with_dotlist(overrides)
    return OmegaConf.to_container(config, resolve=True)


def tiny_run(setting: str, method: str, save_dir: str, seed: int = 0) -> str:
    """A run of the setting's {prefix}_{method}.py: the script's run function
    on its config with tiny overrides."""
    game, _, env = SETTINGS[setting]
    info = R.GAMES[game]
    # exact evaluation every 3 updates: the full record has it, the half
    # one (update 1 of the self-play driver) not; R-NaD every 2 (both)
    common = [f"save_dir={save_dir}", *env]
    if method == "rnad":
        exact = ["exact_eval_interval=2"] if game != "kemps" else []
        config = _config(info.folder, method, [*RNAD_TINY, *common, *exact, f"seed={seed}"])
        return rc.run(config, RNAD[game])
    extra = (NFSP if method.endswith("nfsp") else []) + (
        ["exact_eval_interval=3"] if game != "kemps" else [])
    config = _config(info.folder, method, [*SELFPLAY, *common, *extra, f"seed={seed}"])
    return SC.run(config, info.make_game, ALGOS[method])


@pytest.fixture(scope="module")
def final(tmp_path_factory):
    """Tiny runs of every method in every setting and their manifest."""
    root = tmp_path_factory.mktemp("final")
    entries = []
    for setting, (game, num_cards, _) in SETTINGS.items():
        for method in R.METHOD_NAMES:
            seeds = (0, 7) if (setting, method) == ("kuhn_poker", "ppo") else (0,)
            for seed in seeds:
                run_dir = tiny_run(setting, method, str(root / "runs" / setting), seed)
                entry = {"method": method, "game": game, "run_dir": run_dir}
                if num_cards is not None:
                    entry["num_cards"] = num_cards
                entries.append(entry)
    manifest = str(root / "manifest.json")
    with open(manifest, "w") as f:
        json.dump({"runs": entries}, f)
    return {"root": root, "manifest": manifest, "entries": entries,
            "out": str(root / "eval")}


def _write_manifest(path, entries) -> str:
    with open(path, "w") as f:
        json.dump({"runs": entries}, f)
    return str(path)


# =============================================================================
# End to end
# =============================================================================


@pytest.mark.slow
def test_manifest_checks(final, tmp_path):
    settings = R.load_manifest(final["manifest"])
    assert list(settings) == list(SETTINGS)
    assert len(settings["kuhn_poker"].seeds["ppo"]) == 4  # two runs of 2 seeds
    for s in settings.values():
        assert s.methods() == list(R.METHOD_NAMES)
    kuhn_ppo = next(e for e in final["entries"] if e["method"] == "ppo")
    goof = next(e for e in final["entries"]
                if (e["game"], e["method"]) == ("goofspiel", "ppo"))
    bad = [
        ({**kuhn_ppo, "method": "mmd"}, "not a mmd run"),
        ({**kuhn_ppo, "game": "leduc_poker"}, "is not leduc_poker"),
        ({**goof, "num_cards": 5}, "the manifest says 5"),
        ({k: v for k, v in goof.items() if k != "num_cards"}, "num_cards"),
        ({**kuhn_ppo, "method": "dqn"}, "unknown method"),
    ]
    for entry, message in bad:
        with pytest.raises(ValueError, match=message):
            R.load_manifest(_write_manifest(tmp_path / "m.json", [entry]))
    with pytest.raises(ValueError, match="listed twice"):
        R.load_manifest(_write_manifest(tmp_path / "m.json", [kuhn_ppo, kuhn_ppo]))
    # a run whose env differs from the setting's
    other = tiny_run("goofspiel_4", "ppo", str(tmp_path / "other"))
    config = OmegaConf.load(os.path.join(other, "config.yaml"))
    config.env_kwargs.num_agents = 3
    OmegaConf.save(config, os.path.join(other, "config.yaml"))
    with pytest.raises(ValueError, match="differ from the setting"):
        R.load_manifest(_write_manifest(
            tmp_path / "m.json", [goof, {**goof, "run_dir": other, "num_cards": 4}]))
    config.env_kwargs.num_agents = 2
    config.sweep = {"lr": [1e-3]}
    OmegaConf.save(config, os.path.join(other, "config.yaml"))
    with pytest.raises(ValueError, match="sweep"):
        R.load_manifest(_write_manifest(tmp_path / "m.json", [{**goof, "run_dir": other}]))
    config.sweep = None
    OmegaConf.save(config, os.path.join(other, "config.yaml"))
    os.remove(os.path.join(other, "half", "policy_1.msgpack"))
    with pytest.raises(ValueError, match="no checkpoint"):
        R.load_manifest(_write_manifest(tmp_path / "m.json", [{**goof, "run_dir": other}]))


def _compose(job: dict, extra: list[str]) -> dict:
    """The config the job's command runs: the script's config with the
    job's overrides (the same Hydra override parser)."""
    register_resolvers()
    folder = os.path.dirname(os.path.join(REPO, job["script"]))
    with initialize_config_dir(config_dir=folder, version_base=None):
        config = compose("config_exploiter", overrides=[*job["overrides"], *extra])
    return OmegaConf.to_container(config, resolve=True)


@pytest.mark.slow
def test_pipeline_end_to_end(final):
    manifest, out = final["manifest"], final["out"]
    settings = R.load_manifest(manifest)

    # --- plan
    J.main([manifest, out, "--exploiter-timesteps", str(EXPLOITER_STEPS),
            "--exploiter-half-seeds", "1", "--deals", "4",
            "--games", str(GAMES_PER_CHECKPOINT), "--jobs-per-task", "4"])
    plan = os.path.join(out, "plan")
    jobs = A.read_jsonl(os.path.join(plan, "exploiter.jsonl"))
    seeds = sum(len(c) for s in settings.values() for c in s.seeds.values())
    method_settings = sum(len(s.seeds) for s in settings.values())
    assert len(jobs) == seeds + method_settings  # every full, half of seed 0
    assert {(j["seed"], j["stage"]) for j in jobs if j["stage"] == "half"} == {(0, "half")}
    with open(os.path.join(plan, "exploiter.txt")) as f:
        assert f.read().splitlines() == [j["command"] for j in jobs]
    with open(os.path.join(plan, "exploiter.sbatch")) as f:
        sbatch = f.read()
    assert f"--array=0-{-(-len(jobs) // 4) - 1}" in sbatch
    for s in settings.values():
        with open(os.path.join(plan, "h2h", f"{s.name}.json")) as f:
            m = json.load(f)
        assert m["game"] == s.game and m["env_kwargs"] == s.env_kwargs
        assert list(m["runs"]) == list(R.METHOD_NAMES.values())

    # --- exploiter jobs: the overrides make the frozen checkpoint and its env
    ran = []
    for setting in SETTINGS:
        for j in jobs:
            if j["setting"] != setting or j["stage"] != "full" or j["seed"] != 0:
                continue
            config = _compose(j, EXPLOITER_TINY)
            assert config["frozen"] == {"method": j["method"], "run_dir": j["run_dir"],
                                        "stage": "full", "seed_index": j["seed_index"]}
            assert config["env_kwargs"] == settings[setting].env_kwargs
            assert config["num_timesteps"] == EXPLOITER_STEPS and config["num_seeds"] == 3
            if setting == "goofspiel_4":
                assert config["vf_clip"] == J.GOOFSPIEL_VF_CLIP[4]
            if setting == "kuhn_poker" or j["method"] in ("ppo", "rnad"):
                EC.run(config, settings[setting].info.exploiter_game)
                ran.append(j)
    # one through its shell command (the script, Hydra's command line)
    half = next(j for j in jobs if j["setting"] == "kemps" and j["stage"] == "half")
    command = shlex.split(half["command"])
    command[0] = sys.executable
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": REPO}
    subprocess.run(command + EXPLOITER_TINY, cwd=REPO, env=env, check=True,
                   capture_output=True)
    ran.append(half)

    # --- checkpoint evaluation
    for name in settings:
        C.main([manifest, out, "--settings", name, "--games", str(GAMES_PER_CHECKPOINT)])
    records = {name: A.read_jsonl(os.path.join(out, "checkpoints", f"{name}.jsonl"))
               for name in settings}
    for name, rs in records.items():
        s = settings[name]
        assert len(rs) == 2 * sum(len(c) for c in s.seeds.values())
        for r in rs:
            config = s.configs[r["run_dir"]]
            assert r["env_steps"] == R.stage_env_steps(config, r["stage"])
            if name == "kemps":
                assert "exploitability" not in r
            else:
                assert r["exploitability"] >= -1e-6
                logged = r["logged_exploitability"]
                # self-play: exact every 3 updates, the half record (update 1)
                # has none; R-NaD: every 2 learner steps, both have it
                has_exact = r["stage"] == "full" or r["method"] == "rnad"
                assert (logged is not None) == has_exact, r
                if has_exact:
                    assert r["exploitability"] == pytest.approx(logged, abs=1e-4)
            if name == "kuhn_poker":
                assert any(k.startswith("game/") for k in r)  # from the table
                assert "selfplay_games" not in r
            else:
                assert r["selfplay_games"] == GAMES_PER_CHECKPOINT
                assert r["selfplay_length"] >= 1
                assert any(k.startswith("game/") for k in r)

    # --- head-to-head from the planned manifests
    for name in settings:
        H.main([os.path.join(plan, "h2h", f"{name}.json"), os.path.join(out, "h2h", name),
                "--deals", "4", "--deals-per-unit", "2", "--units-per-chunk", "8"])

    # --- aggregate
    summary = A.aggregate(manifest, out)
    assert summary["missing"]["checkpoints"] == [] and summary["missing"]["h2h"] == []
    assert len(summary["missing"]["exploiter"]) == len(jobs) - len(ran)
    check = summary["checks"]["logged_exploitability"]
    assert check["max_abs_diff"] < 1e-4
    exact_ckpts = sum(len(c) for n, s in settings.items() if n != "kemps"
                      for c in s.seeds.values())
    assert check["checked"] + check["half_records_without_exact"] == 2 * exact_ckpts
    summary_dir = os.path.join(out, "summary")
    rows = _read_csv(os.path.join(summary_dir, "exploitability.csv"))
    for name in ("kuhn_poker", "goofspiel_4"):
        for method in R.METHOD_NAMES:
            for stage in R.STAGES:
                values = [r["exploitability"] for r in records[name]
                          if r["method"] == method and r["stage"] == stage]
                row = next(r for r in rows if (r["setting"], r["method"], r["stage"],
                                               r["metric"]) == (name, method, stage,
                                                                "exploitability"))
                ref = A.mean_ci(values)
                assert int(row["n"]) == len(values) == ref["n"]
                assert float(row["mean"]) == pytest.approx(np.mean(values))
                assert float(row["ci95"]) == pytest.approx(ref["ci95"])
    expl = _read_csv(os.path.join(summary_dir, "exploiter.csv"))
    found = {(r["setting"], r["method"], r["stage"]) for r in expl}
    assert found == {(j["setting"], j["method"], j["stage"]) for j in ran}
    assert any(r["metric"] == "exact_fraction_mean" and r["setting"] == "goofspiel_4"
               for r in expl)
    field = _read_csv(os.path.join(summary_dir, "head_to_head_field.csv"))
    assert {r["method"] for r in field} == set(R.METHOD_NAMES.values()) | {"Heuristic", "Random"}
    metrics = _read_csv(os.path.join(summary_dir, "strategy_metrics.csv"))
    assert {r["setting"] for r in metrics} == set(SETTINGS)
    with open(os.path.join(summary_dir, "tables.md")) as f:
        md = f.read()
    for title in ("Exact exploitability", "Exploiter gain (max", "against the field",
                  "Strategy metrics: kemps", "Head-to-head: goofspiel_4"):
        assert title in md

    # --- bundle
    dest = os.path.join(final["root"], "bundle")
    A.bundle(manifest, out, dest)
    first = final["entries"][0]
    assert os.path.exists(os.path.join(
        dest, "runs", "kuhn_poker", first["method"], os.path.basename(first["run_dir"]),
        "results_thinned.jsonl.gz"))
    assert os.path.exists(os.path.join(dest, "summary", "tables.md"))
    assert not any(f.endswith(".npz") for _, _, fs in os.walk(dest) for f in fs)


def _read_csv(path):
    import csv

    with open(path) as f:
        return list(csv.DictReader(f))


# =============================================================================
# Self-play strategy metrics
# =============================================================================


def test_selfplay_counts_complete_games_with_common_deals():
    """Random play in 4-card Goofspiel: exactly the requested number of
    complete games (4 rounds each), none cut off; the same key gives the
    same totals, another key other deals."""
    config = {"env_kwargs": {"num_agents": 2, "num_cards": 4}, "exact_eval_interval": 1}
    game = SC.goofspiel_game(config)
    num_games = 40
    play = C.make_selfplay(game.env, game.step_metrics, None, RANDOM, num_games)
    totals, games, length, cut = play((), jax.random.PRNGKey(3))
    assert int(games) == num_games and int(length) == 4 * num_games and int(cut) == 0
    same, other = play((), jax.random.PRNGKey(3))[0], play((), jax.random.PRNGKey(4))[0]
    assert all(np.array_equal(totals[k], same[k]) for k in totals)
    assert not all(np.array_equal(totals[k], other[k]) for k in totals)


def test_exact_metrics_of_uniform_kuhn():
    """The exact evaluation of a checkpoint's table is the training's: for
    uniform play, kuhn_exploitability's value of the uniform table."""
    setting = R.Setting("kuhn_poker", "kuhn_poker", None, {}, {}, {"run": {"env_kwargs": {}}})
    evaluator = C.SettingEvaluator(setting, 16, 0)
    metrics = evaluator.exact_metrics(RANDOM)
    uniform = np.full((len(KE.INFOSETS), 2), 0.5)
    assert metrics["exploitability"] == pytest.approx(
        KE.exploitability_from_policy_array(uniform))
    assert any(k.startswith("game/") for k in metrics)


# =============================================================================
# Statistics against hand-computed values
# =============================================================================


def test_mean_ci_hand_values():
    r = A.mean_ci([1.0, 2.0, 3.0, 4.0])
    # sd = sqrt(5 / 3); t_{0.975, 3} = 3.182446305
    assert r["n"] == 4 and r["mean"] == 2.5
    assert r["sd"] == pytest.approx(math.sqrt(5 / 3))
    assert r["ci95"] == pytest.approx(3.182446305284263 * math.sqrt(5 / 3) / 2)
    # NaN and None left out; two values: t_{0.975, 1} = 12.7062047
    r = A.mean_ci([0.0, float("nan"), None, 1.0])
    assert r["n"] == 2 and r["mean"] == 0.5
    assert r["ci95"] == pytest.approx(12.706204736174707 * math.sqrt(0.5) / math.sqrt(2))
    assert math.isnan(A.mean_ci([3.0])["ci95"]) and A.mean_ci([3.0])["mean"] == 3.0
    assert A.mean_ci([])["n"] == 0 and math.isnan(A.mean_ci([])["mean"])


def test_fmt():
    assert A.fmt(0.123456, 0.0123) == "0.123 ± 0.012"
    assert A.fmt(12.3456, 1.5) == "12.3 ± 1.5"
    assert A.fmt(1234.5, 250.0) == "1234 ± 250"
    assert A.fmt(0.5, float("nan")) == "0.500"
    assert A.fmt(float("nan"), 0.1) == "-"


def test_per_seed_rows():
    recs = [
        {"setting": "s", "stage": "full", "method": "ppo", "x": 1.0, "y": 2.0},
        {"setting": "s", "stage": "full", "method": "ppo", "x": 3.0, "y": float("nan")},
        {"setting": "s", "stage": "half", "method": "ppo", "x": 5.0},
    ]
    rows = A.per_seed_rows(recs, lambda r: [k for k in ("x", "y") if k in r])
    by = {(r["stage"], r["metric"]): r for r in rows}
    assert set(by) == {("full", "x"), ("full", "y"), ("half", "x")}
    assert by[("full", "x")]["mean"] == 2.0 and by[("full", "x")]["n"] == 2
    assert by[("full", "x")]["ci95"] == pytest.approx(12.706204736174707 * math.sqrt(2) /
                                                      math.sqrt(2))
    assert by[("full", "y")]["n"] == 1 and by[("half", "x")]["mean"] == 5.0


def test_field_rows_hand_values():
    """A (2 checkpoints), B (1), C (1): A's checkpoint a against the field is
    the mean over B and C of its mean return against their checkpoints."""
    parts = [{"name": "A", "checkpoints": [{}, {}]}, {"name": "B", "checkpoints": [{}]},
             {"name": "C", "checkpoints": [{}]}]
    ret = {(0, 1, 0, 0): 1.0, (0, 1, 1, 0): 3.0, (0, 2, 0, 0): -1.0, (0, 2, 1, 0): 5.0,
           (1, 0, 0, 0): -1.0, (1, 0, 0, 1): -3.0, (1, 2, 0, 0): 2.0,
           (2, 0, 0, 0): 1.0, (2, 0, 0, 1): -5.0, (2, 1, 0, 0): -2.0,
           (0, 0, 0, 1): 0.5, (0, 0, 1, 0): -0.5}  # the diagonal is left out
    pairs = [{"row": r, "col": c, "a": a, "b": b, "return": v, "win": float(v > 0)}
             for (r, c, a, b), v in ret.items()]
    rows = A.field_rows({"participants": parts, "pairs": pairs}, "g", "full")
    by = {(r["method"], r["metric"]): r for r in rows}
    # A: checkpoint 0 (1 + -1) / 2 = 0, checkpoint 1 (3 + 5) / 2 = 4
    assert by[("A", "field_return")]["mean"] == 2.0 and by[("A", "field_return")]["n"] == 2
    assert by[("A", "field_return")]["ci95"] == pytest.approx(
        12.706204736174707 * math.sqrt(8) / math.sqrt(2))
    assert by[("A", "field_win")]["mean"] == pytest.approx(0.75)  # (0.5 + 1) / 2
    # B: (mean(-1, -3) + 2) / 2 = 0, one checkpoint, no interval
    assert by[("B", "field_return")]["mean"] == 0.0
    assert math.isnan(by[("B", "field_return")]["ci95"])
    assert by[("C", "field_return")]["mean"] == pytest.approx((-2.0 - 2.0) / 2)


def test_thin_results(tmp_path):
    """bundle keeps the records with an exact evaluation, of every
    RESULTS_EVERY-th update, each seed's last one and those without an
    update_step, in order."""
    every = A.RESULTS_EVERY
    recs = [{"seed_index": 0, "update_step": 0}, {"seed_index": 0, "update_step": 1},
            {"seed_index": 1, "update_step": 1, "exploitability": 0.5},
            {"seed_index": 0, "update_step": every}, {"seed_index": 1, "update_step": every + 1},
            {"seed_index": 0, "update_step": every + 2}, {"seed_index": 1, "final": 1.0}]
    src = tmp_path / "results.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    dst = tmp_path / "out" / "thin.jsonl.gz"
    A.thin_results(str(src), str(dst))
    with gzip.open(dst, "rt") as f:
        kept = [json.loads(line) for line in f]
    assert kept == [recs[i] for i in (0, 2, 3, 4, 5, 6)]


def test_exploiter_records_hand_values(tmp_path):
    """The last evaluation point of each run, mean and max over its
    instances; a checkpoint's latest run when there are two; runs of
    checkpoints outside the manifest are left out."""
    run = tmp_path / "train"
    (run / "full").mkdir(parents=True)
    (run / "half").mkdir()
    OmegaConf.save(OmegaConf.create({
        "env_name": "kemps", "job_type": "kemps_ppo", "sweep": None, "num_seeds": 2,
        "env_kwargs": {}, "num_update_steps": 4, "num_envs": 2,
        "num_steps_per_env_per_update": 2,
    }), run / "config.yaml")
    for stage in R.STAGES:
        for i in range(2):
            (run / stage / f"policy_{i}.msgpack").write_bytes(b"")
    settings = R.load_manifest(_write_manifest(
        tmp_path / "m.json", [{"method": "ppo", "game": "kemps", "run_dir": str(run)}]))
    out = tmp_path / "out"

    def write(name, seed_index, stage, evals, frozen_run=str(run)):
        d = out / "exploiter" / "kemps" / name
        d.mkdir(parents=True)
        with open(d / "evaluation.json", "w") as f:
            json.dump({"frozen": {"method": "ppo", "run_dir": frozen_run, "stage": stage,
                                  "seed_index": seed_index},
                       "exact_target": None, "evals": evals}, f)

    def ev(i, steps, gain):
        return {"instance": i, "env_steps": steps, "gain": gain}

    write("a_2026-01-01_00-00-00", 1, "full",
          [ev(0, 10, 9.0), ev(1, 10, 9.0), ev(0, 20, 1.0), ev(1, 20, 2.0), ev(2, 20, 6.0)])
    write("b_2026-01-01_00-00-00", 0, "full", [ev(0, 20, 0.0)])
    write("b_2026-01-02_00-00-00", 0, "full", [ev(0, 20, 4.0)])  # the latest
    write("c_2026-01-01_00-00-00", 0, "half", [ev(0, 20, 1.0)], frozen_run="/elsewhere")
    records, info = A.exploiter_records(str(out), settings)
    by = {(r["seed"], r["stage"]): r for r in records}
    assert set(by) == {(0, "full"), (1, "full")}
    assert by[(1, "full")]["gain_mean"] == pytest.approx(3.0)
    assert by[(1, "full")]["gain_max"] == 6.0 and by[(1, "full")]["instances"] == 3
    assert by[(0, "full")]["gain_mean"] == 4.0
    assert len(info["duplicates"]) == 1
    rows = A.per_seed_rows(records, A._exploiter_keys)
    mean = next(r for r in rows if r["metric"] == "gain_mean")
    assert mean["mean"] == pytest.approx(3.5) and mean["n"] == 2
    assert mean["ci95"] == pytest.approx(12.706204736174707 * math.sqrt(0.5) / math.sqrt(2))


def test_hydra_overrides_replace_dicts():
    """replace_dict sets a config node to exactly the value (strings quoted,
    nested dicts and lists), where key={...} would merge."""
    register_resolvers()
    folder = os.path.join(EXAMPLES, "goofspiel")
    value = {"num_cards": 4, "name": "a b'c", "xs": [1, 2.5], "flag": True}
    with initialize_config_dir(config_dir=folder, version_base=None):
        config = compose("config_exploiter", overrides=J.replace_dict("env_kwargs", value))
    assert OmegaConf.to_container(config)["env_kwargs"] == value
