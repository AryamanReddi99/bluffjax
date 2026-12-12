"""
The jobs of the evaluation: head-to-head manifests and the commands of the
checkpoint evaluation, the head-to-head and the exploiter, as job lists for
SLURM arrays.

    python -m bluffjax.benchmarking.final plan MANIFEST OUT_DIR \
        [--exploiter-timesteps 1e8] [--exploiter-seeds 3] \
        [--exploiter-half-seeds K] [--deals 1000] [--games 16384] \
        [--jobs-per-task 8]

writes, under OUT_DIR/plan/:
    h2h/{setting}.json      the head-to-head manifest of a setting
                            (head_to_head/evaluate.py: game, env_kwargs and
                            the run directories of every method)
    evaluate.txt            one command per setting: checkpoints.py
    h2h.txt                 one command per setting: head_to_head.evaluate
                            with --deals deals per seed pair, both stages,
                            into OUT_DIR/h2h/{setting}/
    exploiter.txt           one command per frozen checkpoint and stage:
                            {prefix}_exploiter.py (exploiter_common) against
                            it, exploiter seeds 0..exploiter_seeds-1 vmapped,
                            num_timesteps exploiter-timesteps, the frozen
                            run's env_kwargs (Goofspiel: and vf_clip of its
                            card count, GOOFSPIEL_VF_CLIP), into
                            OUT_DIR/exploiter/{setting}/
    exploiter.jsonl         the same jobs as records: setting, method, seed,
                            run_dir, seed_index, stage, command
    {name}.sbatch           a SLURM array script per list: array task t runs
                            lines t x jobs_per_task .. (t + 1) x jobs_per_task
                            - 1 of {name}.txt one after the other
                            (evaluate and h2h: one line per task), from the
                            repository root with `uv run --no-sync`; submit
                            with sbatch --array=0-{tasks - 1} (printed, and in
                            the script's header) and -t for the task's time.

Exploiter subset: the full checkpoints of every seed, and the half
checkpoints of seeds 0..K-1 of every method and setting
(--exploiter-half-seeds K; default every seed). Commands run from the
repository root; hydra's own output goes to OUT_DIR/exploiter/hydra/.
"""

import argparse
import json
import os
import shlex

from bluffjax.benchmarking.final import runs as R
from bluffjax.utils.paths import REPO_ROOT


def h2h_manifest(setting: R.Setting) -> dict:
    """The head-to-head manifest of a setting."""
    runs: dict[str, list[str]] = {}
    for method in setting.methods():
        dirs = []
        for ckpt in setting.seeds[method]:
            if ckpt.run_dir not in dirs:
                dirs.append(ckpt.run_dir)
        runs[R.METHOD_NAMES[method]] = dirs
    return {"game": setting.game, "env_kwargs": setting.env_kwargs, "runs": runs}


def _hydra_value(x) -> str:
    """A value in Hydra's override grammar (strings quoted)."""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (int, float)):
        return repr(x)
    if isinstance(x, str):
        return '"' + x.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(x, dict):
        return "{" + ",".join(f"{k}:{_hydra_value(v)}" for k, v in x.items()) + "}"
    if isinstance(x, list):
        return "[" + ",".join(_hydra_value(v) for v in x) + "]"
    raise TypeError(f"no Hydra literal for {x!r}")


def replace_dict(key: str, value: dict) -> list[str]:
    """Overrides that set config node `key` to exactly `value` (a plain
    key={...} override would merge into the node)."""
    return [f"~{key}", f"+{key}={_hydra_value(value)}"]


# Goofspiel's exploiter vf_clip per card count: 0.2 x the std of a game's
# return under random play (4-6: the exploiter validation's; 13: the
# self-play configs'; config_exploiter.yaml is set for 5 cards).
GOOFSPIEL_VF_CLIP = {4: 0.60, 5: 0.86, 6: 1.15, 13: 4.0}


def exploiter_job_type(setting: str, method: str, seed: int, stage: str) -> str:
    return f"{setting}_{method}_s{seed}_{stage}"


def exploiter_overrides(setting: R.Setting, method: str, seed: int, ckpt: R.Checkpoint,
                        stage: str, out_dir: str, timesteps: float, seeds: int) -> list[str]:
    """The Hydra overrides of one exploiter job (without hydra.run.dir)."""
    frozen = {"method": method, "run_dir": ckpt.run_dir, "stage": stage,
              "seed_index": ckpt.seed_index}
    vf_clip = []
    if setting.game == "goofspiel":
        if setting.num_cards not in GOOFSPIEL_VF_CLIP:
            raise ValueError(f"no exploiter vf_clip for Goofspiel with {setting.num_cards} cards")
        vf_clip = [f"vf_clip={GOOFSPIEL_VF_CLIP[setting.num_cards]}"]
    return [
        *replace_dict("frozen", frozen),
        *replace_dict("env_kwargs", setting.env_kwargs),
        *vf_clip,
        f"num_timesteps={timesteps:g}",
        f"num_seeds={seeds}",
        "seed=0",
        f"job_type={exploiter_job_type(setting.name, method, seed, stage)}",
        f"save_dir={_hydra_value(os.path.join(out_dir, 'exploiter', setting.name))}",
    ]


def exploiter_script(setting: R.Setting) -> str:
    info = setting.info
    return os.path.join("bluffjax", "examples", info.folder, f"{info.prefix}_exploiter.py")


def exploiter_jobs(settings: dict[str, R.Setting], out_dir: str, timesteps: float, seeds: int,
                   half_seeds: int | None) -> list[dict]:
    jobs = []
    for s in settings.values():
        for method in s.methods():
            for seed, ckpt in enumerate(s.seeds[method]):
                for stage in R.STAGES:
                    if stage == "half" and half_seeds is not None and seed >= half_seeds:
                        continue
                    overrides = exploiter_overrides(s, method, seed, ckpt, stage, out_dir,
                                                    timesteps, seeds)
                    hydra_dir = os.path.join(out_dir, "exploiter", "hydra", s.name,
                                             exploiter_job_type(s.name, method, seed, stage))
                    command = ["python", exploiter_script(s), *overrides,
                               f"hydra.run.dir={_hydra_value(hydra_dir)}"]
                    jobs.append({
                        "setting": s.name, "method": method, "seed": seed,
                        "run_dir": ckpt.run_dir, "seed_index": ckpt.seed_index,
                        "stage": stage, "script": exploiter_script(s),
                        "overrides": overrides, "command": shlex.join(command),
                    })
    return jobs


SBATCH = """#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o {logs}/%A_%a.out
# {what}: {lines} jobs, {per_task} per array task.
# Submit: sbatch -J {name} -t <time per task> --array=0-{last} {script}
cd {repo} || exit 1
export PATH=$HOME/.local/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
first=$((SLURM_ARRAY_TASK_ID * {per_task} + 1))
last=$((first + {per_task} - 1))
sed -n "${{first}},${{last}}p" {jobs} | while IFS= read -r line; do
  echo "$(date +%F_%T) start: $line"
  eval "uv run --no-sync $line" < /dev/null
  echo "$(date +%F_%T) exit $?"
done
"""


def write_list(plan_dir: str, out_dir: str, name: str, what: str, lines: list[str],
               per_task: int) -> str:
    """Writes {name}.txt and {name}.sbatch; returns the submit command."""
    jobs = os.path.join(plan_dir, f"{name}.txt")
    with open(jobs, "w") as f:
        f.write("".join(line + "\n" for line in lines))
    logs = os.path.join(out_dir, "logs", name)
    os.makedirs(logs, exist_ok=True)
    script = os.path.join(plan_dir, f"{name}.sbatch")
    last = -(-len(lines) // per_task) - 1
    with open(script, "w") as f:
        f.write(SBATCH.format(logs=logs, what=what, lines=len(lines), per_task=per_task,
                              name=name, last=last, script=script, repo=REPO_ROOT, jobs=jobs))
    return f"sbatch -J {name} -t <time> --array=0-{last} {script}"


def plan(settings: dict[str, R.Setting], manifest: str, out_dir: str, timesteps: float,
         seeds: int, half_seeds: int | None, deals: int, games: int,
         per_task: int) -> list[str]:
    """Writes OUT_DIR/plan/ (module docstring); returns the submit commands."""
    out_dir = os.path.abspath(out_dir)
    plan_dir = os.path.join(out_dir, "plan")
    os.makedirs(os.path.join(plan_dir, "h2h"), exist_ok=True)
    manifest = os.path.abspath(manifest)
    evaluate, h2h = [], []
    for s in settings.values():
        path = os.path.join(plan_dir, "h2h", f"{s.name}.json")
        with open(path, "w") as f:
            json.dump(h2h_manifest(s), f, indent=1)
        evaluate.append(shlex.join([
            "python", "-m", "bluffjax.benchmarking.final", "evaluate", manifest, out_dir,
            "--settings", s.name, "--games", str(games)]))
        h2h.append(shlex.join([
            "python", "-m", "bluffjax.examples.head_to_head.evaluate", path,
            os.path.join(out_dir, "h2h", s.name), "--deals", str(deals)]))
    jobs = exploiter_jobs(settings, out_dir, timesteps, seeds, half_seeds)
    with open(os.path.join(plan_dir, "exploiter.jsonl"), "w") as f:
        f.write("".join(json.dumps(j) + "\n" for j in jobs))
    return [
        write_list(plan_dir, out_dir, "evaluate", "checkpoint evaluation per setting",
                   evaluate, 1),
        write_list(plan_dir, out_dir, "h2h", "head-to-head per setting", h2h, 1),
        write_list(plan_dir, out_dir, "exploiter", "exploiter per frozen checkpoint",
                   [j["command"] for j in jobs], per_task),
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifest")
    parser.add_argument("out_dir")
    parser.add_argument("--exploiter-timesteps", type=float, default=1e8)
    parser.add_argument("--exploiter-seeds", type=int, default=3)
    parser.add_argument("--exploiter-half-seeds", type=int,
                        help="half checkpoints of seeds 0..K-1 only (default: every seed)")
    parser.add_argument("--deals", type=int, default=1000, help="head-to-head deals per pair")
    parser.add_argument("--games", type=int, default=16384, help="self-play games per checkpoint")
    parser.add_argument("--jobs-per-task", type=int, default=8,
                        help="exploiter jobs per array task")
    args = parser.parse_args(argv)
    settings = R.load_manifest(args.manifest)
    for command in plan(settings, args.manifest, args.out_dir, args.exploiter_timesteps,
                        args.exploiter_seeds, args.exploiter_half_seeds, args.deals,
                        args.games, args.jobs_per_task):
        print(command)
