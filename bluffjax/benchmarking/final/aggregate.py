"""
Tables of the final evaluation, from the outputs of the checkpoint
evaluation, the head-to-head and the exploiter jobs.

    python -m bluffjax.benchmarking.final aggregate MANIFEST OUT_DIR
    python -m bluffjax.benchmarking.final bundle MANIFEST OUT_DIR DEST

aggregate reads OUT_DIR/checkpoints/{setting}.jsonl (checkpoints.py),
OUT_DIR/h2h/{setting}/{game}_{stage}.json (head_to_head/evaluate.py) and
every OUT_DIR/exploiter/{setting}/*/evaluation.json (exploiter_common.py;
matched to its checkpoint by the run's `frozen`), and writes
OUT_DIR/summary/:

    exploitability.csv      exact metrics (exploitability, value_vs_random)
    strategy_metrics.csv    game/ metrics and the self-play game length
    exploiter.csv           exploiter gain (mean and max over the exploiter
                            seeds of a checkpoint), with the exact
                            best-response gain (exact_target) and the
                            fraction of it the exploiter recovered where the
                            game has the exact reference
    head_to_head_field.csv  every participant against the field
    head_to_head.csv        every cell of the head-to-head tables
    tables.md               all of them as markdown, half and full
    summary.json            the checks and what is missing

Statistics. Unless said otherwise a value is a mean over the 10 seeds of a
method and setting (one value per checkpoint) with the 95% confidence
interval of Student's t: mean +- t_{0.975, n-1} sd / sqrt(n), sd with ddof
1, over the n seeds whose value is finite (a rate with no events is NaN; n
is in the CSVs). Per checkpoint:
    exploitability          the exact value of its policy (checkpoints.py)
    exploiter gain          the gain at the exploiter run's last evaluation
                            point, mean and max over the run's exploiter
                            seeds (instances); both then over the seeds
    strategy metric         its rate over the checkpoint's self-play games
    field return / win      head-to-head: the mean over the other
                            participants (each weighted alike, Heuristic and
                            Random included) of its mean return (win rate)
                            over their checkpoints, from the evaluator's
                            pairs (conditional on those opponents'
                            checkpoints; Heuristic and Random have one
                            checkpoint, so no interval)
The head-to-head cells are the evaluator's own (return, win and their ci95:
seed bootstrap and game noise, head_to_head/evaluate.py).

Checks (summary.json): the largest |exploitability - logged_exploitability|
over the checkpoints whose results.jsonl record has the exact evaluation;
exploiter runs not found for the planned jobs (OUT_DIR/plan/exploiter.jsonl)
and duplicates (the latest run is used); settings without checkpoint or
head-to-head outputs.

bundle copies what a runs/<date>_<name>/ directory keeps into DEST: every
final run's config.yaml and results_thinned.jsonl.gz
(runs/{setting}/{method}/{run}/; the records of results.jsonl with an exact
evaluation, of every RESULTS_EVERY-th update, the last of each seed and those
without an update_step: the full logs, up to ~100 MB gzipped per run, stay
with the runs), the checkpoint records, the head-to-head
JSON and markdown (not the per-game .npz), every exploiter run's
config.yaml and evaluation.json, the plan (manifests, job lists, SLURM
scripts), the logs and the summary.
"""

import csv
import glob
import gzip
import json
import math
import os
import shutil

import numpy as np
from scipy import stats

from bluffjax.benchmarking.final import runs as R

FIELD_METRICS = ("return", "win")


# =============================================================================
# Statistics
# =============================================================================


def mean_ci(values) -> dict:
    """{n, mean, sd, ci95} of the finite values: Student's t interval
    (ci95 the half-width; NaN for fewer than 2 values, mean NaN for none)."""
    x = np.asarray([v for v in values if v is not None], dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "ci95": math.nan}
    if n == 1:
        return {"n": 1, "mean": float(x[0]), "sd": math.nan, "ci95": math.nan}
    sd = float(np.std(x, ddof=1))
    return {"n": n, "mean": float(x.mean()), "sd": sd,
            "ci95": float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))}


def fmt(mean: float, ci: float) -> str:
    """mean +- ci with two significant digits of the interval ("-" for no
    value; the mean alone, to 3 decimals or 3 significant digits, without
    an interval)."""
    if mean is None or not math.isfinite(mean):
        return "-"
    if ci is None or not math.isfinite(ci):
        return f"{mean:.3f}" if abs(mean) >= 0.01 else f"{mean:.3g}"
    if ci == 0:
        return f"{mean:.3f} ± 0"
    d = int(min(max(1 - math.floor(math.log10(ci)), 0), 6))
    return f"{mean:.{d}f} ± {ci:.{d}f}"


# =============================================================================
# Reading the outputs
# =============================================================================


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def checkpoint_records(out_dir: str, settings: dict[str, R.Setting]) -> dict[str, list[dict]]:
    out = {}
    for name in settings:
        path = os.path.join(out_dir, "checkpoints", f"{name}.jsonl")
        if os.path.exists(path):
            out[name] = read_jsonl(path)
    return out


def seed_lookup(settings: dict[str, R.Setting]) -> dict:
    """(run_dir, seed_index) -> (setting, method, seed)."""
    out = {}
    for s in settings.values():
        for method, ckpts in s.seeds.items():
            for seed, c in enumerate(ckpts):
                out[(c.run_dir, c.seed_index)] = (s.name, method, seed)
    return out


def exploiter_records(out_dir: str, settings: dict[str, R.Setting]) -> tuple[list[dict], dict]:
    """One record per frozen checkpoint and stage with an exploiter run:
    setting, method, seed, stage, env_steps, instances, gain_mean, gain_max
    (over the instances at the last evaluation point), exact_target,
    exact_gain_mean, exact_fraction_mean (null without the exact reference),
    run; and {duplicates: [...]}."""
    lookup = seed_lookup(settings)
    found: dict = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "exploiter", "*", "*", "evaluation.json"))):
        with open(path) as f:
            ev = json.load(f)
        frozen = ev["frozen"]
        key = (os.path.abspath(frozen["run_dir"]), int(frozen["seed_index"]))
        if key not in lookup:
            continue
        setting, method, seed = lookup[key]
        if frozen["method"] != method:
            raise ValueError(f"{path}: frozen method {frozen['method']}, manifest {method}")
        found.setdefault((setting, method, seed, frozen["stage"]), []).append((path, ev))
    records, duplicates = [], []
    for (setting, method, seed, stage), runs in sorted(found.items()):
        if len(runs) > 1:
            duplicates.append([os.path.dirname(p) for p, _ in runs])
        path, ev = max(runs, key=lambda r: os.path.basename(os.path.dirname(r[0])))
        last = max(e["env_steps"] for e in ev["evals"])
        final = [e for e in ev["evals"] if e["env_steps"] == last]
        gains = [e["gain"] for e in final]
        exact = ev["exact_target"] is not None
        records.append({
            "setting": setting, "method": method, "seed": seed, "stage": stage,
            "env_steps": last, "instances": len(final),
            "gain_mean": float(np.mean(gains)), "gain_max": float(np.max(gains)),
            "exact_target": ev["exact_target"],
            "exact_gain_mean": float(np.mean([e["exact_gain"] for e in final])) if exact else None,
            "exact_fraction_mean": float(np.mean([e["exact_fraction"] for e in final]))
            if exact else None,
            "run": os.path.dirname(path),
        })
    return records, {"duplicates": duplicates}


def h2h_results(out_dir: str, settings: dict[str, R.Setting]) -> dict:
    """(setting, stage) -> the evaluator's result JSON."""
    out = {}
    for s in settings.values():
        for stage in R.STAGES:
            path = os.path.join(out_dir, "h2h", s.name, f"{s.game}_{stage}.json")
            if os.path.exists(path):
                with open(path) as f:
                    out[(s.name, stage)] = json.load(f)
    return out


# =============================================================================
# Tables
# =============================================================================


def per_seed_rows(records: list[dict], keys, group=("setting", "stage", "method")) -> list[dict]:
    """Rows {group..., metric, n, mean, sd, ci95}: mean_ci over the records
    of each group, for every key in keys(record)."""
    groups: dict = {}
    for r in records:
        groups.setdefault(tuple(r[g] for g in group), []).append(r)
    rows = []
    for gkey, rs in groups.items():
        names = []
        for r in rs:
            names += [k for k in keys(r) if k not in names]
        for name in names:
            rows.append({**dict(zip(group, gkey)), "metric": name,
                         **mean_ci([r.get(name) for r in rs])})
    return rows


def field_rows(result: dict, setting: str, stage: str) -> list[dict]:
    """Every participant against the field (module docstring)."""
    parts = [p["name"] for p in result["participants"]]
    sizes = [len(p["checkpoints"]) for p in result["participants"]]
    values = {m: [np.zeros((n, len(parts))) for n in sizes] for m in FIELD_METRICS}
    counts = [np.zeros((n, len(parts))) for n in sizes]
    for pair in result["pairs"]:
        r, c, a = pair["row"], pair["col"], pair["a"]
        if r == c:
            continue
        counts[r][a, c] += 1
        for m in FIELD_METRICS:
            values[m][r][a, c] += pair[m]
    rows = []
    for r, name in enumerate(parts):
        others = [c for c in range(len(parts)) if c != r]
        for m in FIELD_METRICS:
            per_ckpt = (values[m][r][:, others] / counts[r][:, others]).mean(1)
            rows.append({"setting": setting, "stage": stage, "method": name,
                         "metric": f"field_{m}", **mean_ci(per_ckpt)})
    return rows


def cell_rows(result: dict, setting: str, stage: str) -> list[dict]:
    parts = [p["name"] for p in result["participants"]]
    rows = []
    for r, row in enumerate(result["cells"]):
        for c, cell in enumerate(row):
            rows.append({"setting": setting, "stage": stage, "row": parts[r], "col": parts[c],
                         "pairs": cell["pairs"], "return": cell["return"],
                         "return_ci95": cell["return_ci95"], "win": cell["win"],
                         "win_ci95": cell["win_ci95"], "draw": cell["draw"],
                         "loss": cell["loss"]})
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v)
                        for k, v in r.items()})


def pivot(rows: list[dict], metric: str, stage: str, settings: list[str],
          columns: list[str], label: dict) -> str:
    """Markdown table of one metric and stage: a row per setting, a column
    per method, mean +- ci95 (n when fewer than the most seeds)."""
    cells = {(r["setting"], r["method"]): r for r in rows
             if r["metric"] == metric and r["stage"] == stage}
    if not any(s == k[0] for s in settings for k in cells):
        return ""
    n_max = max((r["n"] for r in cells.values()), default=0)
    lines = ["| setting | " + " | ".join(label.get(c, c) for c in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for s in settings:
        if not any(k[0] == s for k in cells):
            continue
        out = []
        for c in columns:
            r = cells.get((s, c))
            if r is None:
                out.append("")
                continue
            text = fmt(r["mean"], r["ci95"])
            if r["n"] < n_max:
                text += f" (n={r['n']})"
            out.append(text)
        lines.append(f"| {s} | " + " | ".join(out) + " |")
    return "\n".join(lines) + "\n"


def metrics_table(rows: list[dict], setting: str, stage: str, methods: list[str]) -> str:
    """Markdown table of one setting's strategy metrics: a row per metric,
    a column per method (rates; the event counts game/n_* only in the CSV)."""
    sel = [r for r in rows if r["setting"] == setting and r["stage"] == stage
           and not r["metric"].startswith("game/n_")]
    names = []
    for r in sel:
        if r["metric"] not in names:
            names.append(r["metric"])
    cells = {(r["metric"], r["method"]): r for r in sel}
    lines = ["| metric | " + " | ".join(R.METHOD_NAMES[m] for m in methods) + " |",
             "|---|" + "---:|" * len(methods)]
    for name in names:
        out = [fmt(cells[(name, m)]["mean"], cells[(name, m)]["ci95"])
               if (name, m) in cells else "" for m in methods]
        lines.append(f"| {name} | " + " | ".join(out) + " |")
    return "\n".join(lines) + "\n"


def h2h_table(result: dict) -> str:
    """The evaluator's cells: return +- ci95 and A's win rate."""
    parts = [p["name"] for p in result["participants"]]
    lines = ["| A \\ B | " + " | ".join(parts) + " |", "|---|" + "---:|" * len(parts)]
    for r, row in enumerate(result["cells"]):
        out = []
        for cell in row:
            text = fmt(cell["return"], cell["return_ci95"])
            if cell["win"] is not None:
                text += f" ({100 * cell['win']:.0f}%)"
            out.append(text)
        lines.append(f"| {parts[r]} | " + " | ".join(out) + " |")
    return "\n".join(lines) + "\n"


def _exact_keys(r):
    return [k for k in ("exploitability", "value_vs_random") if k in r]


def _metric_keys(r):
    return [k for k in r if k.startswith("game/")] + (
        ["selfplay_length", "selfplay_truncated"] if "selfplay_length" in r else [])


def _exploiter_keys(r):
    return ["gain_mean", "gain_max"] + (
        ["exact_target", "exact_gain_mean", "exact_fraction_mean"]
        if r["exact_target"] is not None else [])


def aggregate(manifest: str, out_dir: str) -> dict:
    """Writes OUT_DIR/summary/ (module docstring); returns summary.json."""
    settings = R.load_manifest(manifest)
    names = list(settings)
    methods = [m for m in R.METHOD_NAMES if any(m in s.seeds for s in settings.values())]
    label = R.METHOD_NAMES
    summary_dir = os.path.join(out_dir, "summary")
    os.makedirs(summary_dir, exist_ok=True)
    summary: dict = {"settings": names, "missing": {}, "checks": {}}

    ckpt = checkpoint_records(out_dir, settings)
    summary["missing"]["checkpoints"] = [s for s in names if s not in ckpt]
    records = [r for rs in ckpt.values() for r in rs]
    exact_rows = per_seed_rows([r for r in records if "exploitability" in r], _exact_keys)
    metric_rows = per_seed_rows(records, _metric_keys)
    logged = [abs(r["exploitability"] - r["logged_exploitability"]) for r in records
              if r.get("logged_exploitability") is not None]
    summary["checks"]["logged_exploitability"] = {
        "checked": len(logged), "max_abs_diff": max(logged) if logged else None,
        "half_records_without_exact": sum(
            1 for r in records if "exploitability" in r and r["stage"] == "half"
            and r["logged_exploitability"] is None),
    }

    expl, expl_info = exploiter_records(out_dir, settings)
    expl_rows = per_seed_rows(expl, _exploiter_keys)
    summary["checks"]["exploiter_duplicates"] = expl_info["duplicates"]
    plan_path = os.path.join(out_dir, "plan", "exploiter.jsonl")
    if os.path.exists(plan_path):
        have = {(r["setting"], r["method"], r["seed"], r["stage"]) for r in expl}
        summary["missing"]["exploiter"] = [
            " ".join(str(j[k]) for k in ("setting", "method", "seed", "stage"))
            for j in read_jsonl(plan_path)
            if (j["setting"], j["method"], j["seed"], j["stage"]) not in have]

    h2h = h2h_results(out_dir, settings)
    summary["missing"]["h2h"] = [f"{s}_{st}" for s in names for st in R.STAGES
                                 if (s, st) not in h2h]
    field = [row for (s, st), res in h2h.items() for row in field_rows(res, s, st)]
    cells = [row for (s, st), res in h2h.items() for row in cell_rows(res, s, st)]
    participants = [label[m] for m in methods] + ["Heuristic", "Random"]

    write_csv(os.path.join(summary_dir, "exploitability.csv"), exact_rows)
    write_csv(os.path.join(summary_dir, "strategy_metrics.csv"), metric_rows)
    write_csv(os.path.join(summary_dir, "exploiter.csv"), expl_rows)
    write_csv(os.path.join(summary_dir, "head_to_head_field.csv"), field)
    write_csv(os.path.join(summary_dir, "head_to_head.csv"), cells)

    md = ["# Final evaluation\n",
          "Mean ± 95% CI (Student's t) over the seeds of each method; "
          "bluffjax/benchmarking/final/aggregate.py describes every table.\n"]
    for stage in R.STAGES:
        md.append(f"\n## {stage.capitalize()} checkpoints\n")
        for title, rows, metric, cols, lab in (
            ("Exact exploitability", exact_rows, "exploitability", methods, label),
            ("Exploiter gain (mean over exploiter seeds)", expl_rows, "gain_mean", methods, label),
            ("Exploiter gain (max over exploiter seeds)", expl_rows, "gain_max", methods, label),
            ("Exploiter: fraction of the exact best-response gain", expl_rows,
             "exact_fraction_mean", methods, label),
            ("Head-to-head: mean return against the field", field, "field_return",
             participants, {}),
            ("Head-to-head: win rate against the field", field, "field_win", participants, {}),
        ):
            table = pivot(rows, metric, stage, names, cols, lab)
            if table:
                md.append(f"\n### {title}\n\n{table}")
        for s in names:
            table = metrics_table(metric_rows, s, stage, settings[s].methods())
            if table.count("\n") > 2:
                md.append(f"\n### Strategy metrics: {s}\n\n{table}")
        for s in names:
            if (s, stage) in h2h:
                md.append(f"\n### Head-to-head: {s} (A's return ± ci95 against B, "
                          f"A's win rate)\n\n{h2h_table(h2h[(s, stage)])}")
    with open(os.path.join(summary_dir, "tables.md"), "w") as f:
        f.write("".join(md))
    with open(os.path.join(summary_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


# =============================================================================
# Bundle
# =============================================================================


def _copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: str, dst: str, skip_ext: tuple[str, ...] = ()) -> None:
    for root, _, files in os.walk(src):
        for f in files:
            if not f.endswith(skip_ext):
                path = os.path.join(root, f)
                _copy(path, os.path.join(dst, os.path.relpath(path, src)))


# bundle keeps the training records of every RESULTS_EVERY-th update (and see
# thin_results): the exact evaluations run every 100 updates
RESULTS_EVERY = 100


def thin_results(src: str, dst: str) -> None:
    """Writes to dst (gzipped) the lines of the results.jsonl src that carry an
    exact evaluation, are of an update_step that is a multiple of
    RESULTS_EVERY or the last one of their seed, or have no update_step."""
    last = {}
    with open(src) as f:
        for line in f:
            rec = json.loads(line)
            if "update_step" in rec:
                i = rec["seed_index"]
                last[i] = max(last.get(i, rec["update_step"]), rec["update_step"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src) as f, gzip.open(dst, "wt") as g:
        for line in f:
            rec = json.loads(line)
            step = rec.get("update_step")
            if ("exploitability" in rec or step is None or step % RESULTS_EVERY == 0
                    or step == last[rec["seed_index"]]):
                g.write(line)


def bundle(manifest: str, out_dir: str, dest: str) -> None:
    """Copies the results into DEST (module docstring)."""
    settings = R.load_manifest(manifest)
    for s in settings.values():
        method_of = {c.run_dir: m for m, ckpts in s.seeds.items() for c in ckpts}
        for run_dir in s.configs:
            method = method_of[run_dir]
            target = os.path.join(dest, "runs", s.name, method, os.path.basename(run_dir))
            _copy(os.path.join(run_dir, "config.yaml"), os.path.join(target, "config.yaml"))
            thin_results(os.path.join(run_dir, "results.jsonl"),
                         os.path.join(target, "results_thinned.jsonl.gz"))
    _copy(manifest, os.path.join(dest, "manifest.json"))
    for sub, skip in (("checkpoints", ()), ("h2h", (".npz",)), ("plan", ()),
                      ("logs", ()), ("summary", ())):
        if os.path.isdir(os.path.join(out_dir, sub)):
            _copy_tree(os.path.join(out_dir, sub), os.path.join(dest, sub), skip)
    for path in glob.glob(os.path.join(out_dir, "exploiter", "*", "*", "evaluation.json")):
        run = os.path.dirname(path)
        target = os.path.join(dest, os.path.relpath(run, out_dir))
        _copy(path, os.path.join(target, "evaluation.json"))
        _copy(os.path.join(run, "config.yaml"), os.path.join(target, "config.yaml"))
