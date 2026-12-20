"""Writes the suite's result tables to OUT_MD from the head-to-head output, the
exploiter evaluations and the training logs. A piece that does not exist yet
shows as "..".

    python report.py H2H_DIR RUNS_DIR OUT_MD EXPLOITER_DIR [EXPLOITER_DIR ...]

H2H_DIR holds bluff_full.json and bluff_full.npz, RUNS_DIR one folder per
method with its run directories, each EXPLOITER_DIR the exploiter run
directories (bluff_{method}_s{i}_full_*, bluff_random_*, bluff_heuristic_*).
"""

import glob
import json
import os
import sys

import numpy as np

METHODS = [
    ("ppo", "PPO"),
    ("pqn", "PQN"),
    ("mmd", "MMD"),
    ("ppo_nfsp", "PPO-NFSP"),
    ("pqn_nfsp", "PQN-NFSP"),
    ("rnad", "R-NaD"),
]
BOTS = [("heuristic", "Heuristic"), ("random", "Random")]
ORDER = [label for _, label in METHODS + BOTS]
BEHAVIOUR = [
    ("ep_length_avg", "game length"),
    ("game/step_limit_rate", "cut off"),
    ("game/lie_rate", "lie rate"),
    ("game/voluntary_lie_rate", "lies when a true claim was possible"),
    ("game/free_lead_lie_rate", "free-lead lie rate"),
    ("game/claim_size", "cards per claim"),
    ("game/claim_challenged_rate", "claims challenged"),
    ("game/challenge_precision", "challenge precision"),
    ("game/provable_lie_challenge_rate", "provable lies challenged"),
    ("game/lie_success", "lies unchallenged"),
    ("game/out_on_lie_rate", "went out on a lie"),
]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def gains(dirs: list[str], name: str) -> list[float]:
    """The exploiter gains of every evaluation whose run directory is NAME
    followed by a timestamp."""
    out = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, f"{name}_2*", "evaluation.json"))):
            out += [e["gain"] for e in json.load(open(path))["evals"]]
    return out


def method_gains(dirs: list[str], key: str) -> list[float]:
    return [g for i in range(10) for g in gains(dirs, f"bluff_{key}_s{i}_full")]


def gain_cell(values: list[float], expected: int) -> str:
    if not values:
        return ".."
    note = "" if len(values) == expected else f" [{len(values)}/{expected}]"
    return f"{np.mean(values):.2f} ({min(values):.2f}-{max(values):.2f}){note}"


def went_out(h2h: dict, npz: dict[str, np.ndarray]) -> np.ndarray:
    """went_out[row, col]: how often the single seat of the row's method went
    out (return exactly 1) among copies of the column's method; the mean over
    checkpoint pairs of each pair's rate."""
    n = len(h2h["participants"])
    out = np.full((n, n), np.nan)
    rate = (npz["ret"] == 1.0).mean(axis=(1, 2))
    for r in range(n):
        for c in range(n):
            mask = (npz["pairs"][:, 0] == r) & (npz["pairs"][:, 1] == c)
            out[r, c] = rate[mask].mean()
    return out


def behaviour(runs_dir: str, key: str) -> tuple[dict[str, float], int] | None:
    """Self-play metrics over the last 2% of training, mean of the seeds, and
    the number of seeds; None until every run of the method has finished."""
    by_seed: dict[tuple[str, int], dict[str, list[float]]] = {}
    run_dirs = sorted(glob.glob(os.path.join(runs_dir, key, "final_*")))
    if not run_dirs or not all(os.path.isdir(os.path.join(d, "full")) for d in run_dirs):
        return None
    for d in run_dirs:
        rows = [json.loads(line) for line in open(os.path.join(d, "results.jsonl"))]
        total = max(r["env_steps"] for r in rows)
        for r in rows:
            if r["env_steps"] > 0.98 * total:
                seed = by_seed.setdefault((d, r["seed_index"]), {})
                for name, _ in BEHAVIOUR:
                    if r[name] is not None and r[name] == r[name]:
                        seed.setdefault(name, []).append(r[name])
    out = {
        name: float(np.mean([np.mean(s[name]) for s in by_seed.values() if name in s]))
        for name, _ in BEHAVIOUR
    }
    return out, len(by_seed)


def main(h2h_dir: str, runs_dir: str, out_md: str, exploiter_dirs: list[str]) -> None:
    gain = {label: method_gains(exploiter_dirs, key) for key, label in METHODS}
    gain.update({label: gains(exploiter_dirs, f"bluff_{key}") for key, label in BOTS})
    parts = ["# Bluff baseline suite: 4 players, 7 ranks, step limit 5000\n"]

    json_path = os.path.join(h2h_dir, "bluff_full.json")
    if os.path.exists(json_path):
        h2h = json.load(open(json_path))
        npz = dict(np.load(os.path.join(h2h_dir, "bluff_full.npz")))
        names = [p["name"] for p in h2h["participants"]]
        index = [names.index(label) for label in ORDER]
        out = went_out(h2h, npz)
        seeds = ", ".join(f"{p['name']} {len(p['checkpoints'])}" for p in h2h["participants"])
        parts.append(
            f"Head-to-head: {h2h['deals_per_pair']} deals per checkpoint pair, each deal played "
            f"4 times with the row's seat rotated; checkpoints per participant: {seeds}. "
            "The row's method sits in one seat and three copies of the column's method in the "
            "others. The last column is the exploiter's gain per game against three copies of "
            "the row (mean and range over the row's exploiters, one per trained seed, "
            "1e9 steps each; higher is more exploitable).\n"
        )
        header = ["one seat \\ three seats"] + ORDER + ["exploiter gain"]
        rows_return, rows_out = [], []
        for label, r in zip(ORDER, index):
            cells = [h2h["cells"][r][c] for c in index]
            rows_return.append(
                [label]
                + [f"{c['return']:+.2f} ± {c['return_ci95']:.2f}" for c in cells]
                + [gain_cell(gain[label], 10)]
            )
            rows_out.append(
                [label] + [f"{out[r, c]:.2f}" for c in index] + [gain_cell(gain[label], 10)]
            )
        parts.append("## Return of the row's seat (± 95% CI over checkpoint pairs)\n")
        parts.append(table(header, rows_return) + "\n")
        parts.append("## How often the row's seat goes out first (an equal share is 0.25)\n")
        parts.append(table(header, rows_out) + "\n")
        check = h2h["checks"]["random_vs_random"]
        parts.append(
            f"Check: Random against Random returns {check['return']:+.3f} ± "
            f"{check['return_ci95']:.3f}.\n"
        )
    else:
        parts.append("Head-to-head: not there yet.\n")
        parts.append("## Exploiter gain\n")
        parts.append(
            table(["", "exploiter gain"], [[label, gain_cell(gain[label], 10)] for label in ORDER])
            + "\n"
        )

    parts.append("## Exploiter gain per trained seed\n")
    parts.append(
        table(
            ["", "seeds"] + [f"s{i}" for i in range(10)],
            [
                [label, str(len(gain[label]))]
                + [f"{g:.2f}" for g in gain[label]]
                + [".."] * (10 - len(gain[label]))
                for label in ORDER
            ],
        )
        + "\n"
    )

    parts.append("## Self-play behaviour over the last 2% of training (mean of the seeds)\n")
    parts.append(
        "For the two NFSP methods these are the plays of the average policy; for PQN the "
        "plays under its exploration rate at the end of training.\n"
    )
    rows = []
    for key, label in METHODS:
        b = behaviour(runs_dir, key)
        if b is None:
            rows.append([label, ".."] + [".."] * len(BEHAVIOUR))
        else:
            rows.append(
                [label, str(b[1])]
                + [f"{b[0][name]:.1f}" if name == "ep_length_avg" else f"{b[0][name]:.2f}" for name, _ in BEHAVIOUR]
            )
    parts.append(table(["", "seeds"] + [label for _, label in BEHAVIOUR], rows) + "\n")
    open(out_md, "w").write("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
