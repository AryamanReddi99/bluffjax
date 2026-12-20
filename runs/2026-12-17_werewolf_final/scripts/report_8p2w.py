"""Short tables of a final evaluation of Werewolf (benchmarking.final OUT_DIR
plus the by-side log of exploiter_sides_all.py), as markdown.

    python report_8p2w.py <final OUT_DIR> <sides.log> [stage]

1. Every method against the scripted bots and against random play, by side
   (head-to-head cells; win rate of the row's team, 95% CI over seeds).
2. Exploiter: gain (mean over the exploiter seeds of a checkpoint, then mean
   and 95% CI over the checkpoints), the checkpoint's own werewolf win rate in
   self-play, and the exploiter's win rate on each side against it.
3. Head-to-head win rate of every pair (row's team, both sides).
4. Strategy metrics of the checkpoints' self-play.
"""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict

ORDER = ["PPO", "PQN", "MMD", "PPO-NFSP", "PQN-NFSP", "R-NaD"]
KEYS = {"PPO": "ppo", "PQN": "pqn", "MMD": "mmd", "PPO-NFSP": "ppo_nfsp", "PQN-NFSP": "pqn_nfsp", "R-NaD": "rnad"}
METRICS = [
    "werewolf_win_rate", "villager_vote_accuracy", "elimination_accuracy", "seer_report_rate",
    "seer_werewolf_report_rate", "werewolf_report_rate", "vote_follows_seer", "vote_follows_werewolf",
    "claimed_seer_kill_rate", "villager_vote_joins_leader", "werewolf_vote_joins_leader",
    "werewolf_vote_agreement", "werewolf_partner_vote_rate", "werewolf_partner_accusation_rate",
    "werewolf_partner_clearing_rate", "werewolf_kill_agreement",
    "vote_follows_confirmed_reporter", "refuted_reporter_vote_rate",
    "refuted_reporter_elimination_rate",
]


def pct(cell: dict) -> str:
    return f"{100 * cell['mean']:.1f} ± {100 * cell['ci95']:.1f}"


def head_to_head(out_dir: str, stage: str) -> None:
    d = json.load(open(f"{out_dir}/h2h/werewolf/werewolf_{stage}.json"))
    names = [p["name"] for p in d["participants"]]
    cell = lambda a, b: d["cells"][names.index(a)][names.index(b)]
    side = lambda a, b, s: pct(cell(a, b)["by_side"]["win"][s])
    print(f"### Against the scripted bots and random play ({stage} checkpoints, win rate in %, "
          f"{d['deals_per_pair']} role deals per checkpoint pair and side)\n")
    print("| Method | Werewolves vs scripted village | Werewolves vs random village "
          "| Village vs scripted werewolves | Village vs random werewolves |")
    print("|---|---|---|---|---|")
    for name in [n for n in ORDER if n in names] + ["Heuristic", "Random"]:
        label = {"Heuristic": "Scripted bots", "Random": "Random play"}.get(name, name)
        print(f"| {label} | {side(name, 'Heuristic', 0)} | {side(name, 'Random', 0)} "
              f"| {side(name, 'Heuristic', 1)} | {side(name, 'Random', 1)} |")
    print(f"\n### Head-to-head, both sides ({stage}; win rate in % of the row's team against the column's)\n")
    print("| A \\ B | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for a in names:
        print(f"| {a} | " + " | ".join(f"{100 * cell(a, b)['win']:.1f}" for b in names) + " |")
    print(f"\n### Head-to-head, row as the werewolves against the column's village ({stage}; werewolf win rate in %)\n")
    print("| Werewolves \\ Village | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for a in names:
        print(f"| {a} | " + " | ".join(f"{100 * cell(a, b)['by_side']['win'][0]['mean']:.1f}" for b in names) + " |")
    print()


def exploiter(out_dir: str, sides_log: str, stage: str) -> None:
    gain = {}
    for row in csv.DictReader(open(f"{out_dir}/summary/exploiter.csv")):
        if row["stage"] == stage and row["metric"] in ("gain_mean", "gain_max"):
            gain[row["method"], row["metric"]] = row
    own, wolf, village = defaultdict(list), defaultdict(list), defaultdict(list)
    method = None
    for line in open(sides_log):
        m = re.match(r"== (\S+) seed (\d+) (\S+):", line)
        if m:
            method = m.group(1) if m.group(3) == stage else None
        elif method and line.startswith("werewolf win rate, frozen policy on both sides"):
            own[method].append(float(line.split(":")[1]))
            wolf[method].append([]); village[method].append([])
        elif method and line.startswith("exploiter seed"):
            w, v = re.search(r"werewolf it wins ([\d.]+)", line), re.search(r"village it wins ([\d.]+)", line)
            wolf[method][-1].append(float(w.group(1))); village[method][-1].append(float(v.group(1)))
    mean = lambda xs: statistics.mean(statistics.mean(x) for x in xs)
    print(f"### Exploiter against every {stage} checkpoint (PPO best response; reward +10 win, -10 loss)\n")
    print("| Method | Checkpoints | Gain, mean ± 95% CI | Gain, best exploiter seed | Self-play werewolf win % "
          "| Exploiter as werewolves, win % | Exploiter as village, win % |")
    print("|---|---|---|---|---|---|---|")
    for name in ORDER:
        k = KEYS[name]
        if (k, "gain_mean") not in gain:
            continue
        g, gm = gain[k, "gain_mean"], gain[k, "gain_max"]
        ci = f" ± {float(g['ci95']):.2f}" if g["ci95"] else ""
        sides = (f"{100 * statistics.mean(own[k]):.1f} | {100 * mean(wolf[k]):.1f} | {100 * mean(village[k]):.1f}"
                 if own[k] else " | | ")
        print(f"| {name} | {g['n']} | {float(g['mean']):+.2f}{ci} | {float(gm['mean']):+.2f} | {sides} |")
    print()


def strategy(out_dir: str, stage: str) -> None:
    rows = defaultdict(dict)
    for row in csv.DictReader(open(f"{out_dir}/summary/strategy_metrics.csv")):
        if row["stage"] == stage:
            rows[row["metric"].replace("game/", "")][row["method"]] = row
    methods = [KEYS[n] for n in ORDER]
    print(f"### Self-play behaviour ({stage} checkpoints, mean over seeds)\n")
    print("| Metric | " + " | ".join(ORDER) + " |")
    print("|---|" + "---|" * len(ORDER))
    for metric in METRICS:
        if metric in rows:
            print(f"| {metric} | " + " | ".join(
                f"{float(rows[metric][m]['mean']):.3f}" if m in rows[metric] and rows[metric][m]["mean"] not in ("", "nan") else ""
                for m in methods) + " |")
    print()


if __name__ == "__main__":
    out, sides = sys.argv[1], sys.argv[2]
    stage = sys.argv[3] if len(sys.argv) > 3 else "full"
    head_to_head(out, stage)
    exploiter(out, sides, stage)
    strategy(out, stage)
