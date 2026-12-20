"""The final pipeline's manifest of a tag's training runs on the cluster.

    python manifest.py RUNS_DIR MANIFEST

RUNS_DIR/<method>/USE names, one per line, the directories that hold the
method's run directories (written by eval_cluster.sh on nash: the SLURM
attempt that finished, or the copy of the runs trained on nash; further lines
are the attempts of the tags that add seeds). The method's seeds are numbered
in that order.
"""

import glob
import json
import sys


def main(runs_dir: str, manifest: str) -> None:
    runs = []
    for method in ["ppo", "pqn", "mmd", "ppo_nfsp", "pqn_nfsp", "rnad"]:
        for use in open(f"{runs_dir}/{method}/USE").read().split():
            dirs = sorted(glob.glob(f"{use}/*_20*"))
            assert dirs, f"no run directory in {use}"
            runs += [{"method": method, "game": "werewolf", "run_dir": d} for d in dirs]
    json.dump({"runs": runs}, open(manifest, "w"), indent=1)
    print(len(runs), "runs")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
