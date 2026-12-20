#!/bin/bash
# Head-to-head of the Bluff suite: every method's checkpoints (all run
# directories with a full/ checkpoint), the Heuristic and Random, with
# bluffjax.examples.head_to_head.evaluate (1000 mirrored deals per pair, half
# and full checkpoints). Writes $OUT/h2h/manifest.json and bluff_{stage}.*.
# usage: [sbatch] h2h_job.sh CLUSTER
set -u
S=$(dirname "$(scontrol show job ${SLURM_JOB_ID:-0} 2> /dev/null | grep -oP 'Command=\K\S+' || echo "$0")")
source $S/env_$1.sh
mkdir -p $OUT/h2h $OUT/logs
cd $WT
echo "h2h on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job ${SLURM_JOB_ID:-none}"
$PY - $OUT <<'PYEOF'
import glob, json, os, sys
names = {"ppo_nfsp": "PPO-NFSP", "pqn_nfsp": "PQN-NFSP", "ppo": "PPO", "pqn": "PQN", "mmd": "MMD", "rnad": "R-NaD"}
out = sys.argv[1]
runs = {name: sorted(d for d in glob.glob(f"{out}/runs/{m}/final_{m}_bluff_*") if os.path.isdir(f"{d}/full"))
        for m, name in names.items()}
assert all(runs.values()), runs
env = {"num_agents": 4, "num_ranks": 7, "num_suits": 4, "num_decks": 1, "horizon": 5000}
json.dump({"game": "bluff", "env_kwargs": env, "runs": runs}, open(f"{out}/h2h/manifest.json", "w"), indent=1)
PYEOF
[ $? = 0 ] || exit 1
t0=$(date +%s)
$PY -m bluffjax.examples.head_to_head.evaluate $OUT/h2h/manifest.json $OUT/h2h --deals ${DEALS:-1000} > $OUT/logs/h2h.out 2>&1
status=$?
echo "$(date '+%F %H:%M') h2h: exit $status, wall $(( $(date +%s) - t0 )) s"
exit $status
