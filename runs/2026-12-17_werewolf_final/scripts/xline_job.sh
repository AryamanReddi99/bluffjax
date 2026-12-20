#!/bin/bash
# SLURM job: one exploiter of a tag's list final/TAG/xlines.txt, the line of
# job type NAME (werewolf_METHOD_sSEED_STAGE), then that exploiter's win rate
# by side (exploiter_sides.py) into final/TAG/out/sides/NAME.log. An exploiter
# that has finished (it has evaluation.json) is not trained again.
# usage: sbatch xline_job.sh CODE TAG NAME SIDE_GAMES
set -euo pipefail
CODE=$1; TAG=$2; NAME=$3; SIDE_GAMES=$4
source $HOME/dmlr-work/werewolf6/env.sh
export JAX_PLATFORMS=cuda,cpu
cd $WT
echo "exploiter $NAME of $TAG on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0}"
cmd=$(grep -F "job_type=$NAME " $F/xlines.txt)
[ "$(echo "$cmd" | wc -l)" = 1 ] && [ -n "$cmd" ]
if ! ls $F/out/exploiter/werewolf/${NAME}_20*/evaluation.json > /dev/null 2>&1; then
  t0=$(date +%s)
  bash -c "$cmd" < /dev/null
  echo "line_wall_s $(( $(date +%s) - t0 ))"
fi
RUN=$(dirname "$(ls $F/out/exploiter/werewolf/${NAME}_20*/evaluation.json | tail -1)")
FROZEN=$(echo "$cmd" | grep -o 'run_dir:"[^"]*"' | cut -d'"' -f2)
METHOD=$(echo "$cmd" | grep -o 'method:"[^"]*"' | cut -d'"' -f2)
STAGE=$(echo "$cmd" | grep -o 'stage:"[^"]*"' | cut -d'"' -f2)
INDEX=$(echo "$cmd" | grep -o 'seed_index:[0-9]*' | cut -d: -f2)
SEED=$(echo "$NAME" | grep -o '_s[0-9]*_' | tr -d '_s')
mkdir -p $F/out/sides
cd $W/scripts
{ echo "== $METHOD seed $SEED $STAGE: 1 run(s)"; python exploiter_sides.py "$FROZEN" $METHOD $STAGE $INDEX "$RUN" $SIDE_GAMES; } > $F/out/sides/$NAME.log.tmp
mv $F/out/sides/$NAME.log.tmp $F/out/sides/$NAME.log
echo "line done"
