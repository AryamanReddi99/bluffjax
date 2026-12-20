#!/bin/bash
# SLURM job, after the exploiter jobs (xline_job.sh): sides.log from their
# by-side logs in the plan's order, then the tables.
# usage: sbatch agg_sides_job.sh CODE TAG
set -euo pipefail
CODE=$1; TAG=$2
source $HOME/dmlr-work/werewolf6/env.sh
export JAX_PLATFORMS=cuda,cpu
for N in $(grep -o "job_type=[^ ]*" $F/xlines.txt | cut -d= -f2); do cat $F/out/sides/$N.log; done > $F/sides.log
cd $WT
python -m bluffjax.benchmarking.final aggregate $F/manifest.json $F/out
echo "aggregate done"
