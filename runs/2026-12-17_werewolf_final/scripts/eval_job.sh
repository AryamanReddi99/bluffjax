#!/bin/bash
# SLURM job: the checkpoint metrics and the head-to-head of a tag's plan.
# usage: sbatch eval_job.sh CODE TAG DEALS GAMES
set -euo pipefail
CODE=$1; TAG=$2; DEALS=$3; GAMES=$4
source $HOME/dmlr-work/werewolf6/env.sh
export JAX_PLATFORMS=cuda,cpu
cd $WT
echo "eval $TAG on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job $SLURM_JOB_ID"
python -m bluffjax.benchmarking.final evaluate $F/manifest.json $F/out --settings werewolf --games $GAMES
python -m bluffjax.examples.head_to_head.evaluate $F/out/plan/h2h/werewolf.json $F/out/h2h/werewolf --deals $DEALS
echo "eval done"
