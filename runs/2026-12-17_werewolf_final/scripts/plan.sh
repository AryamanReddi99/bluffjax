#!/bin/bash
# Manifest and plan of the final evaluation of a tag (CPU, a few seconds).
# usage: bash plan.sh CODE TAG EXPLOITER_STEPS EXPLOITER_SEEDS DEALS GAMES HALF_SEEDS
set -euo pipefail
CODE=$1; TAG=$2; EXP_STEPS=$3; EXP_SEEDS=$4; DEALS=$5; GAMES=$6; HALF_SEEDS=$7
source $HOME/dmlr-work/werewolf6/env.sh
export JAX_PLATFORMS=cpu
mkdir -p $F; cd $WT
python $W/manifest.py $W/runs/$TAG $F/manifest.json
python -m bluffjax.benchmarking.final plan $F/manifest.json $F/out --exploiter-timesteps $EXP_STEPS \
  --exploiter-seeds $EXP_SEEDS --exploiter-half-seeds $HALF_SEEDS --deals $DEALS --games $GAMES > $F/plan.log 2>&1
wc -l < $F/out/plan/exploiter.txt
