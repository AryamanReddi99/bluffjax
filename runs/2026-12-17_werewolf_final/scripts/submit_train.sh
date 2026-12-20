#!/bin/bash
# Submit one training run to the IAS cluster as job ww_METHOD.
# CODE: the code copy ~/dmlr-wt/CODE; OVERRIDES: one string of extra config
# overrides ("" for none).
# usage: bash submit_train.sh METHOD QOS(normal|scavenger) CODE TAG OVERRIDES [sbatch options]
set -euo pipefail
M=$1; QOS=$2; CODE=$3; TAG=$4; OVERRIDES=$5; shift 5
EXTRA=""; [ "$QOS" = scavenger ] && EXTRA="--qos=scavenger --requeue"
ssh -o BatchMode=yes cluster "cd ~/dmlr-work/werewolf6 && sbatch --parsable -J ww_$M -p main -n 1 -c 4 --mem=24G -t 10:00:00 \
  --gres=gpu:1 --constraint=vram24gb $EXTRA $* -o logs/%x_%j.out train.sh $CODE $TAG $M $OVERRIDES"
