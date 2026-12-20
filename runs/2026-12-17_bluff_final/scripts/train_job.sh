#!/bin/bash
# One method of the Bluff suite: self-play for 1e9 env steps with the method's
# frozen settings (bluffjax/examples/bluff/config_METHOD.yaml), half and full
# checkpoints. Changed for this game: the size and step limit (game.sh),
# vf_clip where the method has one, PPO's discount 0.99
# and R-NaD's rollout shape: its window holds a whole step limit, so 8 envs x
# 5000 steps = 40000 transitions per learner step (120 to 400 games, OpenSpiel
# plays 256) and 25000 learner steps = 1e9 env steps.
# usage: [sbatch] train_job.sh CLUSTER METHOD [SEED=2000 NUM_SEEDS=10]
set -u
m=$2; seed=${3:-2000}; n=${4:-10}
S=$(dirname "$(scontrol show job ${SLURM_JOB_ID:-0} 2> /dev/null | grep -oP 'Command=\K\S+' || echo "$0")")
source $S/env_$1.sh; source $S/game.sh
declare -A EXTRA=(
  [ppo]="gamma=0.99 vf_clip=$VF_CLIP" [ppo_nfsp]="vf_clip=$VF_CLIP" [mmd]="vf_clip=$VF_CLIP" [pqn]="" [pqn_nfsp]=""
  [rnad]="num_envs=8 num_steps_per_env_per_update=5000 num_update_steps=25000"
)
mkdir -p $OUT/runs/$m $OUT/logs
cd $WT
echo "train $m seed $seed x $n on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) job ${SLURM_JOB_ID:-none}"
t0=$(date +%s)
$PY bluffjax/examples/bluff/bluff_$m.py $ENV_TRAIN ${EXTRA[$m]} seed=$seed num_seeds=$n save_dir=$OUT/runs/$m \
  hydra.run.dir=$OUT/hydra/train_${m}_$seed job_type=final_${m}_bluff > $OUT/logs/train_${m}_$seed.out 2>&1
status=$?
echo "$(date '+%F %H:%M') train $m seed $seed: exit $status, wall $(( $(date +%s) - t0 )) s"
exit $status
