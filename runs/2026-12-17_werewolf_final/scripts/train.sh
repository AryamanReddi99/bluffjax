#!/bin/bash
# SLURM job of one training run of Werewolf with 8 players, 2 werewolves and
# visible votes: the same run as run_full_8p2w.sh on nash (the method's
# frozen hyperparameters, vf_clip 1.7, R-NaD 206 envs x 31 steps x 156500
# learner steps, seed 0 and the config's seeds), from the code copy
# ~/dmlr-wt/CODE with the checkout's venv. Every attempt (a requeued
# scavenger job starts again) has its own directory; DONE in the method's
# directory names the attempt that finished.
# Further arguments are config overrides (env_kwargs.reveal_roles=true).
# usage: sbatch [options] train.sh CODE TAG METHOD [override ...]
set -euo pipefail
CODE=$1; TAG=$2; M=$3; shift 3
WT=$HOME/dmlr-wt/$CODE; PY=$HOME/bluffjax-dmlr/.venv/bin/python
B=$HOME/dmlr-work/werewolf6/runs/$TAG/$M
D=$B/job_${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}
mkdir -p "$D"
# JAX_PLATFORMS=cuda,cpu: fail instead of falling back to the CPU
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$WT JAX_PLATFORMS=cuda,cpu
cd $WT
echo "train $TAG $M on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader) code $CODE job $SLURM_JOB_ID restart ${SLURM_RESTART_COUNT:-0}"
args=(env_kwargs.num_agents=8 env_kwargs.num_werewolves=2 env_kwargs.visible_votes=true
      "save_dir=$D" "hydra.run.dir=$D/hydra" "$@")
case $M in
  pqn|pqn_nfsp) args+=(compare_episodes=512 compare_interval=10) ;;
  ppo|mmd|ppo_nfsp) args+=(vf_clip=1.7 compare_episodes=512 compare_interval=10) ;;
  rnad) args+=(num_update_steps=156500 num_envs=206 num_steps_per_env_per_update=31) ;;
esac
echo "python bluffjax/examples/werewolf/werewolf_$M.py ${args[*]}"
t0=$(date +%s)
$PY bluffjax/examples/werewolf/werewolf_$M.py "${args[@]}"
echo "wall_s $(( $(date +%s) - t0 ))"
echo "$D" > "$B/DONE"
