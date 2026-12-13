#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /pfss/mlde/workspaces/mlde_wsp_RAI_WS/ar44ruca/dmlr-work/final/eval/logs/evaluate/%A_%a.out
# checkpoint evaluation per setting: 13 jobs, 1 per array task.
# Submit: sbatch -J evaluate -t <time per task> --array=0-12 /pfss/mlde/workspaces/mlde_wsp_RAI_WS/ar44ruca/dmlr-work/final/eval/plan/evaluate.sbatch
cd /pfss/mlde/workspaces/mlde_wsp_RAI_WS/ar44ruca/dmlr-wt/2da0ac4 || exit 1
export PATH=$HOME/.local/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
first=$((SLURM_ARRAY_TASK_ID * 1 + 1))
last=$((first + 1 - 1))
sed -n "${first},${last}p" /pfss/mlde/workspaces/mlde_wsp_RAI_WS/ar44ruca/dmlr-work/final/eval/plan/evaluate.txt | while IFS= read -r line; do
  echo "$(date +%F_%T) start: $line"
  eval "uv run --no-sync $line" < /dev/null
  echo "$(date +%F_%T) exit $?"
done
