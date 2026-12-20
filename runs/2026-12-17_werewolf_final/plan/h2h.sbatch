#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o /home/reddi/dmlr-work/werewolf6/final/full_8p2w_visible_reveal/out/logs/h2h/%A_%a.out
# head-to-head per setting: 1 jobs, 1 per array task.
# Submit: sbatch -J h2h -t <time per task> --array=0-0 /home/reddi/dmlr-work/werewolf6/final/full_8p2w_visible_reveal/out/plan/h2h.sbatch
cd /home/reddi/dmlr-wt/ww1216r || exit 1
export PATH=$HOME/.local/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
first=$((SLURM_ARRAY_TASK_ID * 1 + 1))
last=$((first + 1 - 1))
sed -n "${first},${last}p" /home/reddi/dmlr-work/werewolf6/final/full_8p2w_visible_reveal/out/plan/h2h.txt | while IFS= read -r line; do
  echo "$(date +%F_%T) start: $line"
  eval "uv run --no-sync $line" < /dev/null
  echo "$(date +%F_%T) exit $?"
done
