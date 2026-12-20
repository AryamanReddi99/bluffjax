# The Bluff suite on nash (sourced by the job scripts); GPU steps take the
# machine's GPU lock.
WT=/home/aryaman/Desktop/project-bluff/bluffjax-paper/work/bluff_redesign/snapshots/v2
PY="flock /home/aryaman/bluffjax-dev/gpu.lock /home/aryaman/anaconda3/envs/bluff/bin/python"
OUT=/home/aryaman/Desktop/project-bluff/bluffjax-paper/work/bluff_suite
export PYTHONPATH=$WT XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
