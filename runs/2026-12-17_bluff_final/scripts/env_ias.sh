# The Bluff suite on the IAS cluster (sourced by the job scripts): code copy
# (bluff_redesign/snapshots/v2), Python, output directory, and the game.
WT=$HOME/dmlr-wt/bluff_v2
PY=$HOME/bluffjax-dmlr/.venv/bin/python
OUT=$HOME/dmlr-work/bluff_suite
export PYTHONPATH=$WT XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
export JAX_PLATFORMS=cuda,cpu  # fail instead of falling back to the CPU
