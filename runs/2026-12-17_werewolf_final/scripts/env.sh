# Sourced by the evaluation jobs: CODE and TAG must be set.
WT=$HOME/dmlr-wt/$CODE
W=$HOME/dmlr-work/werewolf6
F=$W/final/$TAG
export PATH=$HOME/bluffjax-dmlr/.venv/bin:$PATH PYTHONPATH=$WT:$W/scripts
export XLA_PYTHON_CLIENT_PREALLOCATE=false
