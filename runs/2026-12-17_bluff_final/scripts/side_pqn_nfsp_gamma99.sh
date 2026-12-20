#!/bin/bash
# Side check, not part of the suite: PQN-NFSP as in train_job.sh but with
# discount 0.99 instead of its frozen 1.0, 5 seeds, into
# $OUT/side/pqn_nfsp_gamma99.
# usage: [sbatch] side_pqn_nfsp_gamma99.sh CLUSTER
set -u
S=$(dirname "$(scontrol show job ${SLURM_JOB_ID:-0} 2> /dev/null | grep -oP 'Command=\K\S+' || echo "$0")")
source $S/env_$1.sh; source $S/game.sh
mkdir -p $OUT/side/pqn_nfsp_gamma99 $OUT/logs
cd $WT
t0=$(date +%s)
$PY bluffjax/examples/bluff/bluff_pqn_nfsp.py $ENV_TRAIN gamma=0.99 seed=2000 num_seeds=5 \
  save_dir=$OUT/side/pqn_nfsp_gamma99 hydra.run.dir=$OUT/hydra/side_pqn_nfsp_gamma99 \
  job_type=side_pqn_nfsp_gamma99_bluff > $OUT/logs/side_pqn_nfsp_gamma99.out 2>&1
status=$?
echo "$(date '+%F %H:%M') side pqn_nfsp gamma 0.99: exit $status, wall $(( $(date +%s) - t0 )) s"
exit $status
