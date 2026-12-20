#!/bin/bash
# Brings a tag to 10 seeds per method with the exploiter budget of 17 Dec
# (one exploiter seed of 1e9 steps per full checkpoint):
# 1. waits for the SLURM training jobs of the seed tags (JOBS: lines "METHOD
#    SEED_TAG JOBID", written when they were submitted with
#    slurm/submit_train.sh) and copies each finished run to
#    runs/SEED_TAG/METHOD/ here; stops if a job ended without its DONE file;
# 2. plans the final evaluation of TAG over all its seeds on the cluster
#    (the tag's earlier evaluation was moved to final/TAG_5seeds before);
# 3. submits the checkpoint metrics and head-to-head (one job) and one
#    xline_job.sh per exploiter that has no job yet (XJOBS: lines "NAME ias
#    JOBID" of the exploiters already submitted from final/TAG/xlines.txt,
#    whose commands must be the plan's);
# 4. waits for them, submits a second job for an exploiter that left no
#    result, then the tables (agg_sides_job.sh), and copies final/TAG back.
# usage: CODE=<code copy> finish_seeds10.sh TAG JOBS XJOBS DEALS GAMES SIDE_GAMES
set -u
TAG=$1; JOBS=$2; XJOBS=$3; DEALS=$4; GAMES=$5; SIDE_GAMES=$6
OUT=/home/aryaman/Desktop/project-bluff/bluffjax-paper/work/werewolf6
C="ssh -o BatchMode=yes -o ConnectTimeout=20 cluster"
W=dmlr-work/werewolf6
cd $OUT
log() { echo "$(date '+%F %H:%M') $*" | tee -a logs/finish_seeds10_$TAG.log; }
wait_jobs() {  # until none of the job ids (comma-separated) is in the queue
  while true; do
    Q=$($C "squeue -h -u reddi -o %i; echo asked")
    if echo "$Q" | grep -q asked; then
      LEFT=0
      for J in ${1//,/ }; do echo "$Q" | grep -q -x "$J" && LEFT=1; done
      [ $LEFT = 0 ] && break
    fi
    sleep 120
  done
}

REMAINING=$(awk '{print $1":"$2":"$3}' $JOBS)
while [ -n "$REMAINING" ]; do
  NEXT=""
  for X in $REMAINING; do
    IFS=: read -r M T J <<< "$X"
    STATE=$($C "squeue -h -j $J -o %T 2>/dev/null | head -1; echo asked")
    if echo "$STATE" | grep -q asked && ! echo "$STATE" | grep -q -E "RUNNING|PENDING|COMPLETING|CONFIGURING"; then
      D=$($C "cat $W/runs/$T/$M/DONE 2>/dev/null")
      if [ "$(basename "$D" | cut -d_ -f2)" != "$J" ]; then log "$M $T: job $J ended without its DONE file, stopping"; exit 1; fi
      mkdir -p runs/$T/$M
      if rsync -a --exclude hydra -e "ssh -o BatchMode=yes" cluster:$D/ runs/$T/$M/; then
        echo "$D" > runs/$T/$M/DONE_CLUSTER; log "$M $T done ($D), copied"; continue
      fi
    fi
    NEXT="$NEXT $X"
  done
  REMAINING=$NEXT
  [ -n "$REMAINING" ] && sleep 120
done
log "all training runs done"

scp -q -o BatchMode=yes slurm/{manifest.py,env.sh,plan.sh,eval_job.sh,xline_job.sh,agg_sides_job.sh} cluster:$W/
SEED_TAGS=$(awk '{print $2}' $JOBS | sort -u)
for M in ppo pqn mmd ppo_nfsp pqn_nfsp rnad; do
  $C "cp $W/runs/$TAG/$M/DONE $W/runs/$TAG/$M/USE; for T in $(echo $SEED_TAGS); do if [ -f $W/runs/\$T/$M/DONE ]; then cat $W/runs/\$T/$M/DONE >> $W/runs/$TAG/$M/USE; fi; done"
  log "$M: $($C "cat $W/runs/$TAG/$M/USE" | tr '\n' ' ')"
done
LINES=$($C "bash $W/plan.sh $CODE $TAG 1e9 1 $DEALS $GAMES 0" | tail -1)
log "planned: $LINES exploiter jobs"
# the exploiters submitted before the plan must be the plan's
if ! $C "cd $W/final/$TAG && [ \"\$(grep -c -F -x -f xlines.txt out/plan/exploiter.txt)\" = \"\$(wc -l < xlines.txt)\" ] && cp out/plan/exploiter.txt xlines.txt"; then
  log "the plan does not contain the exploiter commands submitted before, stopping"; exit 1
fi
SB="cd $W && sbatch --parsable -p main -n 1 -c 4 --mem=24G --gres=gpu:1 --constraint=vram24gb -o logs/%x_%j.out"
EVAL=$($C "$SB -J wwe_eval -t 06:00:00 eval_job.sh $CODE $TAG $DEALS $GAMES")
for N in $($C "grep -o 'job_type=[^ ]*' $W/final/$TAG/xlines.txt | cut -d= -f2"); do
  grep -q "^$N " $XJOBS || echo "$N ias $($C "$SB -J x_${N#werewolf_} -t 03:00:00 xline_job.sh $CODE $TAG $N $SIDE_GAMES")" >> $XJOBS
done
log "submitted the evaluation job $EVAL; $(wc -l < $XJOBS) exploiter jobs"

wait_jobs "$EVAL,$(awk '{print $3}' $XJOBS | tr '\n' ',' | sed 's/,$//')"
AGAIN=""
for N in $(awk '{print $1}' $XJOBS | sort -u); do
  if ! $C "ls $W/final/$TAG/out/sides/$N.log" > /dev/null 2>&1; then
    J=$($C "$SB -J x_${N#werewolf_} -t 03:00:00 xline_job.sh $CODE $TAG $N $SIDE_GAMES")
    echo "$N ias $J" >> $XJOBS; AGAIN="$AGAIN,$J"; log "$N left no result, second job $J"
  fi
done
[ -n "$AGAIN" ] && wait_jobs "${AGAIN#,}"
AGG=$($C "$SB -J wwe_agg -t 01:00:00 agg_sides_job.sh $CODE $TAG")
wait_jobs "$AGG"
log "jobs ended: $($C "sacct -X -n -j $EVAL,$AGG --format=JobName%12,State%14,Elapsed" | tr -s ' ' | tr '\n' ';') exploiter jobs: $($C "sacct -X -n -j $(awk '{print $3}' $XJOBS | tr '\n' ',' | sed 's/,$//') --format=State%14" | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
mkdir -p final/$TAG
rsync -a -e "ssh -o BatchMode=yes" --exclude '*.npz' cluster:$W/final/$TAG/ final/$TAG/
rsync -a -e "ssh -o BatchMode=yes" --include 'wwe_*' --include 'x_*' --include 'ww_*' --exclude '*' cluster:$W/logs/ logs/cluster/
log "copied final/$TAG; summary: $(python3 -c "import json; d=json.load(open('final/$TAG/out/summary/summary.json')); print({k: (v if not isinstance(v, (list, dict)) else {a: len(b) if isinstance(b, (list, dict)) else b for a, b in v.items()} if isinstance(v, dict) else len(v)) for k, v in d.items()})")"
