#!/bin/bash
# usage: launch.sh [NAME ...]  — start jobs from jobs.txt (all, or only the listed names) in the background
cd /workspace/code || exit 1
JOBS=${JOBS:-jobs.txt}
COMMON="--opt muon --sched wsd --lr 1e-3 --wd 0.02 --warmup 500 --aux-pos 1.0 --aux-tau 3 --eval-every 15000 --ema 0.999 --istat --covis --hist-norm --item-mlp --fp32-sim --lead --lead-dir /workspace/feats/lead_rnd --arch hz --heads 4 --xcols --pair-cv --no-emb-ram"
mkdir -p logs
grep -v "^#" "$JOBS" | while read -r NAME GPU FLAGS; do
  [ -z "$NAME" ] && continue
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$NAME"; then continue; fi
  if grep -qas "[r]uns/${NAME}" /proc/[0-9]*/cmdline; then echo "already running: $NAME"; continue; fi
  nohup setsid bash run_job.sh "$NAME" "$GPU" $COMMON $FLAGS > /dev/null 2>&1 < /dev/null &
  echo "started $NAME on GPU $GPU"
  sleep 2
done
