#!/bin/bash
# usage: run_job.sh NAME GPU FLAGS...  (on the box; resumes from last.pt after a crash, up to 3 attempts)
NAME=$1; GPU=$2; shift 2
cd /workspace/code || exit 1
mkdir -p logs runs
export AVITO_FEATS=/workspace/feats PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=$GPU
for i in 1 2 3; do
  [ -f "runs/$NAME/submission.parquet" ] && break
  echo "[$(date '+%d.%m %H:%M:%S')] attempt $i: python nn_rank.py train --data /workspace/competition --out runs/$NAME $*" >> "logs/$NAME.log"
  python nn_rank.py train --data /workspace/competition --out "runs/$NAME" "$@" >> "logs/$NAME.log" 2>&1
  sleep 20
done
if [ -f "runs/$NAME/submission.parquet" ]; then echo "[$(date '+%d.%m %H:%M:%S')] DONE" >> "logs/$NAME.log"; touch "runs/$NAME/DONE"; fi
