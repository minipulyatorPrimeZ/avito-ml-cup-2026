#!/bin/bash
# usage: wait_copy.sh MACHINE FEATS_BYTES — wait until data and features copied from machine A are complete, then run go.sh
cd /workspace/code || exit 1
M=$1; FB=$2
until [ -f /workspace/feats/teach_hz7L/DONE ] \
  && [ "$(du -sb /workspace/feats | cut -f1)" -ge "$FB" ] \
  && [ "$(du -sb /workspace/competition | cut -f1)" -ge 21306000000 ]; do sleep 30; done
sleep 60
touch logs/feats_ok
bash go.sh "$M"
