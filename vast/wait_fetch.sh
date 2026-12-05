#!/bin/bash
# usage: wait_fetch.sh MACHINE FEATS_BYTES — machine C: wait for both Yandex fetches (parquet + parallel embeddings) and the feature copy from A, then go.sh
cd /workspace/code || exit 1
M=$1; FB=$2
until [ -f /workspace/competition/train/item_embeddings/data.memmap ] && ! pgrep -f "fetch_zip_stream|fetch_member_parallel" > /dev/null \
  && [ -f /workspace/feats/teach_hz7L/DONE ] && [ "$(du -sb /workspace/feats | cut -f1)" -ge "$FB" ]; do sleep 30; done
touch logs/feats_ok
bash go.sh "$M"
