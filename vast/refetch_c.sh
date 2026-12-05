#!/bin/bash
cd /workspace/code || exit 1
for p in $(ps -eo pid,args | grep "[f]etch_zip_stream" | awk "{print $1}"); do kill $p; done; sleep 1
find /workspace/competition -name "*.part" -delete
U=https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
(FZS_SKIP=train/item_embeddings/data.memmap setsid nohup python fetch_zip_stream.py $U /workspace/competition 16 > logs/fetch3.log 2>&1 < /dev/null &)
sleep 2; ps -eo args | grep -E "[f]etch_zip|[w]ait_fetch" | cut -c1-60
