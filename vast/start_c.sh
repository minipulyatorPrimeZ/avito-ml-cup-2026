#!/bin/bash
cd /workspace/code || exit 1
U=https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
(FZS_SKIP=train/item_embeddings/data.memmap setsid nohup python fetch_zip_stream.py $U /workspace/competition 32 > logs/fetch.log 2>&1 < /dev/null &)
(setsid nohup python fetch_member_parallel.py $U competition/train/item_embeddings/data.memmap /workspace/competition/train/item_embeddings/data.memmap 32 > logs/fetch_emb.log 2>&1 < /dev/null &)
sleep 5
(setsid nohup bash wait_fetch.sh C 10475654328 > logs/go.log 2>&1 < /dev/null &)
sleep 1
ps -eo args | grep -E "[f]etch_zip|[f]etch_member|[w]ait_fetch" | cut -c1-80
