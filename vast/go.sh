#!/bin/bash
# usage (on the box): nohup bash go.sh A|B > logs/go.log 2>&1 &
# Runs unattended (survives a power cut at home): download competition data from Yandex, wait for our features (marker logs/feats_ok
# from upload.sh after verification), verify data against the home manifest, setup, logit teacher on all GPUs, launch the students.
cd /workspace/code || exit 1
M=$1
mkdir -p logs
say() { echo "[$(date '+%d.%m %H:%M:%S')] $*"; }
if [ ! -f /workspace/competition/train/item_embeddings/data.memmap ]; then
  say "download start"
  python fetch_zip_stream.py https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip /workspace/competition 10 > logs/fetch.log 2>&1
  say "download finished: $(tail -1 logs/fetch.log)"
fi
python hash_manifest.py /workspace/competition > logs/box_hash.txt
if diff -q manifest_hash.txt logs/box_hash.txt > /dev/null; then say "DATA VERIFY OK"; else say "DATA MISMATCH"; diff manifest_hash.txt logs/box_hash.txt | head; exit 1; fi
until [ -f logs/feats_ok ]; do sleep 30; done
say "features verified at home side"
bash setup.sh > logs/setup.log 2>&1 || { say "setup failed"; tail logs/setup.log; exit 1; }
say "setup ok: $(grep -E 'torch|GPUs' logs/setup.log | tr '\n' ' ')"
if [ ! -f /workspace/feats/teach_hz7L/DONE ]; then
  bash teacher.sh "$(nvidia-smi -L | wc -l)"
  until [ -f /workspace/feats/teach_hz7L/DONE ]; do sleep 30; done
fi
say "teacher ready: $(cat /workspace/feats/teach_hz7L/meta.json | tr -d '\n ' | cut -c1-200)"
JOBS=jobs_$M.txt bash launch.sh
say "students launched"
