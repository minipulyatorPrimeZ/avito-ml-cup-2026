#!/bin/bash
# 03.12 H27 (on box C): second-round teacher = logit pool of the gen-1 students (s93 if it arrives from home by 07:45 UTC, s94..s99),
# then one gen-2 student on it. Depth: 4 blocks if s98 (b4) best val >= s99 (b2) best val - 0.0003, else 2.
# usage: setsid nohup bash teacher2.sh > logs/teacher2_go.log 2>&1 < /dev/null &
cd /workspace/code || exit 1
mkdir -p logs
say() { echo "[$(date '+%d.%m %H:%M:%S')] $*"; }
until [ -f runs/nn_hz_lead_kd_b4_e10_s98/DONE ] && [ -f runs/nn_hz_lead_kd_all_e10_s99/DONE ]; do sleep 60; done
say "s98, s99 done"
DL=$(date -d '07:45' +%s)
until [ -f runs/nn_hz_lead_kd_e12_s93/model.pt ] || [ "$(date +%s)" -ge "$DL" ]; do sleep 60; done
sleep 30
R=runs/nn_hz_lead_kd_e10_s94,runs/nn_hz_lead_kd_all_e10_s95,runs/nn_hz_lead_kd_e10_s96,runs/nn_hz_lead_kd_all_e10_s97,runs/nn_hz_lead_kd_b4_e10_s98,runs/nn_hz_lead_kd_all_e10_s99
[ -f runs/nn_hz_lead_kd_e12_s93/model.pt ] && R=runs/nn_hz_lead_kd_e12_s93,$R
say "teacher runs: $R"
export AVITO_FEATS=/workspace/feats PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
if [ ! -f /workspace/feats/teach_kd7L/DONE ]; then
  python 27_teacher.py --runs "$R" --out /workspace/feats/teach_kd7L --pool logit --lead-fixwin --data /workspace/competition > logs/teacher2.log 2>&1
fi
[ -f /workspace/feats/teach_kd7L/DONE ] || { say "teacher FAILED"; tail -5 logs/teacher2.log; exit 1; }
say "teacher ready: $(tr -d '\n ' < /workspace/feats/teach_kd7L/meta.json | cut -c1-400)"
B=$(python -c "
import json
b = lambda n: max(h['val_ndcg'] for h in json.load(open(f'runs/{n}/history.json')))
print(4 if b('nn_hz_lead_kd_b4_e10_s98') >= b('nn_hz_lead_kd_all_e10_s99') - 0.0003 else 2)")
say "depth for gen-2 student: $B blocks"
echo "nn_hz_lead_kd2_all_b${B}_e10_s103 0 --d 192 --hz-blocks $B --epochs 10 --seed 103 --lead-fixwin --distill 1.0 --distill-dir /workspace/feats/teach_kd7L" > jobs_C2.txt
JOBS=jobs_C2.txt bash launch.sh
say "gen-2 student launched"
