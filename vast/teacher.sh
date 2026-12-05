#!/bin/bash
# usage: teacher.sh [N_PARTS]  — logit-pooled teacher of 7 hz nets (27_teacher.py --pool logit --lead-fixwin) split over GPUs
# each part loads train embeddings in RAM (~10.4 GB) -> N_PARTS 4 needs ~70 GB RAM
cd /workspace/code || exit 1
N=${1:-4}
NG=$(nvidia-smi -L | wc -l)
R=runs/nn_hz_lead_e10_s86,runs/nn_hz_lead_e10_s87,runs/nn_hz_lead_all_e10_s88,runs/nn_hz_lead_e12_s89,runs/nn_hz_lead_all_e12_s90,runs/nn_hz_lead_all_e12_s91,runs/nn_hz_lead_all_e12_s92
export AVITO_FEATS=/workspace/feats PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
mkdir -p logs
for k in $(seq 0 $((N - 1))); do
  CUDA_VISIBLE_DEVICES=$((k % NG)) nohup setsid python 27_teacher.py --runs $R --out /workspace/feats/teach_hz7L --pool logit --lead-fixwin \
    --data /workspace/competition --part $k/$N > logs/teacher_$k.log 2>&1 < /dev/null &
  sleep 5
done
echo "started $N teacher parts; done when /workspace/feats/teach_hz7L/DONE exists"
