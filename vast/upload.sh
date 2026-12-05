#!/bin/bash
# usage (home, Git Bash): bash /d/avitoTech/competition/vast/upload.sh MODE
#   code  — nn_rank.py, common.py, 27_teacher.py, 7 teacher nets, vast scripts (~150 MB)
#   feats — our features only (istats, covis_nn, covis_pair, lead_rnd; ~10 GB raw, ~2.5 GB over ssh compression)
#   data  — competition data from home too (only if the box cannot download it): impressions + embeddings streams
#   verify — feats: file count / bytes home vs box; competition data: hash_manifest.py diff (box vs home manifest)
#   all   — code + feats + data + verify
source /d/avitoTech/competition/vast/home_conn.sh
LOG=/d/avitoTech/tmp/vast_upload.log
what=${1:-all}
stamp() { date '+%d.%m %H:%M:%S'; }
is() { for w in "$@"; do [ "$what" = "$w" ] && return 0; done; return 1; }

if is code all; then
  ls /d/avitoTech/feats/train/*.parquet | xargs -n1 basename > /d/avitoTech/competition/vast/exclude_list.txt
  $SSH "mkdir -p /workspace/competition /workspace/feats /workspace/code/logs /workspace/code/runs" || exit 1
  tar -C /d/avitoTech/competition -cf - nn_rank.py common.py 27_teacher.py | $SSH "tar -xf - -C /workspace/code" || exit 1
  # 7 teacher nets (model.pt + val_pred.parquet, ~150 MB) for teacher.sh
  (cd /d/avitoTech/competition && tar -cf - $(for r in nn_hz_lead_e10_s86 nn_hz_lead_e10_s87 nn_hz_lead_all_e10_s88 nn_hz_lead_e12_s89 nn_hz_lead_all_e12_s90 nn_hz_lead_all_e12_s91 nn_hz_lead_all_e12_s92; do echo runs/$r/model.pt runs/$r/val_pred.parquet runs/$r/config.json; done)) | $SSH "tar -xf - -C /workspace/code" || exit 1
  tar -C /d/avitoTech/competition/vast -cf - --exclude=host.txt . | $SSH "tar -xf - -C /workspace/code && sed -i 's/\r$//' /workspace/code/*.sh /workspace/code/jobs*.txt /workspace/code/exclude_list.txt /workspace/code/manifest_hash.txt && chmod +x /workspace/code/*.sh" || exit 1
  echo "[$(stamp)] code OK" | tee -a $LOG
fi

t0=$(date +%s)
if is feats all; then
  echo "[$(stamp)] feats upload start" | tee -a $LOG
  ( tar -C /d/avitoTech/feats -cf - istats.npz covis_nn covis_pair | $SSH "tar -xf - -C /workspace/feats" \
      && echo "[$(stamp)] istats+covis OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] istats+covis FAILED" | tee -a $LOG ) &
  ( tar -C /d/avitoTech/feats -cf - lead_rnd | $SSH "tar -xf - -C /workspace/feats" \
      && echo "[$(stamp)] lead_rnd OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] lead_rnd FAILED" | tee -a $LOG ) &
  wait
fi

if is data all; then
  echo "[$(stamp)] competition data upload start" | tee -a $LOG
  ( tar -C /d/avitoTech/competition/competition -cf - val test train/impressions | $SSH "tar -xf - -C /workspace/competition" \
      && echo "[$(stamp)] impressions OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] impressions FAILED" | tee -a $LOG ) &
  ( tar -C /d/avitoTech/competition/competition -cf - train/item_embeddings | $SSH "tar -xf - -C /workspace/competition" \
      && echo "[$(stamp)] embeddings OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] embeddings FAILED" | tee -a $LOG ) &
  wait
fi

if is verify feats all; then
  CNT='find istats.npz covis_nn covis_pair lead_rnd -type f -printf "%s\n" | awk "{n++; s+=\$1} END {printf \"%d %.0f\", n, s}"'
  loc=$(cd /d/avitoTech/feats && eval "$CNT")
  rem=$($SSH "cd /workspace/feats && $CNT")
  echo "[$(stamp)] feats files/bytes home: $loc   box: $rem" | tee -a $LOG
  if [ "$loc" = "$rem" ]; then echo "FEATS VERIFY OK" | tee -a $LOG; $SSH "touch /workspace/code/logs/feats_ok"; else echo "FEATS VERIFY MISMATCH" | tee -a $LOG; fi
fi
if is verify data all; then
  $SSH "cd /workspace/code && python hash_manifest.py /workspace/competition > /tmp/box_hash.txt && diff -q manifest_hash.txt /tmp/box_hash.txt > /dev/null && echo DATA VERIFY OK || { echo DATA VERIFY MISMATCH; diff manifest_hash.txt /tmp/box_hash.txt | head -20; }" | tee -a $LOG
fi
