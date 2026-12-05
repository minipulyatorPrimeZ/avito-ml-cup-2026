#!/bin/bash
# 03.12 H27 (home, called by tasks\099dh): (1) once s93 is finished at home, upload it to box C for the teacher (model.pt last, so the box
# sees model.pt only when the files are complete); (2) if the teacher teach_kd7L on C is DONE, download it to D:\avitoTech\feats\teach_kd7L.
export VAST_HOST_FILE=/d/avitoTech/competition/vast/host_C.txt
source /d/avitoTech/competition/vast/home_conn.sh
stamp() { date '+%d.%m %H:%M:%S'; }
S93=nn_hz_lead_kd_e12_s93
cd /d/avitoTech/competition || exit 1
if [ -f runs/$S93/submission.parquet ] && ! $SSH "test -f /workspace/code/runs/$S93/model.pt" 2>/dev/null; then
  tar -cf - runs/$S93/config.json runs/$S93/val_pred.parquet runs/$S93/history.json runs/$S93/model.pt | $SSH "tar -xf - -C /workspace/code" \
    && echo "[$(stamp)] s93 uploaded" || echo "[$(stamp)] s93 upload FAILED"
fi
if [ ! -f /d/avitoTech/feats/teach_kd7L/DONE ]; then
  if $SSH "test -f /workspace/feats/teach_kd7L/DONE" 2>/dev/null; then
    rm -rf /d/avitoTech/feats/teach_kd7L.part && mkdir -p /d/avitoTech/feats/teach_kd7L.part
    $SSH "tar -C /workspace/feats/teach_kd7L -cf - ." | tar -xf - -C /d/avitoTech/feats/teach_kd7L.part \
      && [ -f /d/avitoTech/feats/teach_kd7L.part/DONE ] && mv /d/avitoTech/feats/teach_kd7L.part /d/avitoTech/feats/teach_kd7L \
      && echo "[$(stamp)] teacher downloaded: $(ls /d/avitoTech/feats/teach_kd7L | wc -l) files" || echo "[$(stamp)] teacher download FAILED"
  else
    echo "[$(stamp)] teacher not ready on C"
  fi
fi
