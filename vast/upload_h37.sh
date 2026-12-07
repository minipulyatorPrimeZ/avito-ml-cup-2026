#!/bin/bash
# usage (home, Git Bash): bash /d/avitoTech/competition/vast/upload_h37.sh   — code (repo_new), ready teacher teach_hz7L, features; then start go.sh H37 on the box
# order: code -> go.sh in background (box downloads competition data itself) -> teacher -> features -> verify (marker feats_ok lets go.sh continue)
source /d/avitoTech/competition/vast/home_conn.sh
LOG=/d/avitoTech/tmp/vast_upload.log
stamp() { date '+%d.%m %H:%M:%S'; }
V=/d/avitoTech/competition/vast
ls /d/avitoTech/feats/train/*.parquet | xargs -n1 basename > $V/exclude_list.txt
$SSH "mkdir -p /workspace/competition /workspace/feats /workspace/code/logs /workspace/code/runs" || exit 1
tar -C /d/avitoTech/repo_new -cf - nn_rank.py common.py 27_teacher.py | $SSH "tar -xf - -C /workspace/code" || exit 1
tar -C $V -cf - --exclude='host*.txt' . | $SSH "tar -xf - -C /workspace/code && sed -i 's/\r$//' /workspace/code/*.sh /workspace/code/*.py /workspace/code/jobs*.txt /workspace/code/exclude_list.txt /workspace/code/manifest_hash.txt && chmod +x /workspace/code/*.sh" || exit 1
echo "[$(stamp)] H37 code OK" | tee -a $LOG
$SSH "cd /workspace/code && (pgrep -f 'go.sh H37' > /dev/null || (nohup setsid bash go.sh H37 > logs/go.log 2>&1 < /dev/null &)); sleep 1; cat logs/go.log"
t0=$(date +%s)
( tar -C /d/avitoTech/feats -cf - teach_hz7L | $SSH "tar -xf - -C /workspace/feats" && echo "[$(stamp)] teacher OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] teacher FAILED" | tee -a $LOG ) &
( tar -C /d/avitoTech/feats -cf - istats.npz covis_nn covis_pair | $SSH "tar -xf - -C /workspace/feats" && echo "[$(stamp)] istats+covis OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] istats+covis FAILED" | tee -a $LOG ) &
( tar -C /d/avitoTech/feats -cf - lead_rnd | $SSH "tar -xf - -C /workspace/feats" && echo "[$(stamp)] lead_rnd OK $(( $(date +%s) - t0 ))s" | tee -a $LOG || echo "[$(stamp)] lead_rnd FAILED" | tee -a $LOG ) &
wait
CNT='find istats.npz covis_nn covis_pair lead_rnd teach_hz7L -type f -printf "%s\n" | awk "{n++; s+=\$1} END {printf \"%d %.0f\", n, s}"'
loc=$(cd /d/avitoTech/feats && eval "$CNT"); rem=$($SSH "cd /workspace/feats && $CNT")
echo "[$(stamp)] feats files/bytes home: $loc   box: $rem" | tee -a $LOG
if [ "$loc" = "$rem" ]; then echo "FEATS VERIFY OK" | tee -a $LOG; $SSH "touch /workspace/code/logs/feats_ok"; else echo "FEATS VERIFY MISMATCH" | tee -a $LOG; fi
