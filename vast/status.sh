#!/bin/bash
# usage: status.sh — last progress line of every job, GPU and RAM
cd /workspace/code || exit 1
date '+%d.%m %H:%M:%S'
for f in logs/*.log; do
  n=$(basename "$f" .log)
  d=""; [ -f "runs/$n/DONE" ] && d=" [DONE]"
  printf '%-28s %s%s\n' "$n" "$(grep -a -E 'it/s|DONE|Error|error|Traceback|OOM' "$f" | tail -1 | cut -c1-150)" "$d"
done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
grep -E "MemTotal|MemAvailable" /proc/meminfo
df -h /workspace | tail -1
