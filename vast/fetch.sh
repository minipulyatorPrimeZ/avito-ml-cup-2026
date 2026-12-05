#!/bin/bash
# usage (home, Git Bash): bash /d/avitoTech/competition/vast/fetch.sh NAME [NAME ...]
# copies finished runs home without last*.pt; never overwrites an existing runs\NAME at home
source /d/avitoTech/competition/vast/home_conn.sh
for N in "$@"; do
  $SSH "cat /workspace/code/logs/$N.log" > "/d/avitoTech/competition/runs_$N.log" 2>/dev/null
  if [ -e "/d/avitoTech/competition/runs/$N" ]; then echo "exists at home, skip: $N"; continue; fi
  if ! $SSH "test -f /workspace/code/runs/$N/DONE"; then echo "not done yet: $N"; continue; fi
  $SSH "cd /workspace/code/runs && tar -cf - --exclude=last.pt --exclude=last_prev.pt $N" | tar -xf - -C /d/avitoTech/competition/runs \
    && echo "fetched $N" || echo "FETCH FAILED $N"
done
