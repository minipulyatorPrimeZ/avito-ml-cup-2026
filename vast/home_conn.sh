#!/bin/bash
# sourced by home-side scripts (Git Bash): host and port of the box from vast/host.txt ("HOST PORT")
HF=${VAST_HOST_FILE:-/d/avitoTech/competition/vast/host.txt}
[ -f "$HF" ] || { echo "no $HF (write: HOST PORT)"; exit 1; }
read -r VH VP < "$HF"
KEY="$HOME/.ssh/vast_ed25519"
SSH="ssh -i $KEY -p $VP -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=10 -o Compression=yes root@$VH"
