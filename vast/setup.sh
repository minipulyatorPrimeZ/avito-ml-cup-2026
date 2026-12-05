#!/bin/bash
# usage: setup.sh — once on the box after upload: packages, exclude dir, checks
set -e
cd /workspace/code
# same torch as at home (any vast PyTorch template works: other versions are replaced; torch >= 2.6 changes torch.load defaults)
if ! python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.5.1') else 1)" 2>/dev/null; then
  pip install --no-cache-dir -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -3
fi
pip install --no-cache-dir -q pyarrow==25.0.1 pandas==2.3.0 numpy==2.2.6 2>&1 | tail -3
python -c "import torch, numpy, pyarrow; print('torch', torch.__version__, 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__); print('GPUs', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
mkdir -p /workspace/exclude
while read -r f; do [ -n "$f" ] && touch "/workspace/exclude/$f"; done < exclude_list.txt
echo "exclude files: $(ls /workspace/exclude | wc -l) (need 32)"
echo "train parquet: $(ls /workspace/competition/train/impressions/*.parquet | wc -l) (need 512)"
for d in covis_nn covis_pair lead_rnd; do echo "$d DONE: $(ls /workspace/feats/$d/DONE 2>/dev/null || echo MISSING)"; done
ls -la /workspace/feats/istats.npz /workspace/competition/train/item_embeddings/
echo "CPU $(nproc)"; grep -E "MemTotal|MemAvailable" /proc/meminfo; df -h /workspace | tail -1
chmod +x *.sh
