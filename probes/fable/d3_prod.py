# Насколько голова ранкера воспроизводит порядок боевого ранкера на НЕ виденных лентах (val2, дни 11-13) - по корзинам q.
import argparse, os, sys, glob
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, r"D:\avitoTech\competition")
import pyarrow.parquet as pq
import nn_rank as n
from common import parts
import torch
torch.set_num_threads(4)
import ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
V2 = Path(r"D:\avitoTech\val2")
OUT = Path(r"D:\avitoTech\tmp\fable\cache")
run = Path(r"D:\avitoTech\competition\runs") / sys.argv[1]
nfiles = int(sys.argv[2]) if len(sys.argv) > 2 else 16
cfg, sd, info = n.load_ckpt(run, "best")
model = n.build_model(cfg)
model.load_state_dict(sd)
n.need_pop(cfg, r"D:\avitoTech\competition\competition", ["train"])
n.COVIS_DIR = V2 / "covis_nn"
n.COVIS_PAIR_DIR = V2 / "covis_pair"
E = n.load_embeddings(V2, "train", True)
args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
files = parts(V2, "train")[:nfiles]
p = n.predict_split(model, files, E, args, torch.device("cpu"))
# pos из файлов
fid, iid, pos = [], [], []
for f in files:
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos"]).to_pydict()
    for a, b, c in zip(t["feed_id"], t["item_id"], t["pos"]):
        fid.append(np.full(len(b), a, np.int64)); iid.append(np.asarray(b, np.int64)); pos.append(np.asarray(c, np.float64))
fid, iid, pos = np.concatenate(fid), np.concatenate(iid), np.concatenate(pos)
o1 = np.lexsort((iid, fid)); o2 = np.lexsort((p["item_id"], p["feed_id"]))
assert len(o1) == len(o2) and (fid[o1] == p["feed_id"][o2]).all() and (iid[o1] == p["item_id"][o2]).all()
f, ps, pr, sc, y = fid[o1], pos[o1], p["prod"][o2].astype(np.float64), p["score"][o2].astype(np.float64), p["target"][o2]
start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; end = np.r_[start[1:], len(f)]
res = np.zeros((len(start), 8))
for i, (a, b) in enumerate(zip(start, end)):
    k = b - a
    rank = ps[a:b].argsort().argsort().astype(np.float64)
    out = [k]
    for tau in (3.0, 10.0):
        tg = np.exp(-rank / tau); tg /= tg.sum()
        lp = pr[a:b] - pr[a:b].max(); lp = lp - np.log(np.exp(lp).sum())
        out.append(-(tg * lp).sum() + (tg * np.log(tg)).sum())      # KL(цель || голова)
    rp = (-pr[a:b]).argsort().argsort().astype(np.float64)
    out.append(np.corrcoef(rank, rp)[0, 1] if k > 2 else 0.0)        # Спирмен порядка головы и ранкера
    out.append(float(rank[pr[a:b].argmax()] == 0))                   # первый товар ранкера угадан
    out.append(float(rank[pr[a:b].argmax()] < 3))
    rs = (-sc[a:b]).argsort().argsort().astype(np.float64)
    out.append(np.corrcoef(rank, rs)[0, 1] if k > 2 else 0.0)        # Спирмен rel и ранкера
    out.append(0.0)
    res[i] = out
np.savez(OUT / ("d3_%s.npz" % run.name), feed_id=f[start], res=res)
m = np.load(V2 / "meta.npz"); o = np.argsort(m["feed_id"]); j = o[np.searchsorted(m["feed_id"][o], f[start])]
q = m["q"][j]
print(run.name, info, "лент", len(start), flush=True)
for lo, hi in [(0.5, 0.6), (0.6, 0.75), (0.75, 0.9), (0.9, 1.01)]:
    s = (q >= lo) & (q < hi) & (res[:, 0] >= 10)
    r = res[s]
    print("  q %.2f-%.2f n=%5d  KL(tau3) %.4f  KL(tau10) %.4f  Спирмен(голова) %.4f  топ-1 %.4f  топ-3 %.4f  Спирмен(rel) %.4f" % (
        lo, hi, s.sum(), r[:, 1].mean(), r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean(), r[:, 5].mean(), r[:, 6].mean()), flush=True)
