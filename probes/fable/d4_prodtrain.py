# Насколько голова ранкера воспроизводит порядок боевого ранкера: ленты train дней 11-13 (дальняя сеть их не видела)
# против лент дней 0-8 тех же файлов (видела). python d4_prodtrain.py run1,run2 100,101,102
import argparse, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, r"D:\avitoTech\competition")
import pyarrow.parquet as pq
import nn_rank as n
from common import parts, ndcg_per_feed
import torch
torch.set_num_threads(4)
import ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
OUT = Path(r"D:\avitoTech\tmp\fable\cache")
names = sys.argv[1].split(",")
fidx = [int(x) for x in sys.argv[2].split(",")]
DATA = r"D:\avitoTech\competition\competition"
files = [parts(DATA, "train")[i] for i in fidx]
E = n.load_embeddings(DATA, "train", True)
rn = np.load(r"D:\avitoTech\feats\rnd.npz")
ro = np.argsort(rn["feed_id"])
fid, iid, pos, tsd = [], [], [], {}
for f in files:
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos", "timestamp"]).to_pydict()
    for a, b, c, ts in zip(t["feed_id"], t["item_id"], t["pos"], t["timestamp"]):
        tsd[a] = (ts + 3 * 3600) // 86400 - 20702
        fid.append(np.full(len(b), a, np.int64)); iid.append(np.asarray(b, np.int64)); pos.append(np.asarray(c, np.float64))
fid, iid, pos = np.concatenate(fid), np.concatenate(iid), np.concatenate(pos)
o1 = np.lexsort((iid, fid))
for name in names:
    run = Path(r"D:\avitoTech\competition\runs") / name
    cfg, sd, info = n.load_ckpt(run, "best")
    model = n.build_model(cfg)
    model.load_state_dict(sd)
    n.need_pop(cfg, DATA, ["train"])
    args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
    p = n.predict_split(model, files, E, args, torch.device("cpu"))
    o2 = np.lexsort((p["item_id"], p["feed_id"]))
    assert len(o1) == len(o2) and (fid[o1] == p["feed_id"][o2]).all() and (iid[o1] == p["item_id"][o2]).all()
    f, ps, pr, sc, y = fid[o1], pos[o1], p["prod"][o2].astype(np.float64), p["score"][o2].astype(np.float64), p["target"][o2]
    start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    end = np.r_[start[1:], len(f)]
    res = np.zeros((len(start), 9))
    for i, (a, b) in enumerate(zip(start, end)):
        k = b - a
        rank = ps[a:b].argsort().argsort().astype(np.float64)
        out = [k]
        lp = pr[a:b] - pr[a:b].max()
        lp = lp - np.log(np.exp(lp).sum())
        for tau in (3.0, 10.0):
            tg = np.exp(-rank / tau)
            tg /= tg.sum()
            out.append(-(tg * lp).sum() + (tg * np.log(tg)).sum())      # KL(цель || голова)
        rp = (-pr[a:b]).argsort().argsort().astype(np.float64)
        out.append(np.corrcoef(rank, rp)[0, 1] if k > 2 else 0.0)        # Спирмен порядка головы и ранкера
        out.append(float(rank[pr[a:b].argmax()] == 0))                   # первый товар ранкера угадан
        out.append(float(rank[pr[a:b].argmax()] < 3))
        rs = (-sc[a:b]).argsort().argsort().astype(np.float64)
        out.append(np.corrcoef(rank, rs)[0, 1] if k > 2 else 0.0)        # Спирмен rel и ранкера
        tg = np.exp(-rank / 3.0)
        tg /= tg.sum()
        out.append(-(tg * np.log(tg)).sum())                             # энтропия цели tau 3
        out.append(0.0)
        res[i] = out
    ff, nd = ndcg_per_feed(f, sc, y)
    assert (ff == f[start]).all()
    res[:, 8] = nd
    np.savez(OUT / ("d4_%s.npz" % run.name), feed_id=f[start], res=res)
    j = ro[np.searchsorted(rn["feed_id"][ro], f[start])]
    q = rn["q"][j]
    day = np.array([tsd[x] for x in f[start]])
    np.savez(OUT / "d4_meta.npz", feed_id=f[start], q=q, day=day)
    print(run.name, info, "лент", len(start), flush=True)
    for nm, s in [("дни 11-13, ранкер (q<0.1)", (day >= 11) & (q < 0.1)), ("дни 0-8, ранкер (видел)", (day <= 8) & (q < 0.1)),
                  ("дни 11-13, случайные (q>0.9)", (day >= 11) & (q > 0.9))]:
        s = s & (res[:, 0] >= 10)
        r = res[s]
        print("  %-30s n=%5d  KL(tau3) %.4f  KL(tau10) %.4f  H(tau3) %.3f  Спирмен(голова) %.4f  топ-1 %.4f  топ-3 %.4f  Спирмен(rel) %.4f  NDCG(rel) %.4f" % (
            nm, s.sum(), r[:, 1].mean(), r[:, 2].mean(), r[:, 7].mean(), r[:, 3].mean(), r[:, 4].mean(), r[:, 5].mean(), r[:, 6].mean(), r[:, 8].mean()), flush=True)
