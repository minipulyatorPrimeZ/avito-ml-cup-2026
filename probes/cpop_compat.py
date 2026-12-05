"""Сопоставимость признаков периода (cpop) в train / val / test: покрытие, распределение, связь с кликом (лифт CTR по корзинам ch)."""
import sys
import numpy as np, pyarrow.parquet as pq
sys.argv = [sys.argv[0]]
sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n
from common import parts
DATA = r"D:\avitoTech\competition\competition"
n.load_cpop()
def collect(files, split):
    CH, CC, Y, D = [], [], [], []
    for f in files:
        blk = n.Block(f, None, 8, split=split)
        ids = blk.item.astype(np.int64)
        rows = np.repeat(np.arange(blk.n), blk.ncand)
        tb_ = blk.cp_tbl[rows]
        ch = np.zeros(len(ids), np.float32); cc = np.zeros(len(ids), np.float32)
        for k in np.unique(tb_):
            mk = tb_ == k
            keys, tch, tcc = n.CPOP["tables"][int(k)]
            j = np.minimum(np.searchsorted(keys, ids[mk]), len(keys) - 1); hit = keys[j] == ids[mk]
            ch[mk] = np.where(hit, tch[j], 0); cc[mk] = np.where(hit, tcc[j], 0)
        cc = np.maximum(cc - blk.cp_self[rows], 0)
        CH.append(ch); CC.append(cc); D.append(blk.day[rows])
        Y.append(blk.target if blk.target is not None else np.full(len(ids), -1, np.int8))
    return [np.concatenate(a) for a in (CH, CC, Y, D)]
res0 = None
res = {"train": collect(parts(DATA, "train")[3::64], "train"), "val": collect(parts(DATA, "val"), "val"), "test": collect(parts(DATA, "test")[::4], "test")}
for s, (ch, cc, y, d) in res.items():
    print(f"{s:5s}: строк {len(ch):,}; ch>0 {np.mean(ch > 0):.3f} (ch>=3 {np.mean(ch >= 3):.3f}); cc>0 {np.mean(cc > 0):.3f} (cc>=3 {np.mean(cc >= 3):.3f}); средн. log1p ch {np.log1p(ch).mean():.3f}, cc {np.log1p(cc).mean():.3f}")
print("\nлифт CTR (CTR корзины / CTR всех) по ch и cc:")
for s in ("train", "val"):
    ch, cc, y, d = res[s]
    if s == "train":
        m = np.ones(len(y), bool)
    else:
        m = np.ones(len(y), bool)
    base = y[m].mean()
    out = []
    for nm, x in (("ch", ch), ("cc", cc)):
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 10), (10, 1e9)):
            mm = m & (x >= lo) & (x < hi)
            if mm.sum() > 2000:
                out.append(f"{nm}[{lo},{int(hi) if hi < 1e8 else '∞'}) {mm.mean():.3f}: {y[mm].mean() / base:.2f}")
    print(f"  {s}: " + "; ".join(out))
ch, cc, y, d = res["val"]
for dd in (16, 18):
    m = d == dd; base = y[m].mean()
    print(f"  val день {dd}: ch>0 {np.mean(ch[m] > 0):.3f}, лифт ch>0 {y[m & (ch > 0)].mean() / base:.2f}, ch>=4 {y[m & (ch >= 4)].mean() / base:.2f}; cc>=4 {y[m & (cc >= 4)].mean() / base:.2f}")

# случайные ленты train: та же связь, но без влияния ранкера на позицию
print("\ntrain по типу ленты (q из feats/rnd.npz), файлы 3::32:")
z = np.load(r"D:\avitoTech\feats\rnd.npz")
tr = parts(DATA, "train")[3::32]
CH, CC, Y, Q = [], [], [], []
for f in tr:
    blk = n.Block(f, None, 8, split="train")
    ch, cc, y, d = collect([f], "train")
    q = z["q"][np.searchsorted(z["feed_id"], blk.feed_id)]
    CH.append(ch); CC.append(cc); Y.append(y); Q.append(np.repeat(q, blk.ncand))
ch, cc, y, q = [np.concatenate(a) for a in (CH, CC, Y, Q)]
for nm, m0 in (("случайные q>0.9", q > 0.9), ("ранкер q<0.05", q < 0.05)):
    base = y[m0].mean(); out = []
    for xn, x in (("ch", ch), ("cc", cc)):
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 10)):
            mm = m0 & (x >= lo) & (x < hi)
            if mm.sum() > 2000:
                out.append(f"{xn}[{lo},{hi}) {mm.sum() / m0.sum():.3f}: {y[mm].mean() / base:.2f}")
    print(f"  {nm} (строк {int(m0.sum()):,}): " + "; ".join(out))
