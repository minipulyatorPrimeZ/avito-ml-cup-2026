"""Post-hoc поверх сети: s' = z(s) + sum_j b_j * z(x_j) по признакам прошлых показов (только ленты с прошлым).
Коэффициенты — координатным поиском на одной половине пользователей val, проверка на другой. Слабая проверка (сеть внутри может взять больше),
но показывает знак условного эффекта: при данной оценке сети товары, похожие на пролистанные, кликают реже или чаще."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

DATA = Path(r"D:\avitoTech\competition\competition")
PD = Path(r"D:\avitoTech\feats\past_nn")
RUNS = Path(r"D:\avitoTech\competition\runs")
FE = [4, 5, 6, 7, 8, 9]
NAMES = {4: "sk_max", 5: "sk_top3", 6: "sk_n90", 7: "cl_max", 8: "cat_exp", 9: "cat_clk"}


def ndcg1(s, y):
    o = np.lexsort((y, -s))
    k = int(y.sum())
    if k == 0:
        return 1.0
    r = np.empty(len(s), np.int64)
    r[o] = np.arange(len(s))
    return float((y / np.log2(r + 2)).sum() / (1 / np.log2(np.arange(k) + 2)).sum())


def zs(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-6 else np.zeros_like(x)


for run, key in (("far_tau3w1", "2"), ("nn_pair12_s36", "3"), ("nn_cv_e12s3", "3")):
    p = pq.read_table(RUNS / run / "val_pred.parquet").to_pandas()
    sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))
    feeds = []
    for f in parts(DATA, "val"):
        t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target"])
        it = t.column("item_id").combine_chunks()
        off, iv = it.offsets.to_numpy(), it.values.to_numpy()
        yv = t.column("target").combine_chunks().values.to_numpy()
        zz = np.load(PD / "val" / (f.name + ".npz"))
        X = np.zeros((len(iv), 12), np.float32)
        X[zz["idx" + key]] = zz["x" + key]
        for r, (fid, u, ts) in enumerate(zip(t.column("feed_id").to_numpy(), t.column("user_id").to_numpy(), t.column("timestamp").to_numpy())):
            a, b = off[r], off[r + 1]
            if X[a, 0] == 0:
                continue
            s = np.array([sc[(int(fid), int(x))] for x in iv[a:b]])
            Z = np.stack([zs(X[a:b, j].astype(np.float64)) for j in FE], 1)
            half = int(((int(u) * 2654435761) % 2 ** 32) >> 7) & 1
            day = int((int(ts) + 3 * 3600) // 86400 - 20702)
            feeds.append((zs(s), Z, yv[a:b].astype(np.float64), half, day))
    print(f"\n== {run} (окно {key}): лент с прошлым {len(feeds):,}", flush=True)

    def score(fl, b):
        return np.array([ndcg1(s + Z @ b, y) for s, Z, y, _, _ in fl])

    for j in range(len(FE)):
        res = []
        for v in (-0.2, -0.1, -0.05, 0.05, 0.1):
            b = np.zeros(len(FE))
            b[j] = v
            res.append(f"{v:+.2f}: {(score(feeds, b) - score(feeds, np.zeros(len(FE)))).mean():+.4f}")
        print(f"  {NAMES[FE[j]]}: " + ", ".join(res), flush=True)
    base = score(feeds, np.zeros(len(FE)))
    hv = np.array([h for *_, h, _ in feeds])
    dv = np.array([d for *_, d in feeds])
    for h in (0, 1):
        fit = [f for f, hh in zip(feeds, hv) if hh != h]
        b = np.zeros(len(FE))
        cur = score(fit, b).mean()
        for _ in range(2):
            for j in range(len(FE)):
                for step in (-0.1, -0.05, -0.02, 0.02, 0.05, 0.1):
                    bb = b.copy()
                    bb[j] += step
                    v = score(fit, bb).mean()
                    if v > cur + 1e-5:
                        cur, b = v, bb
        test = [f for f, hh in zip(feeds, hv) if hh == h]
        d = score(test, b) - base[hv == h]
        dd = dv[hv == h]
        print(f"  половина {h}: b = {np.round(b, 2).tolist()}; прирост на лентах с прошлым {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} "
              f"(д16 {d[dd == 16].mean():+.4f}, д18 {d[dd == 18].mean():+.4f}); в пересчёте на все ленты val {d.sum() / 14423 * 2:+.4f}", flush=True)
