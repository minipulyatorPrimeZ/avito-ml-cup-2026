#!/usr/bin/env python3
"""Вероятность того, что лента train показана в случайном порядке (09.11). В train есть рандомизированные показы без разметки.
Статистика ленты: Спирмен rho(pos, prod-голова сети) (feats/trprod, 17_train_prod.py). Смесь двух компонент внутри корзин длины ленты:
  случайная: rho ~ N(0, 1/(n-1)) (точная нулевая дисперсия Спирмена); боевой ранкер: rho ~ N(mu_n, tau_n^2 + 1/(n-1)).
Априорная доля случайных зависит от (корзина длины, span = (max pos - min pos + 1)/n): без разрывов в pos случайные чаще. Клики не используются.
Выход: D:\avitoTech\feats\rnd.npz (feed_id отсортированы, q). ~10 мин CPU.
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import parts

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

DATA = r"D:\avitoTech\competition\competition"
TP = Path(r"D:\avitoTech\feats\trprod")
RAW = Path(r"D:\avitoTech\tmp\rnd_raw.parquet")
OUT = Path(r"D:\avitoTech\feats\rnd.npz")
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def one(f):
    t = pq.read_table(f, columns=["feed_id", "item_id", "pos", "target"])
    ln = pc.list_value_length(t.column("item_id").combine_chunks()).to_numpy(zero_copy_only=False)
    a = pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), ln),
                      "item_id": pc.list_flatten(t.column("item_id").combine_chunks()).to_numpy(zero_copy_only=False),
                      "pos": pc.list_flatten(t.column("pos").combine_chunks()).to_numpy(zero_copy_only=False),
                      "y": pc.list_flatten(t.column("target").combine_chunks()).to_numpy(zero_copy_only=False)})
    a = a.merge(pq.read_table(TP / f.name, columns=["feed_id", "item_id", "prod"]).to_pandas(), on=["feed_id", "item_id"])
    g = a.groupby("feed_id", sort=False)
    a["rp"] = g.pos.rank(method="first")
    a["rq"] = g["prod"].rank(ascending=False, method="first")
    a["d2"] = (a.rp - a.rq) ** 2
    s = g.agg(n=("pos", "size"), d2=("d2", "sum"), mn=("pos", "min"), mx=("pos", "max"), k=("y", "sum"))
    s["rho"] = 1 - 6 * s.d2 / (s.n * (s.n * s.n - 1)).clip(lower=1)
    s["span"] = (s.mx - s.mn + 1) / s.n
    return s[["n", "rho", "span", "k"]].reset_index()


def main():
    if RAW.exists():
        r = pq.read_table(RAW).to_pandas()
        log("сырые статистики из кэша")
    else:
        files = parts(DATA, "train")
        res, tl = [], time.time()
        for k, f in enumerate(files):
            res.append(one(f))
            if time.time() - tl > 60:
                log(f"файл {k + 1}/{len(files)}")
                tl = time.time()
        r = pd.concat(res, ignore_index=True)
        r.to_parquet(str(RAW) + ".tmp", index=False)
        os.replace(str(RAW) + ".tmp", RAW)
    log("лент", len(r), "средняя rho", round(r.rho.mean(), 4))
    nb = np.array([2, 10, 20, 30, 40, 60, 80, 100, 130, 170, 230, 320, 100000])
    sb = np.array([0, 1.0, 1.02, 1.05, 1.1, 1.3, 1e9])
    r["nb"] = np.digitize(r.n, nb) - 1
    r["sb"] = np.searchsorted(sb, r.span.to_numpy(), side="left") - 1
    r["sb"] = r.sb.clip(0, len(sb) - 2)
    r["q"] = np.nan
    r["v0"] = 1 / (r.n - 1).clip(lower=1)
    for b, idx in r.groupby("nb").groups.items():
        s = r.loc[idx]
        rho = s.rho.to_numpy(); v0 = s.v0.to_numpy(); sbin = s.sb.to_numpy()
        pi = np.full(len(sb) - 1, 0.15)
        mu, tau2 = max(float(np.median(rho)), 0.05), 0.01
        for _ in range(60):
            v1 = tau2 + v0
            l0 = np.exp(-rho ** 2 / (2 * v0)) / np.sqrt(v0)
            l1 = np.exp(-(rho - mu) ** 2 / (2 * v1)) / np.sqrt(v1)
            q = pi[sbin] * l0 / (pi[sbin] * l0 + (1 - pi[sbin]) * l1 + 1e-300)
            for j in range(len(pi)):
                m = sbin == j
                if m.any():
                    pi[j] = np.clip(q[m].mean(), 1e-4, 1 - 1e-4)
            w = 1 - q
            mu = float((w * rho).sum() / w.sum())
            tau2 = max(float((w * ((rho - mu) ** 2 - v0)).sum() / w.sum()), 1e-5)
        r.loc[idx, "q"] = q
        lo, hi = nb[b], nb[b + 1]
        log(f"n [{lo},{hi}): лент {len(s):,}, ранкер mu {mu:.3f} sd {np.sqrt(tau2):.3f}; доля случайных по span: " + " ".join(f"{p:.3f}" for p in pi) + f"; всего {q.mean():.3f}")
    print(f"\nвсего лент {len(r):,}; сумма q {r.q.sum():,.0f} = {r.q.mean():.3f}; доля с q > 0.9: {(r.q > .9).mean():.3f}; q > 0.5: {(r.q > .5).mean():.3f}; q < 0.05: {(r.q < .05).mean():.3f}", flush=True)
    print("проверка меткой (клики в оценке q не участвуют): CTR на ленту (клики / строки) по q:", flush=True)
    r["qb"] = pd.cut(r.q, [-.01, .02, .1, .3, .6, .9, 1.0]).astype(str)
    print(r.groupby("qb").apply(lambda x: pd.Series({"лент": len(x), "длина": x.n.mean(), "кликов на ленту": x.k.mean(), "CTR": x.k.sum() / x.n.sum()})).round(4).to_string(), flush=True)
    o = np.argsort(r.feed_id.to_numpy())
    tmp = str(OUT) + ".tmp.npz"
    np.savez(tmp, feed_id=r.feed_id.to_numpy()[o], q=r.q.to_numpy(np.float32)[o])
    os.replace(tmp, OUT)
    log("готово:", OUT)


if __name__ == "__main__":
    main()
