#!/usr/bin/env python3
"""Парные разницы NDCG по лентам на val2 (eval_val2.py) и, для сравнения, на дальнем val.
Спецификация модели: имя запуска или бленд a+b+c (сумма z-score в ленте). Аргументы — пары «X:Y» (разница X − Y).
  python paired_v2.py far_pjit12:far_ptc12 far_ptc12+far_hn_e3:far_hn_e3"""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ndcg_per_feed  # noqa: E402

RUNS = Path(r"D:\avitoTech\competition\runs")
V2 = Path(r"D:\avitoTech\val2")
cache = {}


def load(run, fname):
    k = (run, fname)
    if k not in cache:
        t = pq.read_table(RUNS / run / fname, columns=["feed_id", "item_id", "target", "score"])
        f, it = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()
        o = np.lexsort((it, f))
        f, y, s = f[o], t.column("target").to_numpy()[o], t.column("score").to_numpy().astype(np.float64)[o]
        start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
        ln = np.diff(np.r_[start, len(f)])
        g = np.repeat(np.arange(len(start)), ln)
        mu = np.bincount(g, s) / ln
        sd = np.sqrt(np.bincount(g, (s - mu[g]) ** 2) / ln)
        cache[k] = (f, y, (s - mu[g]) / (sd[g] + 1e-9), it[o])
    return cache[k]


def nd(spec, fname):
    parts_ = spec.split("+")
    f, y, z, it = load(parts_[0], fname)
    s = z.copy()
    for r in parts_[1:]:
        f2, _, z2, it2 = load(r, fname)
        assert len(f2) == len(f) and (f2 == f).all() and (it2 == it).all(), (spec, r)
        s += z2
    return ndcg_per_feed(f, s, y)


def groups_v2(f):
    m = np.load(V2 / "meta.npz")
    o = np.argsort(m["feed_id"])
    j = o[np.searchsorted(m["feed_id"][o], f)]
    q, day = m["q"][j], m["day"][j]
    return [("все", np.ones(len(f), bool)), ("q>0.9", q > 0.9), ("q 0.5–0.9", q <= 0.9)] + [(f"д{d}", day == d) for d in np.unique(day)]


def groups_val(f):
    import pyarrow as pa
    from common import parts
    t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "timestamp"]) for p in parts(r"D:\avitoTech\competition\competition", "val")])
    fd, d = t.column("feed_id").to_numpy(), (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
    o = np.argsort(fd)
    dd = d[o][np.searchsorted(fd[o], f)]
    return [("все", np.ones(len(f), bool)), ("д16", dd == 16), ("д18", dd == 18)]


for arg in sys.argv[1:]:
    a, b = arg.split(":")
    print(f"{a} − {b}")
    for nm, fname, grp in (("val2", "val2_pred.parquet", groups_v2), ("val ", "val_pred.parquet", groups_val)):
        try:
            fa, da = nd(a, fname)
            fb, db = nd(b, fname)
        except FileNotFoundError as e:
            print(f"  {nm}: нет файла {e.filename}")
            continue
        assert (fa == fb).all()
        d = da - db
        print(f"  {nm}: " + "; ".join(f"{g} {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(m.sum()):.4f}" for g, m in grp(fa)) +
              f"   (уровни {da.mean():.4f} / {db.mean():.4f})", flush=True)
