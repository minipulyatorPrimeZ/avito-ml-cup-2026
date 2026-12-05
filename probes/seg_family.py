"""Где трансформеры добавляют к pair-сетям: вклад (eq_v5 − eq_pair4) по сегментам на val и на случайных лентах не виденного train.
Если внутри одинаковых сегментов вклад одинаков, а различается только состав — расхождение val / train объясняется сдвигом распределения."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
DATA = r"D:\avitoTech\competition\competition"
MIX = ["nn_cv_e12", "nn_cv_e16", "nn_pair24_e12", "nn_pair12_e12"]
PAIR = ["nn_pair24_e12", "nn_pair24_s34", "nn_pair12_e12", "nn_pair12_s33"]


def zblend(tabs, runs):
    f, it, y = tabs[runs[0]][:3]
    s = sum(tabs[r][3] for r in runs)
    return ndcg_per_feed(f, s, y)


def load(r, kind):
    if kind == "val":
        t = pq.read_table(R / r / "val_pred.parquet", columns=["feed_id", "item_id", "target", "score"])
    else:
        t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "score"]) for p in sorted((R / r / "oof_train").glob("*.parquet"))])
    f, it = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()
    o = np.lexsort((it, f))
    f, it, s = f[o], it[o], t.column("score").to_numpy().astype(np.float64)[o]
    y = t.column("target").to_numpy()[o] if "target" in t.column_names else None
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ln = np.diff(np.r_[st, len(f)])
    g = np.repeat(np.arange(len(st)), ln)
    mu = np.bincount(g, s) / ln
    sd = np.sqrt(np.bincount(g, (s - mu[g]) ** 2) / ln)
    return f, it, y, (s - mu[g]) / (sd[g] + 1e-9)


def feed_meta(files):
    t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "user_id", "timestamp", "item_id", "history__item_id"]) for p in files])
    return dict(feed=t.column("feed_id").to_numpy(), user=t.column("user_id").to_numpy(),
                m=t.column("item_id").combine_chunks().value_lengths().to_numpy(),
                h=t.column("history__item_id").combine_chunks().value_lengths().to_numpy(),
                day=(t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702)


# пользователи train (для «был ли в train»)
tr_users = set()
for p in parts(DATA, "train")[::4]:
    tr_users.update(pq.read_table(p, columns=["user_id"]).column(0).to_numpy().tolist())
print(f"пользователей в 1/4 файлов train: {len(tr_users):,}", flush=True)

out = {}
for kind in ("val", "train"):
    tabs = {r: load(r, kind) for r in sorted(set(MIX + PAIR))}
    if kind == "train":
        F = Path(r"D:\avitoTech\feats\train")
        tt = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "target"]) for p in sorted(F.glob("*.parquet"))])
        f0, i0, y0 = tt.column("feed_id").to_numpy(), tt.column("item_id").to_numpy(), tt.column("target").to_numpy()
        o = np.lexsort((i0, f0))
        for r in tabs:
            f, it, _, z = tabs[r]
            assert (f == f0[o]).all() and (it == i0[o]).all()
            tabs[r] = (f, it, y0[o], z)
        meta = feed_meta(sorted(p for p in parts(DATA, "train") if p.name in {q.name for q in F.glob("*.parquet")}))
    else:
        meta = feed_meta(parts(DATA, "val"))
    fa, na = zblend(tabs, MIX)
    fb, nb = zblend(tabs, PAIR)
    assert (fa == fb).all()
    om = np.argsort(meta["feed"])
    j = om[np.searchsorted(meta["feed"][om], fa)]
    seg = dict(m=meta["m"][j], h=meta["h"][j], day=meta["day"][j], user=meta["user"][j])
    if kind == "train":
        z = np.load(r"D:\avitoTech\feats\rnd.npz")
        q = z["q"][np.searchsorted(z["feed_id"], fa)]
        keep = q >= 0.5
    else:
        keep = np.ones(len(fa), bool)
    d = (na - nb)[keep]
    S = {k: v[keep] for k, v in seg.items()}
    S["intr"] = np.array([u in tr_users for u in S["user"].tolist()])
    out[kind] = (d, S)
    print(f"\n== {kind}: лент {keep.sum():,}; вклад трансформеров (смесь − только pair) {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}", flush=True)


def show(name, edges, key):
    print(f"\n{name}:   {'сегмент':>12s} | {'val: доля  вклад':>24s} | {'train-случ.: доля  вклад':>28s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = f"   [{lo:>4},{hi:>4})"
        for kind in ("val", "train"):
            d, S = out[kind]
            m = (S[key] >= lo) & (S[key] < hi)
            row += f" | {m.mean():6.3f}  {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(max(m.sum(), 1)):.4f}" if m.sum() > 30 else " |   —"
        print(row, flush=True)


show("длина ленты", [0, 30, 60, 100, 150, 400], "m")
show("длина истории", [0, 50, 150, 255, 257], "h")
for kind in ("val", "train"):
    d, S = out[kind]
    for v in (True, False):
        m = S["intr"] == v
        print(f"{kind}: пользователь {'есть' if v else 'нет'} в train (1/4 файлов): доля {m.mean():.3f}, вклад {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(max(m.sum(), 1)):.4f}")
# перевзвешивание train-случайных под состав val по (длина ленты × длина истории)
d_t, S_t = out["train"]
d_v, S_v = out["val"]
be_m, be_h = [0, 30, 60, 100, 150, 400], [0, 50, 150, 255, 257]
cv_ = np.digitize(S_v["m"], be_m) * 10 + np.digitize(S_v["h"], be_h)
ct_ = np.digitize(S_t["m"], be_m) * 10 + np.digitize(S_t["h"], be_h)
w = np.zeros(len(d_t))
for c in np.unique(ct_):
    pv, pt = (cv_ == c).mean(), (ct_ == c).mean()
    w[ct_ == c] = pv / pt if pt > 0 else 0
print(f"\ntrain-случайные, перевзвешенные под состав val (лента × история): вклад {np.sum(w * d_t) / w.sum():+.4f} (без веса {d_t.mean():+.4f}; на val {d_v.mean():+.4f})")
