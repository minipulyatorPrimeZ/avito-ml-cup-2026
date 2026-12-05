# -*- coding: utf-8 -*-
"""02.12: карта ошибок hz-ансамбля (eq_hz7) против старого (eq_L8b) на val — где hz выиграл и где осталась недостача.
Сегменты: день, тип позитива (холодный = нет в covis-индексе P3), длина ленты, длина истории, аноним, доля категории клика в ленте,
пользователь знаком по train (есть в covis? нет — по user_id в istats нельзя; берём «аноним / нет»).
Для сегмента: доля лент, NDCG hz7, NDCG L8b, разность, «недостача» = доля × (1 − NDCG hz7) — куда уходит потерянная масса метрики."""
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RUNS = Path(r"D:/avitoTech/competition/runs")
VAL = Path(r"D:/avitoTech/competition/competition/val/impressions")
CV = Path(r"D:/avitoTech/feats/covis_nn")

fid, iid, cat, ts, uid, cold, hl = [], [], [], [], [], [], []
for f in sorted(glob.glob(str(VAL / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "item_id", "category_id", "timestamp", "user_id", "history__item_id"])
    it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
    fid.append(np.repeat(t.column("feed_id").to_numpy(), ln)); iid.append(it.flatten().to_numpy())
    cat.append(t.column("category_id").combine_chunks().flatten().to_numpy())
    ts.append(np.repeat(t.column("timestamp").to_numpy(), ln)); uid.append(np.repeat(t.column("user_id").to_numpy(), ln))
    h = np.diff(t.column("history__item_id").combine_chunks().offsets.to_numpy()); hl.append(np.repeat(h, ln))
    cold.append(np.load(CV / "val" / (Path(f).name + ".npz"))["x3"][:, 2] == 0)
key = np.concatenate(fid).astype(np.int64) * (1 << 32) + np.concatenate(iid)
cat = np.concatenate(cat).astype(np.int64); ts = np.concatenate(ts).astype(np.int64); uid = np.concatenate(uid).astype(np.int64)
cold = np.concatenate(cold); hl = np.concatenate(hl)
assert len(cold) == len(key)
ok = np.argsort(key); ks = key[ok]


def members(blend):
    return [Path(r).name for r in json.load(open(RUNS / blend / "blend.json"))["runs"]]


t0 = pq.read_table(RUNS / "nn_hz_lead_e10_s86" / "val_pred.parquet").to_pandas()
k0 = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.lexsort((t0.item_id.values, t0.feed_id.values)); f = t0.feed_id.values[o]; y = t0.target.values[o].astype(np.float64)
ix = np.searchsorted(ks, k0[o]); assert np.array_equal(ks[ix], k0[o])
c = cat[ok][ix]; day = (ts[ok][ix] + 3 * 3600) // 86400 - 20702; u = uid[ok][ix]; cl = cold[ok][ix]; h = hl[ok][ix]
st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(n)), n); F = len(n)
npos = np.bincount(g, y, F)


def zsum(runs):
    s = 0.0
    for r in runs:
        t = pq.read_table(RUNS / r / "val_pred.parquet").to_pandas()
        assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, k0), r
        x = t.score.values[o].astype(np.float64); mu = np.bincount(g, x) / n; v = np.bincount(g, (x - mu[g]) ** 2) / n
        s = s + (x - mu[g]) / (np.sqrt(v[g]) + 1e-9)
    return s


def ndcg(s):
    oo = np.lexsort((-s, g))  # внутри ленты по убыванию
    r = np.empty(len(s), np.int64); r[oo] = np.arange(len(s)) - st[g[oo]]
    dcg = np.bincount(g, y / np.log2(r + 2.0), F)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max() + 1) + 2.0))]
    return np.where(npos > 0, dcg / np.maximum(cum[npos.astype(np.int64)], 1e-9), 1.0), r


A, ra = ndcg(zsum(members("eq_hz7")))
B, rb = ndcg(zsum(members("eq_L8b")))
print(f"лент {F}; NDCG hz7 {A.mean():.5f}  L8b {B.mean():.5f}  разность {A.mean() - B.mean():+.5f}")
pr = ra[y > 0]
print(f"ранг позитива hz7: медиана {np.median(pr):.0f}, топ-1 {np.mean(pr == 0):.3f}, топ-10 {np.mean(pr < 10):.3f};  L8b топ-1 {np.mean(rb[y > 0] == 0):.3f}")

fday = day[st]; anon = u[st] == 0; L = n; H = h[st]
pc = np.bincount(g, y * cl, F) / np.maximum(npos, 1)        # доля холодных среди позитивов
# доля кандидатов в категории (первого) позитива
first_pos = np.full(F, -1); pi = np.flatnonzero(y > 0); first_pos[g[pi][::-1]] = pi[::-1]
pcat = c[np.maximum(first_pos, 0)]
same = np.bincount(g, (c == pcat[g]).astype(np.float64), F) / n
ncat = np.array([len(np.unique(c[a:a + m])) for a, m in zip(st, n)])
segs = {
    "день 16": fday == 16, "день 18": fday == 18,
    "позитив знакомый": pc == 0, "позитив холодный": pc == 1, "смешанные": (pc > 0) & (pc < 1),
    "лента ≤ 20": L <= 20, "лента 21–50": (L > 20) & (L <= 50), "лента 51–100": (L > 50) & (L <= 100), "лента 101–200": (L > 100) & (L <= 200), "лента > 200": L > 200,
    "история < 32": H < 32, "история 32–127": (H >= 32) & (H < 128), "история 128–255": (H >= 128) & (H < 256), "история 256": H == 256,
    "аноним": anon, "не аноним": ~anon,
    "категория клика < 10% ленты": same < 0.1, "10–30%": (same >= 0.1) & (same < 0.3), "30–60%": (same >= 0.3) & (same < 0.6), "≥ 60%": same >= 0.6,
    "категорий в ленте 1–3": ncat <= 3, "4–10": (ncat > 3) & (ncat <= 10), "> 10": ncat > 10,
}
print(f"{'сегмент':30s} {'доля':>6s} {'hz7':>8s} {'L8b':>8s} {'разн.':>8s} {'±':>7s} {'недостача':>9s}")
for k, m in segs.items():
    d = A[m] - B[m]
    print(f"{k:30s} {m.mean():6.3f} {A[m].mean():8.4f} {B[m].mean():8.4f} {d.mean():+8.4f} {d.std() / np.sqrt(max(m.sum(), 2)):7.4f} {m.mean() * (1 - A[m].mean()):9.4f}")
