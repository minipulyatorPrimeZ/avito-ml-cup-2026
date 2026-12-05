# -*- coding: utf-8 -*-
"""02.12, проверка теории п. 5: сходство кандидата с историей по ОСТАТКАМ категории против сырого косинуса.
Теория: ê = μ_c + r; внутри категории сырой cos(ê_i, ê_h) ≈ const + <μ, r_i> + <r_i, r_h>; <μ, r_i> — «типичность» (одинакова для всех),
<r_i, r_h> — личное совпадение. Если ‖μ‖ > ‖r‖, сырой cos внутри категории ранжирует по типичности.
Меры на val: (0) посылка — ‖μ_c‖ и ‖r‖, доля типичности в разбросе сырого max cos; (1) AUC внутри категории клика (позитив против
некликнутых той же категории в ленте) у max / mean cos к событиям истории той же категории: сырой, центрированный, выбеленный;
(2) то же у eq_hz7 и у eq_hz7 + b·признак (b по одному дню, мера на другом) — есть ли это уже в ансамбле."""
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D = Path(r"D:/avitoTech/competition/competition/val")
RUNS = Path(r"D:/avitoTech/competition/runs")
meta = json.loads((D / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(D / "item_embeddings" / "data.memmap", dtype=np.int8).reshape(meta["shape"]).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

rows = []
for f in sorted(glob.glob(str(D / "impressions" / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "item_id__embedding_idx", "category_id", "target",
                                  "history__item_id__embedding_idx", "history__category_id"]).to_pylist()
    rows += t
print("лент", len(rows), flush=True)

# категория каждого индекса эмбеддинга (по кандидатам и истории val) и средние категорий
ci = np.concatenate([np.r_[r["item_id__embedding_idx"], r["history__item_id__embedding_idx"]] for r in rows]).astype(np.int64)
cc = np.concatenate([np.r_[r["category_id"], r["history__category_id"]] for r in rows]).astype(np.int64)
ok = ci >= 0
u, first = np.unique(ci[ok], return_index=True)
cat_of = cc[ok][first]
C = cat_of.max() + 1
mu = np.zeros((C, 128), np.float32); cnt = np.bincount(cat_of, minlength=C)
np.add.at(mu, cat_of, E[u]); mu /= np.maximum(cnt, 1)[:, None]
R = E[u] - mu[cat_of]
rn = np.linalg.norm(R, axis=1)
big = np.argsort(-cnt)[:10]
print("посылка: ‖μ_c‖ и средняя ‖r‖ в 10 крупнейших категориях:",
      [(int(c), round(float(np.linalg.norm(mu[c])), 3), round(float(rn[cat_of == c].mean()), 3)) for c in big])
# выбеливание остатков внутри категории (с усадкой)
W = np.zeros((C, 128, 128), np.float32)
for c in range(C):
    m = cat_of == c
    if m.sum() < 300:
        W[c] = np.eye(128); continue
    S = np.cov(R[m].T); lam = np.trace(S) / 128
    w, V = np.linalg.eigh(S + 0.1 * lam * np.eye(128))
    W[c] = (V / np.sqrt(w)) @ V.T
# заранее: нормированные сырые / центрированные / выбеленные векторы всех индексов u
VR = E[u]
VC = R / (rn[:, None] + 1e-9)
VW = np.zeros_like(R)
for c in range(C):
    m = cat_of == c
    if m.any():
        VW[m] = R[m] @ W[c].T
VW /= np.linalg.norm(VW, axis=1, keepdims=True) + 1e-9
TAB = {"raw": VR, "cen": VC, "white": VW}


def vecs(idx, cats, mode):
    idx = np.asarray(idx, np.int64)
    out = np.zeros((len(idx), 128), np.float32); m = idx >= 0
    out[m] = TAB[mode][np.searchsorted(u, idx[m])]
    return out, m


feat = {k: [] for k in ("raw_max", "cen_max", "white_max", "raw_mean", "cen_mean", "typ")}
meta_rows = []
for r in rows:
    c = np.asarray(r["category_id"], np.int64); hc = np.asarray(r["history__category_id"], np.int64)
    for mode in ("raw", "cen", "white"):
        cv, cm = vecs(r["item_id__embedding_idx"], c, {"raw": "raw", "cen": "cen", "white": "white"}[mode])
        hv, hm = vecs(r["history__item_id__embedding_idx"], hc, {"raw": "raw", "cen": "cen", "white": "white"}[mode])
        S = cv @ hv.T
        same = (c[:, None] == hc[None, :]) & cm[:, None] & hm[None, :]
        Sm = np.where(same, S, -np.inf)
        mx = Sm.max(1) if len(hc) else np.full(len(c), -np.inf)
        mx = np.where(np.isfinite(mx), mx, -2.0)
        feat[mode + "_max"].append(mx)
        if mode != "white":
            ssum = np.where(same, S, 0).sum(1); k = same.sum(1)
            feat[mode + "_mean"].append(np.where(k > 0, ssum / np.maximum(k, 1), -2.0))
    idx = np.asarray(r["item_id__embedding_idx"], np.int64)
    typ = np.zeros(len(idx), np.float32); m = idx >= 0
    typ[m] = np.einsum("nd,nd->n", mu[c[m]], E[idx[m]] - mu[c[m]])
    feat["typ"].append(typ)
    meta_rows.append((r["feed_id"], r["timestamp"], np.asarray(r["item_id"]), c, np.asarray(r["target"])))
print("признаки готовы", flush=True)

# скор eq_hz7 (сумма z) в порядке строк
runs = [Path(x).name for x in json.load(open(RUNS / "eq_hz7" / "blend.json"))["runs"]]
zs = None
for rn_ in runs:
    t = pq.read_table(RUNS / rn_ / "val_pred.parquet", columns=["feed_id", "item_id", "score"]).to_pandas()
    t["z"] = t.groupby("feed_id").score.transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    d = dict(zip(zip(t.feed_id.values, t.item_id.values), t.z.values))
    zz = [np.array([d[(fid, it)] for it in items]) for fid, _, items, _, _ in meta_rows]
    zs = zz if zs is None else [a + b for a, b in zip(zs, zz)]


def auc_withincat(score_list, mask_day=None):
    a, w = [], []
    for k, (fid, ts, items, c, y) in enumerate(meta_rows):
        day = (ts + 3 * 3600) // 86400 - 20702
        if mask_day is not None and day != mask_day:
            continue
        p = np.flatnonzero(y > 0)
        if len(p) == 0:
            continue
        grp = c == c[p[0]]
        yy = y[grp] > 0; s = score_list[k][grp]
        if yy.all() or not yy.any():
            continue
        sp, sn = s[yy][:, None], s[~yy][None, :]
        a.append(((sp > sn) + 0.5 * (sp == sn)).mean())
    return np.mean(a), len(a)


print("\nAUC внутри категории клика (val, все дни):")
for k in ("raw_max", "cen_max", "white_max", "raw_mean", "cen_mean", "typ"):
    print(f"  {k:10s} {auc_withincat(feat[k])[0]:.4f}")
print(f"  eq_hz7     {auc_withincat(zs)[0]:.4f}  (лент {auc_withincat(zs)[1]})")
# доля типичности в сыром max cos внутри категории
cr = []
for k, (_, _, _, c, y) in enumerate(meta_rows):
    for cat in np.unique(c):
        m = c == cat
        if m.sum() >= 5:
            a, b = feat["raw_max"][k][m], feat["typ"][k][m]
            if a.std() > 0 and b.std() > 0:
                cr.append(np.corrcoef(a, b)[0, 1])
print(f"корреляция сырого max cos с типичностью <μ, r_i> внутри (ленты, категории): медиана {np.median(cr):.3f}")


def zf(x):
    x = np.asarray(x, np.float64); return (x - x.mean()) / (x.std() + 1e-9)


print("\nпост-hoc внутри категории: eq_hz7 + b·z(признак), b по одному дню, мера на другом:")
for k in ("raw_max", "cen_max", "white_max"):
    res = []
    for fit, ev in ((16, 18), (18, 16)):
        best = max((auc_withincat([s + b * zf(v) for s, v in zip(zs, feat[k])], fit)[0], b) for b in (0, 0.1, 0.2, 0.4, 0.8))
        res.append((best[1], auc_withincat([s + best[1] * zf(v) for s, v in zip(zs, feat[k])], ev)[0] - auc_withincat(zs, ev)[0]))
    print(f"  {k:10s} b {res[0][0]}/{res[1][0]}  прирост AUC на другом дне {res[0][1]:+.4f} / {res[1][1]:+.4f}")
