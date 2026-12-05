# -*- coding: utf-8 -*-
"""22.11 режим поиска, дорожка 1: разбор ошибок ансамбля eq_L8b на val по отдельным лентам.
Выход:
  D:\\avitoTech\\tmp\\cases_pos.parquet — строка на позитив (и на топ-1 ансамбля той же ленты, role = pos / top): ранг, категория, история, сходства;
  D:\\avitoTech\\tmp\\cases_read.txt — 40 провалов (позитив ниже 30-го места) и 12 удач для контраста, компактно.
    python3.10 cases_dump.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path(r"D:\avitoTech\competition\competition")
OUT = Path(r"D:\avitoTech\tmp")
rng = np.random.default_rng(7)

meta = json.loads((DATA / "val" / "item_embeddings" / "data.meta").read_text())
E = np.fromfile(DATA / "val" / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"])).astype(np.float32)
E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)

ens = pd.read_parquet(OUT / "ens_L8b_val.parquet")
ens_key = ens.feed_id.values.astype(np.int64) * (1 << 32) + ens.item_id.values.astype(np.int64)
o = np.argsort(ens_key, kind="stable")
ens_key, ens_sc = ens_key[o], ens.score.values[o]


def L(col):
    a = col.combine_chunks()
    return a.offsets.to_numpy(), a.flatten().to_numpy()


rows = []
texts_fail, texts_ok = [], []
for f in sorted(glob.glob(str(DATA / "val" / "impressions" / "*.parquet"))):
    t = pq.read_table(f)
    cv = np.load(Path(r"D:\avitoTech\feats\covis_nn\val") / (Path(f).name + ".npz"))["x3"]
    fid = t.column("feed_id").to_numpy(); uid = t.column("user_id").to_numpy(); ts = t.column("timestamp").to_numpy()
    co, ci = L(t.column("item_id")); _, ce = L(t.column("item_id__embedding_idx")); _, cc = L(t.column("category_id"))
    _, tg = L(t.column("target"))
    F = np.stack([L(t.column(f"f{k}"))[1] for k in range(1, 6)], 1)
    ho, hi = L(t.column("history__item_id")); _, he = L(t.column("history__item_id__embedding_idx"))
    _, hc = L(t.column("history__category_id")); _, het = L(t.column("history__event_type")); _, hes = L(t.column("history__event_source"))
    ue = np.stack(t.column("user_embedding").to_numpy(zero_copy_only=False)).astype(np.float32)
    ue /= np.maximum(np.linalg.norm(ue, axis=1, keepdims=True), 1e-6)
    for i in range(t.num_rows):
        a0, a1 = co[i], co[i + 1]; b0, b1 = ho[i], min(ho[i + 1], ho[i] + 256)
        n = a1 - a0
        key = np.int64(fid[i]) * (1 << 32) + ci[a0:a1].astype(np.int64)
        j = np.searchsorted(ens_key, key); assert np.array_equal(ens_key[j], key)
        s = ens_sc[j]
        y = tg[a0:a1] > 0
        cat = cc[a0:a1]
        rank = np.array([(s > x).sum() for x in s])                       # 0 = верх
        # категория: ранг категории по максимуму скора, ранг внутри категории
        cats, inv = np.unique(cat, return_inverse=True)
        cmax = np.full(len(cats), -1e9); np.maximum.at(cmax, inv, s)
        crank = np.array([(cmax > cmax[inv[k]]).sum() for k in range(n)])
        wrank = np.array([((inv == inv[k]) & (s > s[k])).sum() for k in range(n)])
        ncat = np.bincount(inv)[inv]
        hcat = hc[b0:b1]; hev = het[b0:b1]; hsr = hes[b0:b1]; hemb = he[b0:b1]
        okh = hemb >= 0
        H = E[hemb[okh]] if okh.any() else np.zeros((0, E.shape[1]), np.float32)
        hpos = np.nonzero(okh)[0]
        cemb = ce[a0:a1]
        C = E[np.maximum(cemb, 0)] * (cemb >= 0)[:, None]
        S = C @ H.T if len(H) else np.zeros((n, 0), np.float32)
        smax = S.max(1) if S.shape[1] else np.zeros(n)
        sarg = hpos[S.argmax(1)] if S.shape[1] else np.full(n, -1)
        s10 = S[:, hpos < 10].max(1) if (hpos < 10).any() else np.zeros(n)
        cu = C @ ue[i]
        top = int(np.argmax(s))
        for k in list(np.nonzero(y)[0]) + [top]:
            role = "pos" if y[k] else "top"
            if role == "top" and y[k]:
                continue
            first_cat = np.nonzero(hcat == cat[k])[0]
            rows.append(dict(feed_id=int(fid[i]), user_id=int(uid[i]), day=int((ts[i] + 3 * 3600) // 86400 - 20702), n=n, npos=int(y.sum()),
                             hlen=b1 - b0, hclick=int(((hev == 1) & (hsr == 1)).sum()), role=role, rank=int(rank[k]), rank_pct=rank[k] / n,
                             cat=int(cat[k]), ncat=int(ncat[k]), ncats=len(cats), crank=int(crank[k]), wrank=int(wrank[k]),
                             cat_in_hist=int((hcat == cat[k]).sum()), cat_first=int(first_cat[0]) if len(first_cat) else -1,
                             top_cat_same=int(cat[k] == cat[top]),
                             f1=F[a0 + k, 0], f2=F[a0 + k, 1], f3=F[a0 + k, 2], f4=F[a0 + k, 3], f5=F[a0 + k, 4],
                             cold=int(cv[a0 + k, 2] == 0), cv256=float(cv[a0 + k, 1]),
                             smax=float(smax[k]), sarg=int(sarg[k]), s10=float(s10[k]),
                             sarg_et=int(hev[sarg[k]]) if sarg[k] >= 0 else -1, sarg_src=int(hsr[sarg[k]]) if sarg[k] >= 0 else -1,
                             cu=float(cu[k]), smax_rank=int((smax > smax[k]).sum()), cu_rank=int((cu > cu[k]).sum()), z=float(s[k])))
        if y.any() and n >= 40:
            pr = rank[y].min()
            want_fail = pr >= 30 and len(texts_fail) < 400
            want_ok = pr == 0 and len(texts_ok) < 120
            if want_fail or want_ok:
                lines = [f"=== feed {fid[i]} user {uid[i]} день {int((ts[i] + 3 * 3600) // 86400 - 20702)} | кандидатов {n}, категорий {len(cats)}, позитивов {int(y.sum())} | "
                         f"история {b1 - b0} событий, кликов из ленты {int(((hev == 1) & (hsr == 1)).sum())}"]
                ev = " ".join(f"{hcat[q]}:{hev[q]}/{hsr[q]}" for q in range(min(20, b1 - b0)))
                lines.append(f"  история (новые первыми, кат:тип/источник): {ev}")
                vc = pd.Series(hcat).value_counts().head(6)
                lines.append("  частые категории истории: " + ", ".join(f"{c}×{v}" for c, v in vc.items()))
                fc = pd.Series(cat).value_counts().head(6)
                lines.append("  категории ленты: " + ", ".join(f"{c}×{v}" for c, v in fc.items()))
                order = list(np.argsort(-s)[:5]) + [k for k in np.nonzero(y)[0] if rank[k] >= 5]
                for k in order:
                    tag = "КЛИК" if y[k] else "    "
                    fc_ = np.nonzero(hcat == cat[k])[0]
                    lines.append(f"  {tag} место {rank[k]:3d} кат {cat[k]:5d} (в ленте {ncat[k]:2d}, место кат {crank[k]:2d}, в кат {wrank[k]:2d}; в истории {int((hcat == cat[k]).sum()):3d}, "
                                 f"впервые {fc_[0] if len(fc_) else -1:3d}) f={np.round(F[a0 + k], 2).tolist()} cold={int(cv[a0 + k, 2] == 0)} cv={cv[a0 + k, 1]:.2f} "
                                 f"cos max {smax[k]:.2f} (соб. {sarg[k]} {hcat[sarg[k]] if sarg[k] >= 0 else -1}:{hev[sarg[k]] if sarg[k] >= 0 else -1}/{hsr[sarg[k]] if sarg[k] >= 0 else -1}) "
                                 f"cos10 {s10[k]:.2f} cos_u {cu[k]:.2f} z {s[k]:+.2f}")
                (texts_fail if want_fail else texts_ok).append("\n".join(lines))
    print(Path(f).name[:10], len(rows), flush=True)

df = pd.DataFrame(rows)
df.to_parquet(OUT / "cases_pos.parquet", index=False)
sel_f = rng.choice(len(texts_fail), min(40, len(texts_fail)), replace=False)
sel_o = rng.choice(len(texts_ok), min(12, len(texts_ok)), replace=False)
with open(OUT / "cases_read.txt", "w", encoding="utf-8") as fh:
    fh.write("ПРОВАЛЫ (лучший позитив ниже 30-го места)\n\n" + "\n\n".join(texts_fail[q] for q in sel_f))
    fh.write("\n\n\nУДАЧИ (позитив на 1-м месте)\n\n" + "\n\n".join(texts_ok[q] for q in sel_o))
print("ok", len(df), len(texts_fail), len(texts_ok))
