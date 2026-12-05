"""Оракул «будущего намерения»: сколько информации о клике в ленте несут события пользователя ПОСЛЕ ленты (из истории его следующей ленты),
сверх того, что знает сеть. Не признак для test (там будущего нет) — оценка ценности сигнала как цели вспомогательной головы.
Ленты: 8 из 32 не виденных сетью файлов (OOF-скор nn_pair12_e12). Новые события = события истории следующей ленты того же пользователя,
которые новее самого свежего события текущей истории; кандидаты текущей ленты из них исключены (иначе это просто её клики).
Оценка: logit = s_net + w * признак(cos кандидата с новыми событиями), w подгоняется на половине лент, проверка на другой половине."""
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

T0 = time.time()
DATA = Path(r"D:\avitoTech\competition\competition")
RUN = Path(r"D:\avitoTech\competition\runs\nn_pair12_e12")
files = parts(str(DATA), "train")
ex = sorted(p.name for p in Path(r"D:\avitoTech\feats\train").glob("*.parquet"))
cur_files = [f for f in files if f.name in set(ex[::4])]


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


# индекс всех лент: пользователь, время, файл, строка
idx = []
for fi, f in enumerate(files):
    t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp"])
    idx.append(np.stack([t.column("user_id").to_numpy().astype(np.int64), t.column("timestamp").to_numpy().astype(np.int64),
                         np.full(t.num_rows, fi), np.arange(t.num_rows), t.column("feed_id").to_numpy().astype(np.int64)], 1))
idx = np.concatenate(idx)
idx = idx[idx[:, 0] != 0]
o = np.lexsort((idx[:, 1], idx[:, 0]))
idx = idx[o]
same = np.r_[idx[1:, 0] == idx[:-1, 0], False]
nxt = np.where(same, np.arange(1, len(idx) + 1), -1)          # следующая лента того же пользователя
pos_of = {int(f): i for i, f in enumerate(idx[:, 4])}
log(f"лент с пользователем: {len(idx):,}; есть следующая лента: {same.mean():.3f}")

# текущие ленты (из выбранных файлов) и их следующие
cur = []
for f in cur_files:
    t = pq.read_table(f, columns=["feed_id", "user_id", "item_id", "item_id__embedding_idx", "target", "history__item_id"])
    cur.append(t)
cur = pa.concat_tables(cur)
fids = cur.column("feed_id").to_numpy()
need = {}
for r, fid in enumerate(fids.tolist()):
    i = pos_of.get(fid)
    if i is not None and nxt[i] >= 0:
        j = nxt[i]
        need.setdefault(int(idx[j, 2]), []).append((int(idx[j, 3]), r, int(idx[j, 1] - idx[i, 1])))
log(f"текущих лент {len(fids):,}, со следующей лентой {sum(len(v) for v in need.values()):,} (в {len(need)} файлах)")
nh_item, nh_emb, gap, nh_src = {}, {}, {}, {}
for k, (fi, lst) in enumerate(sorted(need.items())):
    t = pq.read_table(files[fi], columns=["history__item_id", "history__item_id__embedding_idx", "history__event_source"])
    hi, he, hs = t.column(0), t.column(1), t.column(2)
    for row, r, g in lst:
        nh_item[r] = np.asarray(hi[row].as_py(), np.int64)
        nh_emb[r] = np.asarray(he[row].as_py(), np.int64)
        nh_src[r] = np.asarray(hs[row].as_py(), np.int64)
        gap[r] = g
    if k % 100 == 0:
        log(f"  файлов следующих лент {k + 1}/{len(need)}")
# новые события: до первого совпадения с самым свежим событием текущей истории
E = np.memmap(DATA / "train" / "item_embeddings" / "data.memmap", dtype=np.int8, mode="r").reshape(-1, 128)
oof = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "score"]) for p in sorted((RUN / "oof_train").glob("*.parquet"))]).to_pandas()
oof = dict(zip(zip(oof.feed_id.values.tolist(), oof.item_id.values.tolist()), oof.score.values.tolist()))
rows = []
stats = {"aligned": 0, "n_new": [], "n_new_nc": [], "gap_h": []}
ci, ce, ty, ch = cur.column("item_id"), cur.column("item_id__embedding_idx"), cur.column("target"), cur.column("history__item_id")
for r in nh_item:
    h_cur = np.asarray(ch[r].as_py(), np.int64)
    hn = nh_item[r]
    if len(h_cur) == 0 or len(hn) == 0:
        continue
    k = np.flatnonzero(hn == h_cur[0])
    if len(k) == 0:
        continue
    k = int(k[0])
    stats["aligned"] += 1
    items = np.asarray(ci[r].as_py(), np.int64)
    new_i, new_e = hn[:k], nh_emb[r][:k]
    nc = ~np.isin(new_i, items) & (new_e >= 0)              # не кандидаты этой ленты
    stats["n_new"].append(k)
    stats["n_new_nc"].append(int(nc.sum()))
    stats["gap_h"].append(gap[r] / 3600)
    if nc.sum() == 0:
        continue
    sel = np.flatnonzero(nc)                    # индексы в порядке «новые -> старые»
    early, late = sel[-5:], sel[:-5]
    src_new = nh_src[r][:k]
    def feat(ii):
        if len(ii) == 0:
            return None
        ne = E[np.sort(new_e[ii][:32])].astype(np.float32)
        return ne / (np.linalg.norm(ne, axis=1, keepdims=True) + 1e-6)
    VAR = {"все": feat(sel), "сразу (5 ранних)": feat(early), "позже (кроме 5 ранних)": feat(late), "не из ленты (src != 1)": feat(sel[src_new[sel] != 1])}
    stats.setdefault("src", []).extend(src_new[sel].tolist())
    cemb = np.asarray(ce[r].as_py(), np.int64)
    okc = cemb >= 0
    cx = np.zeros((len(items), 128), np.float32)
    cx[okc] = E[cemb[okc]].astype(np.float32)
    cx /= np.linalg.norm(cx, axis=1, keepdims=True) + 1e-6
    y = np.asarray(ty[r].as_py(), np.float32)
    s = np.array([oof[(int(fids[r]), int(it))] for it in items])
    mx = {kk: ((cx @ v.T).max(1) if v is not None else None) for kk, v in VAR.items()}
    rows.append((int(fids[r]), s, y, mx))
log(f"выровнено {stats['aligned']:,} пар; новых событий: медиана {np.median(stats['n_new']):.0f}, из них не кандидаты {np.median(stats['n_new_nc']):.0f} "
    f"(есть хоть одно: {np.mean(np.array(stats['n_new_nc']) > 0):.3f}); промежуток до следующей ленты: медиана {np.median(stats['gap_h']):.1f} ч")
rows = [x for x in rows if x[2].sum() > 0]
sv, sc = np.unique(np.array(stats["src"]), return_counts=True)
log("источники новых событий (не кандидатов): " + ", ".join(f"{a}: {b / sc.sum():.3f}" for a, b in zip(sv, sc) if b / sc.sum() > 0.01))
log(f"лент для оценки (есть клик и новые не-кандидаты): {len(rows):,}")


def nll_ndcg(rs, w, key):
    out_n, out_l = [], []
    for fid, s, y, mx in rs:
        l = s + (w * mx[key] if mx[key] is not None else 0)
        lp = l - (np.log(np.exp(l - l.max()).sum()) + l.max())
        out_l.append(-(y * lp).sum() / y.sum())
        o = np.lexsort((y, -l))
        rk = np.empty(len(l), np.int64); rk[o] = np.arange(len(l))
        out_n.append((y / np.log2(rk + 2)).sum() / (1 / np.log2(np.arange(int(y.sum())) + 2)).sum())
    return np.array(out_l), np.array(out_n)


rng = np.random.default_rng(0)
half = rng.random(len(rows)) < 0.5
for key in ("все", "сразу (5 ранних)", "позже (кроме 5 ранних)", "не из ленты (src != 1)"):
    rs = [x for x in rows if x[3][key] is not None]
    hh = np.array([h for x, h in zip(rows, half) if x[3][key] is not None])
    A = [x for x, h in zip(rs, hh) if h]; B = [x for x, h in zip(rs, hh) if not h]
    best = min((nll_ndcg(A, w, key)[0].mean(), w) for w in (0, 0.5, 1, 2, 4, 8))
    l0, n0 = nll_ndcg(B, 0, key); l1, n1 = nll_ndcg(B, best[1], key)
    d = n1 - n0
    log(f"{key:24s}: лент {len(rs):,}; w {best[1]}; NLL {l0.mean() - l1.mean():+.4f} нат; NDCG {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
