"""Честная проверка сигнала признаков периода (cpop): поправка g(ch, cc) к rel сети подгоняется ТОЛЬКО на случайных лентах train
(q > 0.9, 32 файла, которых сеть не видела; rel = OOF-скор), затем применяется к val без подгонки.
Оценка на val: все ленты и только последняя лента пользователя (как метрика test), по дням.
Варианты g: только ch; ch + cc. Сеть: nn_pair12_e12 (ближняя)."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.argv = [sys.argv[0]]
sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import ndcg_per_feed, parts  # noqa: E402

DATA = r"D:\avitoTech\competition\competition"
RUN = Path(r"D:\avitoTech\competition\runs\nn_pair12_e12")
n.load_cpop()


def cpop_rows(f, split):
    blk = n.Block(f, None, 8, split=split)
    ids = blk.item.astype(np.int64)
    rows = np.repeat(np.arange(blk.n), blk.ncand)
    tb_ = blk.cp_tbl[rows]
    ch = np.zeros(len(ids), np.float32)
    cc = np.zeros(len(ids), np.float32)
    for k in np.unique(tb_):
        mk = tb_ == k
        keys, tch, tcc = n.CPOP["tables"][int(k)]
        j = np.minimum(np.searchsorted(keys, ids[mk]), len(keys) - 1)
        hit = keys[j] == ids[mk]
        ch[mk] = np.where(hit, tch[j], 0)
        cc[mk] = np.where(hit, tcc[j], 0)
    cc = np.maximum(cc - blk.cp_self[rows], 0)
    fe = np.repeat(blk.feed_id, blk.ncand)
    y = blk.target if blk.target is not None else np.zeros(len(ids), np.int8)
    return fe.astype(np.int64), ids, ch, cc, y, np.repeat(blk.day, blk.ncand), np.repeat(blk.user_id, blk.ncand)


def merge_scores(fe, it, pred):
    k = fe * (1 << 31) + it
    t = pred
    kk = t["feed_id"].astype(np.int64) * (1 << 31) + t["item_id"].astype(np.int64)
    o = np.argsort(kk)
    j = o[np.searchsorted(kk[o], k)]
    assert (kk[j] == k).all()
    return t["score"][j].astype(np.float64)


def feats(ch, cc, variant):
    x = [np.log1p(ch), (ch > 0).astype(np.float64)]
    if variant == "ch+cc":
        x += [np.log1p(cc)]
    return np.stack(x, 1)


# ---- train: 32 не виденных файла, только случайные ленты
F = Path(r"D:\avitoTech\feats\train")
names = {p.name for p in F.glob("*.parquet")}
files = [p for p in parts(DATA, "train") if p.name in names]
z = np.load(r"D:\avitoTech\feats\rnd.npz")
oof = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "score"]) for p in sorted((RUN / "oof_train").glob("*.parquet"))])
oof = {c: oof.column(c).to_numpy() for c in ("feed_id", "item_id", "score")}
TR = []
for f in files:
    fe, it, ch, cc, y, d, u = cpop_rows(f, "train")
    q = z["q"][np.searchsorted(z["feed_id"], fe)]
    m = q > 0.9
    TR.append((fe[m], it[m], ch[m], cc[m], y[m], merge_scores(fe[m], it[m], oof)))
fe, it, ch, cc, y, s = [np.concatenate([t[i] for t in TR]) for i in range(6)]
print(f"train (случайные, q > 0.9): строк {len(fe):,}, лент {len(np.unique(fe)):,}; ch>0 {np.mean(ch > 0):.3f}", flush=True)


def fit(fe, s, y, X):
    o = np.argsort(fe, kind="stable")
    fe, s, y, X = fe[o], s[o], y[o], X[o]
    st = np.r_[0, np.flatnonzero(fe[1:] != fe[:-1]) + 1]
    G = torch.tensor(np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(fe)])))
    S, Y, Xt = torch.tensor(s), torch.tensor(y.astype(np.float64)), torch.tensor(X)
    nF = len(st)
    kpos = torch.zeros(nF, dtype=torch.float64).index_add_(0, G, Y)
    has = kpos > 0
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = S + Xt @ w
        mx = torch.zeros(nF, dtype=torch.float64).index_reduce_(0, G, l, "amax", include_self=False)
        lse = torch.log(torch.zeros(nF, dtype=torch.float64).index_add_(0, G, torch.exp(l - mx[G]))) + mx
        ll = torch.zeros(nF, dtype=torch.float64).index_add_(0, G, Y * l) - kpos * lse
        loss = -(ll[has] / kpos[has]).mean()
        loss.backward()
        return loss
    l0 = float(closure())
    opt.step(closure)
    return w.detach().numpy(), l0, float(closure())


# ---- val
vp = pq.read_table(RUN / "val_pred.parquet").to_pandas()
vp = {c: vp[c].to_numpy() for c in ("feed_id", "item_id", "score")}
V = [cpop_rows(f, "val") for f in parts(DATA, "val")]
vfe, vit, vch, vcc, vy, vd, vu = [np.concatenate([t[i] for t in V]) for i in range(7)]
vs = merge_scores(vfe, vit, vp)
# последняя лента пользователя (как метрика test); анонимы (user 0) — одна «последняя» на всех, как у организаторов
tv = pa.concat_tables([pq.read_table(p, columns=["feed_id", "user_id", "timestamp"]) for p in parts(DATA, "val")]).to_pandas()
last = set(tv.sort_values("timestamp").groupby("user_id").feed_id.last().tolist())
f0, nd0 = ndcg_per_feed(vfe, vs, vy)
fday = dict(zip(vfe.tolist(), vd.tolist()))
dd = np.array([fday[x] for x in f0.tolist()])
islast = np.array([x in last for x in f0.tolist()])
print(f"val: лент {len(f0):,}, из них последних у пользователя {islast.sum():,}; база NDCG {nd0.mean():.5f} (последние {nd0[islast].mean():.5f})")
for variant in ("ch", "ch+cc"):
    w, l0, l1 = fit(fe, s, y, feats(ch, cc, variant))
    print(f"\n{variant}: веса {np.round(w, 3).tolist()} (NLL на train-случайных {l0:.4f} -> {l1:.4f})", flush=True)
    _, nd1 = ndcg_per_feed(vfe, vs + feats(vch, vcc, variant) @ w, vy)
    d = nd1 - nd0
    se = lambda m: d[m].std() / np.sqrt(m.sum())
    print(f"  val все {d.mean():+.4f} ± {se(np.ones(len(d), bool)):.4f}; д16 {d[dd == 16].mean():+.4f} ± {se(dd == 16):.4f}; д18 {d[dd == 18].mean():+.4f} ± {se(dd == 18):.4f}; "
          f"только последние {d[islast].mean():+.4f} ± {se(islast):.4f}", flush=True)
