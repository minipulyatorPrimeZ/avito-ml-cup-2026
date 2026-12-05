# -*- coding: utf-8 -*-
"""22.11 (H11): проверка CF-векторов до GPU. Дальний val (корзина P2 = дни 0–8, как у дальних сетей), кандидаты с вектором:
- покрытие: доля кандидатов / позитивов / событий истории с вектором; по covis-связи (cv256 > 0 — прямая связь, = 0 — нет);
- AUC внутри ленты для max cos CF с историей (позитив против негатива той же ленты), отдельно среди кандидатов без covis-связи;
- post-hoc: условный логит клика по ленте, скор сети (3 базиса) + признаки CF; нат/клик на отложенной половине пользователей.
    python3.10 cfv_probe.py [--bucket 2] [--net far_imlp]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--bucket", type=int, default=2)
ap.add_argument("--net", default="far_imlp")
a = ap.parse_args()
z = np.load(rf"D:\avitoTech\feats\cfv\P{a.bucket}.npz")
keys, vec = z["ids"].astype(np.int64), z["vec"].astype(np.float32)
print(f"P{a.bucket}: товаров {len(keys):,}, размерность {vec.shape[1]}")


def look(ids):
    j = np.minimum(np.searchsorted(keys, ids), len(keys) - 1)
    hit = keys[j] == ids
    return j, hit


VAL = Path(r"D:\avitoTech\competition\competition\val\impressions")
rows = []
nh_all = nh_has = 0
for f in sorted(glob.glob(str(VAL / "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "user_id", "item_id", "target", "history__item_id"])
    cv = np.load(Path(r"D:\avitoTech\feats\covis_nn\val") / (Path(f).name + ".npz"))[f"x{2 if a.bucket == 2 else 3}"].astype(np.float32)
    ci = t.column("item_id").combine_chunks(); coff = ci.offsets.to_numpy(); cfl = ci.flatten().to_numpy().astype(np.int64)
    tg = t.column("target").combine_chunks().flatten().to_numpy()
    hi = t.column("history__item_id").combine_chunks(); hoff = hi.offsets.to_numpy(); hfl = hi.flatten().to_numpy().astype(np.int64)
    fid = t.column("feed_id").to_numpy(); uid = t.column("user_id").to_numpy()
    jc, hc = look(cfl); jh, hh = look(hfl)
    for i in range(t.num_rows):
        a0, a1 = coff[i], coff[i + 1]; b0, b1 = hoff[i], min(hoff[i + 1], hoff[i] + 256)
        hm = hh[b0:b1]; nh_all += b1 - b0; nh_has += int(hm.sum())
        cm = hc[a0:a1]
        s_mx = np.zeros(a1 - a0, np.float32); s_t5 = np.zeros(a1 - a0, np.float32); s_m30 = np.zeros(a1 - a0, np.float32)
        if hm.any() and cm.any():
            H = vec[jh[b0:b1][hm]]
            pos_h = np.nonzero(hm)[0]
            S = vec[jc[a0:a1][cm]] @ H.T
            s_mx[cm] = S.max(1)
            k = min(5, S.shape[1]); s_t5[cm] = np.sort(S, 1)[:, -k:].mean(1)
            l30 = pos_h < 30
            if l30.any():
                s_m30[cm] = S[:, l30].mean(1)
        rows.append(np.c_[np.full(a1 - a0, fid[i]), np.full(a1 - a0, uid[i]), cfl[a0:a1], tg[a0:a1], cm, cv[a0:a1, 1] > 0, cv[a0:a1, 3], s_mx, s_t5, s_m30])
X = np.concatenate(rows)
fid, uid, iid, y, has, link = X[:, 0].astype(np.int64), X[:, 1].astype(np.int64), X[:, 2].astype(np.int64), X[:, 3], X[:, 4] > 0, X[:, 5] > 0
smx, st5, sm30 = X[:, 7], X[:, 8], X[:, 9]
print(f"покрытие: кандидаты {has.mean():.3f}, позитивы {has[y > 0].mean():.3f}, события истории {nh_has / nh_all:.3f}; "
      f"кандидаты без covis-связи с вектором {has[~link].mean():.3f}, позитивы без связи с вектором {has[(~link) & (y > 0)].mean():.3f}")
print(f"доли позитивов: со связью {np.mean(link[y > 0]):.3f}, без связи с вектором {np.mean((~link & has)[y > 0]):.3f}, без вектора {np.mean((~has)[y > 0]):.3f}")


def auc_within(score, mask):
    """средний по лентам AUC позитивов против негативов той же ленты (среди строк mask)"""
    out = []
    o = np.lexsort((score, fid)); f_, s_, y_, m_ = fid[o], score[o], y[o], mask[o]
    st = np.r_[0, np.flatnonzero(f_[1:] != f_[:-1]) + 1, len(f_)]
    for a0, a1 in zip(st[:-1], st[1:]):
        mm = m_[a0:a1]
        yy, ss = y_[a0:a1][mm], s_[a0:a1][mm]
        npos = (yy > 0).sum(); nneg = len(yy) - npos
        if npos == 0 or nneg == 0:
            continue
        r = np.argsort(np.argsort(ss, kind="stable"), kind="stable") + 1.0
        out.append((r[yy > 0].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return np.mean(out), len(out)


cvv = X[:, 5] * 0
for nm, m in (("все с вектором", has), ("с вектором, без covis-связи", has & ~link), ("с вектором, со связью", has & link)):
    for sn, s in (("max", smx), ("топ-5", st5), ("ср. 30 последних", sm30)):
        au, nf = auc_within(s, m)
        print(f"AUC внутри ленты, {nm:28s} {sn:16s}: {au:.4f} (лент {nf})")

# post-hoc поверх сети
p = pq.read_table(Path(r"D:\avitoTech\competition\runs") / a.net / "val_pred.parquet").to_pandas()
kp = p.feed_id.values.astype(np.int64) * (1 << 32) + p.item_id.values
kx = fid * (1 << 32) + iid
o = np.argsort(kp); j = o[np.searchsorted(kp[o], kx)]; assert np.array_equal(kp[j], kx)
sc = p.score.values[j].astype(np.float64)
_, g = np.unique(fid, return_inverse=True); F = g.max() + 1
n = np.bincount(g); mu = np.bincount(g, sc) / n; sd = np.sqrt(np.bincount(g, (sc - mu[g]) ** 2) / n) + 1e-9; zs = (sc - mu[g]) / sd[g]
u = uid.copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
half = ((u * 2654435761) % 1000003) % 2


def zf(x):
    m_ = np.bincount(g, x * has) / np.maximum(np.bincount(g, has.astype(float)), 1)
    return np.where(has, x - m_[g], 0.0)


feats = np.c_[zs, np.maximum(zs - 1, 0), np.maximum(-zs - 1, 0)]
extra = np.c_[zf(smx), zf(st5), zf(sm30), has.astype(float), (has & ~link) * zf(smx)]
T = lambda v: torch.tensor(v, dtype=torch.float64)
ty, tg = T(y), torch.tensor(g)
npos = T(np.bincount(g, y, F))


def fit_eval(Xf, tr, te):
    W = torch.zeros(Xf.shape[1], dtype=torch.float64, requires_grad=True); Xt = T(Xf)

    def nll(mask):
        x = Xt @ W
        mx = torch.full((F,), -1e30, dtype=torch.float64).scatter_reduce(0, tg, x.detach(), "amax")
        lse = mx + torch.log(torch.zeros(F, dtype=torch.float64).index_add(0, tg, torch.exp(x - mx[tg])))
        mf = T(mask.astype(float)); mr = mf[tg]
        return -((ty * x * mr).sum() - (npos * lse * mf).sum()) / (ty * mr).sum()
    fm_tr = np.bincount(g, (half == tr).astype(float), F) > 0
    fm_te = np.bincount(g, (half == te).astype(float), F) > 0
    opt = torch.optim.LBFGS([W], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def cl():
        opt.zero_grad(); L = nll(fm_tr); L.backward(); return L
    opt.step(cl)
    with torch.no_grad():
        return nll(fm_te).item(), W.detach().numpy()


res = []
for tr, te in ((0, 1), (1, 0)):
    L0, _ = fit_eval(feats, tr, te)
    L1, W1 = fit_eval(np.c_[feats, extra], tr, te)
    res.append(L0 - L1)
    print(f"post-hoc поверх {a.net}: обучение на половине {tr}, оценка на {te}: выигрыш {L0 - L1:+.5f} нат/клик; веса CF {np.round(W1[3:], 3)}")
print(f"post-hoc в среднем: {np.mean(res):+.5f} нат/клик")
for nm, m in (("все с вектором", has), ("с вектором, без covis-связи", has & ~link)):
    au, nf = auc_within(zs, m)
    print(f"для сравнения AUC скора {a.net} внутри ленты, {nm}: {au:.4f} (лент {nf})")
