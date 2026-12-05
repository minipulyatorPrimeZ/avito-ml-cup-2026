"""CF через два шага. covis (1 шаг): кандидат c и событие истории h у общих пользователей train. У 33% позитивов c есть в индексе, но прямой связи нет.
2 шага: h — пользователи — x — пользователи — c. Веса как в covis: w[u] = Σ_h 1/sqrt|U(h)| (u ∈ U(h), до CAPU пользователей на событие);
v[x] = Σ_u w[u] / |hist(u)| (x ∈ hist(u), до CAPI последних событий); s2(c) = Σ_{u' ∈ U(c)} Σ_{x ∈ hist(u')} v[x] / (|hist(u')| · sqrt|U(c)|).
Индекс P3 (весь train), сеть nn_pair12_s36 (ближняя, covis P3). Проверки: калибровка по корзинам s2 у кандидатов без прямой связи (cv256 = 0, товар в
индексе); поправка z(s) + b·z(log1p s2) с b по половине пользователей."""
import importlib.util
import os
import sys
import time

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from numba import njit, prange  # noqa: E402

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

spec = importlib.util.spec_from_file_location("cv", r"D:\avitoTech\competition\16_covis.py")
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)
T0 = time.time()
CAPU, CAPI = 50, 64


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


@njit
def invert(indptr, ulist, nusers):
    cnt = np.zeros(nusers + 1, np.int64)
    for k in range(len(ulist)):
        cnt[ulist[k] + 1] += 1
    for u in range(nusers):
        cnt[u + 1] += cnt[u]
    pos = cnt[:-1].copy()
    items = np.empty(len(ulist), np.int32)
    for it in range(len(indptr) - 1):
        for k in range(indptr[it], indptr[it + 1]):
            u = ulist[k]
            items[pos[u]] = it
            pos[u] += 1
    return cnt, items


@njit(parallel=True)
def score2(hp, hi, cp, ci, indptr, ulist, uptr, uitems, nusers, nitems, out1, out2):
    nf = len(hp) - 1
    nch = 4
    for ch in prange(nch):
        w = np.zeros(nusers, np.float32)
        v = np.zeros(nitems, np.float32)
        tu = np.empty(256 * CAPU + 1, np.int64)
        tx = np.empty(256 * CAPU * CAPI + 1, np.int64)
        for f in range(ch, nf, nch):
            nu = 0
            nx = 0
            for j in range(hp[f], min(hp[f + 1], hp[f] + 256)):
                h = hi[j]
                if 0 < h < nitems:
                    a, b = indptr[h], indptr[h + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, CAPU)
                        sc = (n / m) / np.sqrt(n)
                        for k in range(a, a + m):
                            u = ulist[k]
                            if w[u] == 0.0:
                                tu[nu] = u
                                nu += 1
                            w[u] += sc
            for t in range(nu):
                u = tu[t]
                a, b = uptr[u], uptr[u + 1]
                L = b - a
                m = min(L, CAPI)
                for k in range(a, a + m):
                    x = uitems[k]
                    if v[x] == 0.0:
                        tx[nx] = x
                        nx += 1
                    v[x] += w[u] / L
            for q in range(cp[f], cp[f + 1]):
                c = ci[q]
                s1 = 0.0
                s2 = 0.0
                if 0 < c < nitems:
                    a, b = indptr[c], indptr[c + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, CAPU)
                        for k in range(a, a + m):
                            u = ulist[k]
                            s1 += w[u]
                            a2, b2 = uptr[u], uptr[u + 1]
                            L = b2 - a2
                            m2 = min(L, CAPI)
                            acc = 0.0
                            for k2 in range(a2, a2 + m2):
                                acc += v[uitems[k2]]
                            s2 += acc / L
                        s1 *= (n / m) / np.sqrt(n)
                        s2 *= (n / m) / np.sqrt(n)
                out1[q] = s1
                out2[q] = s2
            for t in range(nu):
                w[tu[t]] = 0.0
            for t in range(nx):
                v[tx[t]] = 0.0


files = parts(cv.DATA, "train")
meta = []
for f in files:
    t = pq.read_table(f, columns=["user_id", "timestamp"])
    meta.append((t.column("user_id").to_numpy().astype(np.int64), t.column("timestamp").to_numpy(), cv.day_of(t.column("timestamp").to_numpy())))
log("метаданные train")
ix = cv.Index(meta, files, 99)
uptr, uitems = invert(ix.indptr, ix.ulist, ix.nusers)
log(f"обратный индекс: пользователей {ix.nusers:,}, пар {len(uitems):,}")
p = pq.read_table(r"D:\avitoTech\competition\runs\nn_pair12_s36\val_pred.parquet").to_pandas()
sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))
rows = []
for f in parts(cv.DATA, "val"):
    t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp", "item_id", "target", "history__item_id"])
    hoff, hflat = cv.lists(t.column("history__item_id"))
    coff, cflat = cv.lists(t.column("item_id"))
    o1 = np.zeros(len(cflat), np.float32)
    o2 = np.zeros(len(cflat), np.float32)
    score2(hoff, hflat, coff, cflat, ix.indptr, ix.ulist, uptr, uitems, ix.nusers, ix.nmax, o1, o2)
    ys = t.column("target").to_pylist()
    for r, (fid, u, ts) in enumerate(zip(t.column("feed_id").to_numpy(), t.column("user_id").to_numpy(), t.column("timestamp").to_numpy())):
        a, b = coff[r], coff[r + 1]
        items = cflat[a:b]
        inidx = np.array([(0 < c < ix.nmax) and ix.cnt[c] > 0 for c in items])
        s = np.array([sc[(int(fid), int(c))] for c in items])
        rows.append((s, np.asarray(ys[r], np.float64), o1[a:b].astype(np.float64), o2[a:b].astype(np.float64), inidx,
                     ((int(u) * 2654435761) % 2 ** 32 >> 7) & 1, (int(ts) + 3 * 3600) // 86400 - 20702))
log(f"лент val {len(rows):,}")
S1 = np.concatenate([r[2] for r in rows])
S2 = np.concatenate([r[3] for r in rows])
IN = np.concatenate([r[4] for r in rows])
Y = np.concatenate([r[1] for r in rows])
X = np.concatenate([np.exp(r[0] - r[0].max()) / np.exp(r[0] - r[0].max()).sum() * r[1].sum() for r in rows])
grp = IN & (S1 == 0)
print(f"кандидатов {len(Y):,}; в индексе {IN.mean():.3f}; прямая связь s1>0 {np.mean(S1 > 0):.3f}; в индексе без прямой связи {grp.mean():.3f} "
      f"(позитивов {Y[grp].sum() / Y.sum():.3f}); из них s2>0 {np.mean(S2[grp] > 0):.3f}")
g2 = grp & (S2 > 0)
qs = np.quantile(S2[g2], [0.25, 0.5, 0.75])
out = [f"s2=0: {Y[grp & (S2 == 0)].sum() / X[grp & (S2 == 0)].sum():.3f}"]
for a, b in zip(np.r_[0, qs], np.r_[qs, 1e30]):
    m = g2 & (S2 > a) & (S2 <= b)
    out.append(f"({a:.2g},{b:.2g}]: {Y[m].sum() / X[m].sum():.3f}±{np.sqrt(Y[m].sum()) / X[m].sum():.3f} (CTR {Y[m].mean():.4f})")
print("без прямой связи, факт/ожидание по корзинам s2: " + "; ".join(out), flush=True)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


for nm, idx in (("log1p s2", 3),):
    res = {}
    for bb in (0.02, 0.05, 0.1, 0.2):
        v = []
        for s, y, o1, o2, inidx, h, d in rows:
            if y.sum() == 0:
                continue
            f0 = np.zeros(len(s))
            n0 = ndcg_per_feed(f0, zs(s), y)[1][0]
            n1 = ndcg_per_feed(f0, zs(s) + bb * zs(np.log1p(1e4 * o2)), y)[1][0]
            v.append((n1 - n0, h, d))
        res[bb] = np.array(v)
    for h in (0, 1):
        best = max(res, key=lambda q: res[q][res[q][:, 1] != h, 0].mean())
        dd = res[best][res[best][:, 1] == h]
        print(f"{nm}: половина {h}, b по другой = {best}: {dd[:, 0].mean():+.4f} ± {dd[:, 0].std() / np.sqrt(len(dd)):.4f} "
              f"(д16 {dd[dd[:, 2] == 16, 0].mean():+.4f}, д18 {dd[dd[:, 2] == 18, 0].mean():+.4f})", flush=True)
    print("кривая: " + ", ".join(f"{q}: {res[q][:, 0].mean():+.4f}" for q in res))
