#!/usr/bin/env python3
"""CF-векторы товаров (22.11, H11): спектральное разложение графа «пользователь — товар истории» по причинным корзинам, как covis.

Граф корзины (тот же, что индекс covis в 16_covis.py): пользователи train, у которых товар есть в истории их ПОСЛЕДНЕЙ ленты в окне
(до 256 событий). Оставляем товары с >= MINU пользователями. X = D_u^{-1/2} M D_i^{-1/2} (M — бинарная матрица пользователь x товар,
степени — по оставленным товарам). Рандомизированное SVD ранга D (Halko, 4 степенные итерации): X ≈ U S V^T, вектор товара e_i = (V S)_i,
так что e_a · e_b ≈ (X^T X)_ab — нормированная совместная встречаемость, сглаженная через общих соседей (2+ шага, в отличие от covis).
Сохраняем направление ê = e / |e| (float16), |e| и log1p(число пользователей). В сети используются только сходства в одной корзине
(cos кандидата с событиями истории), поэтому базисы корзин согласовывать не нужно.

Корзины (как istat / covis): P1 = дни 0–4 (строки train дней 5–8), P2 = дни 0–8 (строки train дней 11–13, val/test окно 2),
P3 = все дни train (val/test окно 3).  Выход: D:\\avitoTech\\feats\\cfv\\P{1,2,3}.npz (ids — item_id по возрастанию, vec, nrm, lnu) + DONE.
  python 28_cfvec.py [--buckets 1,2,3] [--minu 3] [--dim 64] [--threads 6]
"""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--buckets", default="1,2,3")
ap.add_argument("--minu", type=int, default=3)
ap.add_argument("--dim", type=int, default=64)
ap.add_argument("--over", type=int, default=16)
ap.add_argument("--iters", type=int, default=4)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--out", default=r"D:\avitoTech\feats\cfv")
args = ap.parse_args()
os.environ["NUMBA_NUM_THREADS"] = str(args.threads)

import pyarrow.parquet as pq  # noqa: E402
from numba import njit, prange  # noqa: E402

CV = importlib.import_module("16_covis")
from common import parts  # noqa: E402

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

OUT = Path(args.out)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


@njit(parallel=True)
def spmm(indptr, idx, val, Q, out):
    """out = A @ Q, A — CSR (indptr, idx, val)."""
    n = len(indptr) - 1
    k = Q.shape[1]
    for i in prange(n):
        for c in range(k):
            out[i, c] = 0.0
        for p in range(indptr[i], indptr[i + 1]):
            j = idx[p]
            v = val[p]
            for c in range(k):
                out[i, c] += v * Q[j, c]


def gram(Z, chunk=1 << 20):
    G = np.zeros((Z.shape[1], Z.shape[1]), np.float64)
    for a in range(0, len(Z), chunk):
        z = Z[a:a + chunk].astype(np.float64)
        G += z.T @ z
    return G


def orth(Z):
    """CholeskyQR2 на месте (Z float32, высокая и узкая)."""
    for _ in range(2):
        G = gram(Z)
        G += np.eye(len(G)) * (1e-10 * np.trace(G) / len(G))
        R = np.linalg.cholesky(G).T                      # G = R^T R
        Ri = np.linalg.inv(R).astype(np.float32)
        for a in range(0, len(Z), 1 << 20):
            Z[a:a + (1 << 20)] = Z[a:a + (1 << 20)] @ Ri
    return Z


def build(meta, files, dmax, v):
    out = OUT / f"P{v}.npz"
    if out.exists():
        log(f"P{v}: уже есть {out}")
        return
    ix = CV.Index(meta, files, dmax)
    cnt = ix.cnt
    keep = np.nonzero(cnt >= args.minu)[0]
    N = len(keep)
    nnz_i = cnt[keep].astype(np.int64)
    log(f"P{v}: товаров с >= {args.minu} пользователями {N:,} из {int((cnt > 0).sum()):,}; пар {int(nnz_i.sum()):,} из {len(ix.ulist):,}")
    # CSR товары x пользователи (оставленные товары)
    ip = np.zeros(N + 1, np.int64)
    np.cumsum(nnz_i, out=ip[1:])
    users = np.empty(int(ip[-1]), np.int32)
    starts = ix.indptr[keep]
    for a in range(0, N, 1 << 20):
        b = min(a + (1 << 20), N)
        ln = nnz_i[a:b]
        src = np.repeat(starts[a:b], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
        users[ip[a]:ip[b]] = ix.ulist[src]
    nusers = ix.nusers
    del ix
    du = np.bincount(users, minlength=nusers).astype(np.float64)
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz_i)
    val_i = (1.0 / np.sqrt(np.repeat(nnz_i.astype(np.float64), nnz_i) * np.maximum(du[users], 1.0))).astype(np.float32)
    # CSR пользователи x товары
    o = np.argsort(users, kind="stable")
    up = np.zeros(nusers + 1, np.int64)
    np.cumsum(du.astype(np.int64), out=up[1:])
    u_items = rows[o]
    u_val = val_i[o]
    del o, rows
    log(f"P{v}: матрица {nusers:,} x {N:,}, nnz {len(users):,}")
    L = args.dim + args.over
    rng = np.random.default_rng(v)
    Q = rng.standard_normal((N, L)).astype(np.float32)
    Y = np.empty((nusers, L), np.float32)
    Z = np.empty((N, L), np.float32)
    spmm(up, u_items, u_val, Q, Y)                    # Y = X Q
    del Q
    orth(Y)
    for it in range(args.iters):
        spmm(ip, users, val_i, Y, Z)                  # Z = X^T Y
        orth(Z)
        spmm(up, u_items, u_val, Z, Y)                # Y = X Z
        orth(Y)
        log(f"P{v}: итерация {it + 1}/{args.iters}")
    spmm(ip, users, val_i, Y, Z)                      # Bt = X^T Y  (N x L)
    C = gram(Z)                                       # Bt^T Bt = Ub S^2 Ub^T
    w, Ub = np.linalg.eigh(C)
    order = np.argsort(w)[::-1][:args.dim]
    sv = np.sqrt(np.maximum(w[order], 0))
    log(f"P{v}: сингулярные числа (первые 8): " + " ".join(f"{x:.3f}" for x in sv[:8]) + f" ... {sv[-1]:.4f}")
    E = np.empty((N, args.dim), np.float32)
    Ubk = Ub[:, order].astype(np.float32)
    for a in range(0, N, 1 << 20):
        E[a:a + (1 << 20)] = Z[a:a + (1 << 20)] @ Ubk   # e_i = (V S)_i = Bt Ub
    del Z, Y
    nrm = np.linalg.norm(E, axis=1)
    E /= np.maximum(nrm, 1e-12)[:, None]
    # сколько собственной совместной встречаемости товара объяснено: |e|^2 / (X^T X)_ii
    diag = np.bincount(np.repeat(np.arange(N, dtype=np.int32), nnz_i), weights=val_i.astype(np.float64) ** 2, minlength=N)
    expl = nrm ** 2 / np.maximum(diag, 1e-12)
    log(f"P{v}: объяснённая доля диагонали — медиана {np.median(expl):.3f}, по квартилям числа пользователей: "
        + " ".join(f"{np.median(expl[(nnz_i >= lo) & (nnz_i < hi)]):.3f}" for lo, hi in ((3, 5), (5, 20), (20, 200), (200, 10 ** 9)) if ((nnz_i >= lo) & (nnz_i < hi)).any()))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"P{v}.tmp.npz"
    np.savez(tmp, ids=keep.astype(np.int64), vec=E.astype(np.float16), nrm=nrm.astype(np.float32), expl=expl.astype(np.float16),
             lnu=np.log1p(nnz_i).astype(np.float16))
    os.replace(tmp, out)
    log(f"P{v}: сохранено {out} ({out.stat().st_size / 1e9:.2f} ГБ)")


def main():
    DATA = r"D:\avitoTech\competition\competition"
    files = parts(DATA, "train")
    meta = []
    for f in files:
        t = pq.read_table(f, columns=["user_id", "timestamp"])
        ts = t.column("timestamp").to_numpy()
        meta.append((t.column("user_id").to_numpy(), ts, CV.day_of(ts)))
    log(f"train: {sum(len(m[0]) for m in meta):,} лент")
    for v in [int(x) for x in args.buckets.split(",")]:
        build(meta, files, {1: 4, 2: 8, 3: 99}[v], v)
    if all((OUT / f"P{v}.npz").exists() for v in (1, 2, 3)):
        (OUT / "DONE").write_text("ok")
        log("ГОТОВО")


if __name__ == "__main__":
    main()
