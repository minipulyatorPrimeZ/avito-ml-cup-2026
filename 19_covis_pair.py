#!/usr/bin/env python3
"""Парный covis (09.11): значение совместной встречаемости для каждой ПАРЫ (кандидат, событие истории), а не сумма по истории.
Зачем: сеть --arch pair считает внимание по паре; обычный covis (16_covis.py) даёт ей одно число на кандидата. Здесь сеть видит, с каким именно событием связан кандидат.
cos(c, h) = |U(h) & U(c)| / sqrt(|U(h)| |U(c)|); индексы и причинность те же, что в 16_covis.py: P1 = дни 0–4, P2 = 0–8, P3 = все.
  train: лента дня 5–8 -> P1, дня >= 9 -> P2, дня <= 4 -> нет индекса; val/test: окно 2 -> P2, окно 3 -> P3.
Выход: D:\\avitoTech\\feats\\covis_pair\\{train,val,test}\\<файл>.npz
  ptr (int64, n_cand+1), ev (uint8, номер события от новых к старым), v (float16, log1p(1000 cos));  val/test: ptr2/ev2/v2 и ptr3/ev3/v3.
Готово -> DONE. Пофайлово, атомарно, готовое пропускается. ~30 мин CPU, 3 потока.
  python 19_covis_pair.py [--one]   (--one: только оценка объёма на одном файле)
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ["NUMBA_NUM_THREADS"] = "3"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit, prange

from common import parts

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

spec = importlib.util.spec_from_file_location("covis16", str(Path(__file__).resolve().parent / "16_covis.py"))
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)

DATA = r"D:\avitoTech\competition\competition"
OUT = Path(r"D:\avitoTech\feats\covis_pair")
KH = 256
CAP = 3000
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


@njit(parallel=True)
def pairs(hoff, hflat, coff, cflat, indptr, ulist, nusers, cap, nchunks, kh, fill, cnt, ptr, ev, val):
    nf = len(hoff) - 1
    nmax = len(indptr) - 1
    for ch in prange(nchunks):
        head = np.full(nusers, -1, np.int32)
        nxt = np.empty(kh * cap + 1, np.int32)
        eid = np.empty(kh * cap + 1, np.uint8)
        touched = np.empty(kh * cap + 1, np.int32)
        sh = np.zeros(kh, np.float32)
        ce = np.zeros(kh, np.int32)
        tl = np.empty(kh, np.int64)
        for f in range(ch, nf, nchunks):
            nt, ne = 0, 0
            h0, h1 = hoff[f], hoff[f + 1]
            nh = min(h1 - h0, kh)
            for j in range(nh):
                h = hflat[h0 + j]
                sh[j] = 0.0
                if 0 < h < nmax:
                    a, b = indptr[h], indptr[h + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, cap)
                        sh[j] = (n / m) / np.sqrt(n)
                        for k in range(a, a + m):
                            u = ulist[k]
                            if head[u] < 0:
                                touched[nt] = u
                                nt += 1
                            nxt[ne] = head[u]
                            eid[ne] = j
                            head[u] = ne
                            ne += 1
            for q in range(coff[f], coff[f + 1]):
                c = cflat[q]
                ntl = 0
                sc = 0.0
                if 0 < c < nmax:
                    a, b = indptr[c], indptr[c + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, cap)
                        sc = (n / m) / np.sqrt(n)
                        for k in range(a, a + m):
                            e = head[ulist[k]]
                            while e >= 0:
                                j = eid[e]
                                if ce[j] == 0:
                                    tl[ntl] = j
                                    ntl += 1
                                ce[j] += 1
                                e = nxt[e]
                if fill:
                    p = ptr[q]
                    for i in range(ntl):
                        j = tl[i]
                        ev[p + i] = j
                        val[p + i] = np.log1p(1000.0 * ce[j] * sc * sh[j])
                        ce[j] = 0
                else:
                    cnt[q] = ntl
                    for i in range(ntl):
                        ce[tl[i]] = 0
            for i in range(nt):
                head[touched[i]] = -1


def run(ix, hoff, hflat, coff, cflat):
    cnt = np.zeros(len(cflat), np.int32)
    dptr = np.zeros(1, np.int64)
    dev = np.zeros(1, np.uint8)
    dv = np.zeros(1, np.float32)
    pairs(hoff, hflat, coff, cflat, ix.indptr, ix.ulist.astype(np.int64), ix.nusers, CAP, 8, KH, False, cnt, dptr, dev, dv)
    ptr = np.zeros(len(cflat) + 1, np.int64)
    np.cumsum(cnt, out=ptr[1:])
    ev = np.empty(ptr[-1], np.uint8)
    v = np.empty(ptr[-1], np.float32)
    pairs(hoff, hflat, coff, cflat, ix.indptr, ix.ulist.astype(np.int64), ix.nusers, CAP, 8, KH, True, cnt, ptr[:-1], ev, v)
    return ptr, ev, v


def on_rows(ix, f, rows, n_c):
    """Пары для строк rows файла; результат — в индексации всех кандидатов файла: (cnt[n_c], pos[...], ptr, ev, v)."""
    t = pq.read_table(f, columns=["item_id", "history__item_id"])
    coff_full, _ = cv.lists(t.column("item_id"))
    hoff, hflat = cv.lists(t.column("history__item_id"), rows)
    coff, cflat = cv.lists(t.column("item_id"), rows)
    ptr, ev, v = run(ix, hoff, hflat, coff, cflat)
    return cv.flat_positions(coff_full, rows), ptr, ev, v


def merge(n_c, parts_):
    """Склейка результатов по непересекающимся наборам строк в порядке кандидатов файла."""
    cnt = np.zeros(n_c, np.int64)
    for pos, ptr, _, _ in parts_:
        cnt[pos] = np.diff(ptr)
    full = np.zeros(n_c + 1, np.int64)
    np.cumsum(cnt, out=full[1:])
    ev = np.empty(full[-1], np.uint8)
    v = np.empty(full[-1], np.float16)
    for pos, ptr, e, x in parts_:
        ln = np.diff(ptr)
        dst = np.repeat(full[pos], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
        ev[dst] = e
        v[dst] = x.astype(np.float16)
    return full, ev, v


def save(path, **a):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **a)
    os.replace(tmp, path)


def n_cands(f):
    t = pq.read_table(f, columns=["item_id"])
    return int(pc.sum(pc.list_value_length(t.column("item_id"))).as_py())


def main():
    if (OUT / "DONE").exists():
        log("уже готово")
        return
    one = "--one" in sys.argv
    files = {s: parts(DATA, s) for s in ("train", "val", "test")}
    meta = []
    for f in files["train"]:
        t = pq.read_table(f, columns=["user_id", "timestamp"])
        u = t.column("user_id").to_numpy()
        ts = t.column("timestamp").to_numpy()
        meta.append((u, ts, cv.day_of(ts)))
    log("индекс P1 (дни <= 4)")
    ix = cv.Index(meta, files["train"], 4)
    p1 = {}
    tr = files["train"][:1] if one else files["train"]
    tl = time.time()
    for k, f in enumerate(tr):
        if (OUT / "train" / (Path(f).name + ".npz")).exists():
            continue
        rows = np.nonzero((meta[k][2] >= 5) & (meta[k][2] <= 8))[0]
        if len(rows):
            p1[k] = on_rows(ix, f, rows, 0)
        if time.time() - tl > 60:
            log(f"P1: файл {k + 1}/{len(tr)}")
            tl = time.time()
    del ix
    log("индекс P2 (дни <= 8)")
    ix = cv.Index(meta, files["train"], 8)
    tl = time.time()
    tot = 0
    for k, f in enumerate(tr):
        path = OUT / "train" / (Path(f).name + ".npz")
        if path.exists():
            continue
        n_c = n_cands(f)
        rs = [p1.pop(k)] if k in p1 else []
        rows = np.nonzero(meta[k][2] >= 9)[0]
        if len(rows):
            rs.append(on_rows(ix, f, rows, n_c))
        full, ev, v = merge(n_c, rs)
        save(path, ptr=full.astype(np.int64), ev=ev, v=v)
        tot += len(ev)
        if one:
            log(f"файл: кандидатов {n_c:,}, пар {len(ev):,}, на кандидата {len(ev) / n_c:.2f}, доля кандидатов с парой {(np.diff(full) > 0).mean():.3f}; размер {path.stat().st_size / 1e6:.1f} МБ")
            return
        if time.time() - tl > 60:
            log(f"P2: файл {k + 1}/{len(tr)}, пар {tot:,}")
            tl = time.time()
    res2 = {}
    for s in ("val", "test"):
        for f in files[s]:
            n = pq.read_metadata(f).num_rows
            res2[(s, f)] = merge(n_cands(f), [on_rows(ix, f, np.arange(n), 0)])
    log("P2: val/test готовы")
    del ix
    log("индекс P3 (все дни)")
    ix = cv.Index(meta, files["train"], 99)
    for s in ("val", "test"):
        for f in files[s]:
            n = pq.read_metadata(f).num_rows
            p3, e3, v3 = merge(n_cands(f), [on_rows(ix, f, np.arange(n), 0)])
            p2, e2, v2 = res2[(s, f)]
            save(OUT / s / (Path(f).name + ".npz"), ptr2=p2, ev2=e2, v2=v2, ptr3=p3, ev3=e3, v3=v3)
    (OUT / "DONE").write_text("ok")
    log("готово")


if __name__ == "__main__":
    main()
