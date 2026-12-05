#!/usr/bin/env python3
"""Последовательный covis (17.11, рецепт Fable H): для каждой ПАРЫ (кандидат c, событие истории h_j) — сколько чужих историй, где c и h стоят РЯДОМ:
  near = на расстоянии 1–2 позиций (одна сессия, «смотрят вместе»), far = 3–8 позиций.
Значение: log1p(1000 · N / sqrt((n_c + 5)(n_h + 5))), n — число вхождений товара в истории индекса (с поправкой на выборку CAP).
Индексы и причинность — как у covis (16_covis.py): одна история на пользователя — его ПОСЛЕДНЯЯ лента в окне; P1 = дни 0–4, P2 = 0–8, P3 = все.
  train: лента дня 5–8 -> P1, дня >= 9 -> P2, дня <= 4 -> пар нет; val/test: окно 2 -> P2, окно 3 -> P3.
Выход: D:\\avitoTech\\feats\\covis_seq\\{train,val,test}\\<файл>.npz
  ptr (int64, n_cand+1), ev (uint8, номер события от новых к старым), vn, vf (float16);  val/test: ptr2/ev2/vn2/vf2 и ptr3/ev3/vn3/vf3.
Готово -> DONE. Пофайлово, атомарно, готовое пропускается; строка прогресса раз в минуту; низкий приоритет, 3 потока numba.
  python 19b_covis_seq.py [--one]   (--one: только оценка на одном файле train)
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ["NUMBA_NUM_THREADS"] = "3"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit, prange

from common import parts

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:  # noqa: BLE001
    pass

spec = importlib.util.spec_from_file_location("covis16", str(Path(__file__).resolve().parent / "16_covis.py"))
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)

DATA = r"D:\avitoTech\competition\competition"
OUT = Path(r"D:\avitoTech\feats\covis_seq")
KH = 256          # событий истории ленты-запроса
KI = 256          # событий истории в индексе
CAP = 3000        # вхождений товара, которые просматриваем (выборка по случайному номеру пользователя)
NEAR, FAR = 2, 8
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


class SeqIndex:
    """Вхождения товаров с позициями в последних историях пользователей окна: item -> [(user, pos)], сортировка по случайному номеру пользователя."""

    def __init__(self, meta, files, dmax):
        us, tss, fi, ri = [], [], [], []
        for k, (u, ts, d) in enumerate(meta):
            idx = np.nonzero(d <= dmax)[0]
            us.append(u[idx]); tss.append(ts[idx]); fi.append(np.full(len(idx), k, np.int32)); ri.append(idx)
        us, tss, fi, ri = map(np.concatenate, (us, tss, fi, ri))
        o = np.lexsort((tss, us))
        last = np.r_[us[o][1:] != us[o][:-1], True]
        sel = o[last]
        self.nusers = len(sel)
        uidx = np.random.default_rng(0).permutation(self.nusers).astype(np.int64)
        fsel, rsel = fi[sel], ri[sel]
        order = np.argsort(fsel, kind="stable")
        fsel, rsel, uidx = fsel[order], rsel[order], uidx[order]
        bounds = np.searchsorted(fsel, np.arange(len(files) + 1))
        keys = []
        for k, f in enumerate(files):
            a, b = bounds[k], bounds[k + 1]
            if a == b:
                continue
            col = pq.read_table(f, columns=["history__item_id"]).column("history__item_id").combine_chunks()
            col = pc.list_slice(col.take(pa.array(rsel[a:b])), 0, KI)
            off, flat = cv.lists(col)
            ln = np.diff(off)
            u = np.repeat(uidx[a:b], ln)
            pos = np.arange(len(flat), dtype=np.int64) - np.repeat(off[:-1], ln)
            m = flat > 0
            keys.append((flat[m] << 31) | (u[m] << 9) | pos[m])
        key = np.concatenate(keys)
        del keys
        key.sort()
        items = key >> 31
        self.ulist = ((key >> 9) & ((1 << 22) - 1)).astype(np.int32)
        self.plist = (key & 511).astype(np.int16)
        del key
        self.nmax = int(items.max()) + 1
        cnt = np.bincount(items, minlength=self.nmax)
        del items
        self.indptr = np.zeros(self.nmax + 1, np.int64)
        np.cumsum(cnt, out=self.indptr[1:])
        self.cnt = cnt.astype(np.float32)
        assert self.nusers < (1 << 22)
        log(f"индекс дни <= {dmax}: пользователей {self.nusers:,}, вхождений {len(self.ulist):,}, товаров {int((cnt > 0).sum()):,}")


@njit(parallel=True)
def seqpairs(hoff, hflat, coff, cflat, indptr, ulist, plist, icnt, nusers, cap, nchunks, kh, fill, cnt, ptr, ev, vn, vf):
    nf = len(hoff) - 1
    nmax = len(indptr) - 1
    for ch in prange(nchunks):
        head = np.full(nusers, -1, np.int32)
        nxt = np.empty(kh * cap + 1, np.int32)
        ej = np.empty(kh * cap + 1, np.int16)
        ep = np.empty(kh * cap + 1, np.int16)
        touched = np.empty(kh * cap + 1, np.int32)
        cn = np.zeros(kh, np.float32)
        cfar = np.zeros(kh, np.float32)
        sh = np.zeros(kh, np.float32)       # поправка на выборку вхождений h
        nh_ = np.zeros(kh, np.float32)      # вхождений h в индексе
        tl = np.empty(kh, np.int64)
        for f in range(ch, nf, nchunks):
            nt, ne = 0, 0
            h0, h1 = hoff[f], hoff[f + 1]
            nh = min(h1 - h0, kh)
            for j in range(nh):
                h = hflat[h0 + j]
                sh[j] = 0.0
                nh_[j] = 0.0
                if 0 < h < nmax:
                    a, b = indptr[h], indptr[h + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, cap)
                        sh[j] = n / m
                        nh_[j] = icnt[h]
                        for k in range(a, a + m):
                            u = ulist[k]
                            if head[u] < 0:
                                touched[nt] = u
                                nt += 1
                            nxt[ne] = head[u]
                            ej[ne] = j
                            ep[ne] = plist[k]
                            head[u] = ne
                            ne += 1
            for q in range(coff[f], coff[f + 1]):
                c = cflat[q]
                ntl = 0
                sc = 0.0
                nc_ = 0.0
                if 0 < c < nmax:
                    a, b = indptr[c], indptr[c + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, cap)
                        sc = n / m
                        nc_ = icnt[c]
                        for k in range(a, a + m):
                            pc_ = plist[k]
                            e = head[ulist[k]]
                            while e >= 0:
                                d = abs(np.int32(pc_) - np.int32(ep[e]))
                                if d >= 1 and d <= 8:
                                    j = ej[e]
                                    if cn[j] == 0.0 and cfar[j] == 0.0:
                                        tl[ntl] = j
                                        ntl += 1
                                    if d <= 2:
                                        cn[j] += 1.0
                                    else:
                                        cfar[j] += 1.0
                                e = nxt[e]
                if fill:
                    p = ptr[q]
                    for i in range(ntl):
                        j = tl[i]
                        den = np.sqrt((nc_ + 5.0) * (nh_[j] + 5.0))
                        ev[p + i] = j
                        vn[p + i] = np.log1p(1000.0 * cn[j] * sc * sh[j] / den)
                        vf[p + i] = np.log1p(1000.0 * cfar[j] * sc * sh[j] / den)
                        cn[j] = 0.0
                        cfar[j] = 0.0
                else:
                    cnt[q] = ntl
                    for i in range(ntl):
                        cn[tl[i]] = 0.0
                        cfar[tl[i]] = 0.0
            for i in range(nt):
                head[touched[i]] = -1


def run(ix, hoff, hflat, coff, cflat):
    cnt = np.zeros(len(cflat), np.int32)
    d64, d8, d32 = np.zeros(1, np.int64), np.zeros(1, np.uint8), np.zeros(1, np.float32)
    args = (ix.indptr, ix.ulist, ix.plist, ix.cnt, ix.nusers, CAP, 8, KH)
    seqpairs(hoff, hflat, coff, cflat, *args, False, cnt, d64, d8, d32, d32)
    ptr = np.zeros(len(cflat) + 1, np.int64)
    np.cumsum(cnt, out=ptr[1:])
    ev = np.empty(ptr[-1], np.uint8)
    vn = np.empty(ptr[-1], np.float32)
    vf = np.empty(ptr[-1], np.float32)
    seqpairs(hoff, hflat, coff, cflat, *args, True, cnt, ptr[:-1], ev, vn, vf)
    return ptr, ev, vn, vf


def on_rows(ix, f, rows):
    t = pq.read_table(f, columns=["item_id", "history__item_id"])
    coff_full, _ = cv.lists(t.column("item_id"))
    hoff, hflat = cv.lists(t.column("history__item_id"), rows)
    coff, cflat = cv.lists(t.column("item_id"), rows)
    ptr, ev, vn, vf = run(ix, hoff, hflat, coff, cflat)
    return cv.flat_positions(coff_full, rows), ptr, ev, vn, vf


def merge(n_c, parts_):
    cnt = np.zeros(n_c, np.int64)
    for pos, ptr, *_ in parts_:
        cnt[pos] = np.diff(ptr)
    full = np.zeros(n_c + 1, np.int64)
    np.cumsum(cnt, out=full[1:])
    ev = np.empty(full[-1], np.uint8)
    vn = np.empty(full[-1], np.float16)
    vf = np.empty(full[-1], np.float16)
    for pos, ptr, e, a, b in parts_:
        ln = np.diff(ptr)
        dst = np.repeat(full[pos], ln) + (np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln))
        ev[dst] = e
        vn[dst] = a.astype(np.float16)
        vf[dst] = b.astype(np.float16)
    return full, ev, vn, vf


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
        ts = t.column("timestamp").to_numpy()
        meta.append((t.column("user_id").to_numpy(), ts, cv.day_of(ts)))
    tr = files["train"][:1] if one else files["train"]
    log("индекс P1 (дни <= 4)")
    ix = SeqIndex(meta, files["train"], 4)
    p1 = {}
    tl = time.time()
    for k, f in enumerate(tr):
        if (OUT / "train" / (Path(f).name + ".npz")).exists():
            continue
        rows = np.nonzero((meta[k][2] >= 5) & (meta[k][2] <= 8))[0]
        if len(rows):
            p1[k] = on_rows(ix, f, rows)
        if time.time() - tl > 60:
            log(f"P1: файл {k + 1}/{len(tr)}")
            tl = time.time()
    del ix
    log("индекс P2 (дни <= 8)")
    ix = SeqIndex(meta, files["train"], 8)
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
            rs.append(on_rows(ix, f, rows))
        full, ev, vn, vf = merge(n_c, rs)
        save(path, ptr=full, ev=ev, vn=vn, vf=vf)
        tot += len(ev)
        if one:
            pn = (np.diff(full) > 0).mean()
            log(f"файл: кандидатов {n_c:,}, пар {len(ev):,} ({len(ev) / n_c:.2f} на кандидата), доля кандидатов с парой {pn:.3f}; "
                f"near > 0 у {(vn > 0).mean():.3f} пар; размер {path.stat().st_size / 1e6:.1f} МБ")
            return
        if time.time() - tl > 60:
            log(f"P2: файл {k + 1}/{len(tr)}, пар {tot:,}")
            tl = time.time()
    res2 = {}
    for s in ("val", "test"):
        for f in files[s]:
            n = pq.read_metadata(f).num_rows
            res2[(s, f)] = merge(n_cands(f), [on_rows(ix, f, np.arange(n))])
    log("P2: val/test готовы")
    del ix
    log("индекс P3 (все дни)")
    ix = SeqIndex(meta, files["train"], 99)
    for s in ("val", "test"):
        for f in files[s]:
            n = pq.read_metadata(f).num_rows
            p3, e3, a3, b3 = merge(n_cands(f), [on_rows(ix, f, np.arange(n))])
            p2, e2, a2, b2 = res2[(s, f)]
            save(OUT / s / (Path(f).name + ".npz"), ptr2=p2, ev2=e2, vn2=a2, vf2=b2, ptr3=p3, ev3=e3, vn3=a3, vf3=b3)
    (OUT / "DONE").write_text("ok")
    log("готово")


if __name__ == "__main__":
    main()
