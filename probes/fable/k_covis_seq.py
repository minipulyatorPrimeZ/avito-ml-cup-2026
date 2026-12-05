#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Последовательный covis (Fable K, 17.11): для каждой пары (кандидат, событие истории j < 256) — соседство товаров в ЧУЖИХ историях.
  N_near(c, h) = число пар позиций (c, h) на расстоянии 1–2 в историях индекса, N_far — на расстоянии 3–8 (в обе стороны);
  значение = log1p(1000 * N / sqrt((n_c + 5)(n_h + 5))), n — число вхождений товара в истории того же индекса.
Индекс: одна история на пользователя — его последняя лента в окне (как 16_covis.Index; user_id 0 — одна история).
Причинность как у covis: P1 = дни 0–4, P2 = 0–8, P3 = всё.
  train: лента дня 5–8 -> P1, дня >= 9 -> P2, дня <= 4 -> нет пар; val/test: набор 2 -> P2, набор 3 -> P3.
Выход: D:\\avitoTech\\feats\\covis_seq\\{train,val,test}\\<файл>.npz
  train: ptr (int64, n_cand+1), ev (uint8, номер события от новых к старым), vn, vf (float16);  val/test: ptr2/ev2/vn2/vf2 и ptr3/ev3/vn3/vf3.
  Если товар стоит в истории несколько раз — значение у каждого его события (как у covis_pair).
Готово -> DONE. Пофайлово, атомарно, готовое пропускается; частичные результаты P1 / P2 лежат в _p1, _p2 (переживают обрыв).

  python k_covis_seq.py                 всё (512 train + val + test), затем DONE
  python k_covis_seq.py --oof           только 32 OOF-файла train (индекс % 16 == 0); DONE не пишется
  python k_covis_seq.py --only val      только val (P2 и P3)        [--only train|val|test, через запятую]
  python k_covis_seq.py --nfiles 2      первые 2 файла train (тест)
  python k_covis_seq.py --val2 D:\\avitoTech\\val2    ленты val2/val3 (дни 11–13) по индексу P2 -> <val2>\\covis_seq\\train\\<файл>.npz, DONE
  --threads 3 (потоки numba), --out <папка>, --anon (все анонимные ленты — отдельные истории индекса; только для сверки с h11)
"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--oof", action="store_true")
_ap.add_argument("--only", default="train,val,test")
_ap.add_argument("--nfiles", type=int, default=0)
_ap.add_argument("--val2", default="")
_ap.add_argument("--threads", type=int, default=3)
_ap.add_argument("--out", default=r"D:\avitoTech\feats\covis_seq")
_ap.add_argument("--anon", action="store_true")
_ap.add_argument("--heartbeat", type=int, default=120)
ARGS = _ap.parse_args() if __name__ == "__main__" else _ap.parse_args([])
os.environ["NUMBA_NUM_THREADS"] = str(ARGS.threads)

COMP = Path(r"D:\avitoTech\competition")
sys.path.insert(0, str(COMP))
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit, prange

from common import parts

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:
        pass

spec = importlib.util.spec_from_file_location("covis16", str(COMP / "16_covis.py"))
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)

DATA = r"D:\avitoTech\competition\competition"
OUT = Path(ARGS.out)
KH = 256       # событий истории
CAP = 3000     # подвыборка вхождений кандидата в индекс (равномерно по списку, счёт домножается на n / m)
SEP = 8        # нулей между историями в плоском массиве = максимальное расстояние
NEAR = 2
TS = 1024      # размер хэш-таблицы товаров истории ленты (>= 2 * KH, степень двойки)
t0 = time.time()
_hb = [time.time()]


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)
    _hb[0] = time.time()


def beat(*a):
    if time.time() - _hb[0] > ARGS.heartbeat:
        log(*a)


@njit
def _invert(flat, nmax):
    cnt = np.zeros(nmax + 1, np.int64)
    for p in range(len(flat)):
        x = flat[p]
        if x > 0:
            cnt[x] += 1
    indptr = np.zeros(nmax + 1, np.int64)
    s = 0
    for i in range(nmax):
        indptr[i] = s
        s += cnt[i]
    indptr[nmax] = s
    posl = np.empty(s, np.int32)
    cur = indptr[:nmax].copy()
    for p in range(len(flat)):
        x = flat[p]
        if x > 0:
            posl[cur[x]] = p
            cur[x] += 1
    return indptr, posl


class SeqIndex:
    """Плоский массив историй (последняя лента каждого пользователя с днём <= dmax), между историями SEP нулей;
    обратный индекс: товар -> позиции в плоском массиве (по возрастанию)."""

    def __init__(self, meta, files, dmax, anon=False):
        self.dmax = dmax
        us, tss, fi, ri = [], [], [], []
        for k, (u, ts, d) in enumerate(meta):
            idx = np.nonzero(d <= dmax)[0]
            us.append(u[idx]); tss.append(ts[idx]); fi.append(np.full(len(idx), k, np.int32)); ri.append(idx)
        us, tss, fi, ri = map(np.concatenate, (us, tss, fi, ri))
        o = np.lexsort((tss, us))
        last = np.zeros(len(us), bool)
        last[o[np.r_[us[o][1:] != us[o][:-1], True]]] = True
        if anon:
            last |= us == 0
        fsel, rsel = fi[last], ri[last]
        self.nusers = int(last.sum())
        self.maxday = -1
        order = np.argsort(fsel, kind="stable")
        fsel, rsel = fsel[order], rsel[order]
        bounds = np.searchsorted(fsel, np.arange(len(files) + 1))
        chunks = [np.zeros(SEP, np.int32)]
        for k, f in enumerate(files):
            a, b = bounds[k], bounds[k + 1]
            if a == b:
                continue
            assert int(meta[k][2][rsel[a:b]].max()) <= dmax          # причинность: в индексе только ленты окна
            self.maxday = max(self.maxday, int(meta[k][2][rsel[a:b]].max()))
            col = pq.read_table(f, columns=["history__item_id"]).column("history__item_id").combine_chunks()
            col = pc.list_slice(col.take(pa.array(np.sort(rsel[a:b]))), 0, KH)
            off, flat = cv.lists(col)
            ln = np.diff(off)
            # вставить SEP нулей после каждой истории
            dst = np.arange(len(flat)) + np.repeat(np.arange(len(ln)) * SEP, ln)
            buf = np.zeros(len(flat) + len(ln) * SEP, np.int32)
            buf[dst] = np.maximum(flat, 0).astype(np.int32)
            chunks.append(buf)
            beat(f"индекс дни <= {dmax}: файл {k + 1}/{len(files)}")
        self.flat = np.concatenate(chunks)
        del chunks
        assert len(self.flat) < 2 ** 31 - 1
        self.nmax = int(self.flat.max()) + 1
        self.indptr, self.posl = _invert(self.flat, self.nmax)
        log(f"индекс дни <= {dmax} (макс. день лент {self.maxday}): историй {self.nusers:,}, событий {len(self.posl):,}, "
            f"товаров {int((np.diff(self.indptr) > 0).sum()):,}, память {(self.flat.nbytes + self.posl.nbytes + self.indptr.nbytes) / 1e9:.1f} ГБ")


@njit(parallel=True)
def pairs(hoff, hflat, coff, cflat, flat, indptr, posl, cap, nchunks, kh, fill, cnt, ptr, ev, vn, vf):
    nf = len(hoff) - 1
    nmax = len(indptr) - 1
    for ch in prange(nchunks):
        tkey = np.full(TS, -1, np.int64)       # хэш: товар истории -> номер уникального товара
        tval = np.zeros(TS, np.int32)
        used = np.empty(kh, np.int32)          # занятые ячейки хэша
        us = np.full(kh, -1, np.int32)         # событие j -> номер уникального товара (или -1)
        an = np.zeros(kh, np.float32)          # near / far по уникальным товарам истории (для текущего кандидата)
        af = np.zeros(kh, np.float32)
        nrm = np.zeros(kh, np.float32)         # 1 / sqrt(n_h + 5)
        tl = np.empty(kh, np.int32)
        for f in range(ch, nf, nchunks):
            h0 = hoff[f]
            nh = min(hoff[f + 1] - h0, kh)
            nu = 0
            for j in range(nh):
                h = hflat[h0 + j]
                us[j] = -1
                if 0 < h < nmax and indptr[h + 1] > indptr[h]:
                    s = (h * 2654435761) & (TS - 1)
                    while tkey[s] >= 0 and tkey[s] != h:
                        s = (s + 1) & (TS - 1)
                    if tkey[s] < 0:
                        tkey[s] = h
                        tval[s] = nu
                        used[nu] = s
                        nrm[nu] = 1.0 / np.sqrt(indptr[h + 1] - indptr[h] + 5.0)
                        nu += 1
                    us[j] = tval[s]
            for q in range(coff[f], coff[f + 1]):
                c = cflat[q]
                ntl = 0
                sc = 0.0
                if nu > 0 and 0 < c < nmax:
                    a = indptr[c]
                    n = indptr[c + 1] - a
                    if n > 0:
                        m = min(n, cap)
                        w = np.float32(n / m)
                        sc = 1000.0 / np.sqrt(n + 5.0)
                        for i in range(m):
                            p = posl[a + (i * n) // m]
                            for d in range(1, SEP + 1):
                                for sg in range(2):
                                    x = flat[p - d] if sg == 0 else flat[p + d]
                                    if x > 0 and x != c:
                                        s = (x * 2654435761) & (TS - 1)
                                        while tkey[s] >= 0 and tkey[s] != x:
                                            s = (s + 1) & (TS - 1)
                                        if tkey[s] >= 0:
                                            u = tval[s]
                                            if an[u] == 0.0 and af[u] == 0.0:
                                                tl[ntl] = u
                                                ntl += 1
                                            if d <= NEAR:
                                                an[u] += w
                                            else:
                                                af[u] += w
                k = 0
                if ntl > 0:
                    if fill:
                        p0 = ptr[q]
                    for j in range(nh):
                        u = us[j]
                        if u >= 0 and (an[u] > 0.0 or af[u] > 0.0):
                            if fill:
                                ev[p0 + k] = j
                                vn[p0 + k] = np.log1p(an[u] * sc * nrm[u])
                                vf[p0 + k] = np.log1p(af[u] * sc * nrm[u])
                            k += 1
                    for i in range(ntl):
                        an[tl[i]] = 0.0
                        af[tl[i]] = 0.0
                if not fill:
                    cnt[q] = k
            for i in range(nu):
                tkey[used[i]] = -1


def run(ix, hoff, hflat, coff, cflat):
    cnt = np.zeros(len(cflat), np.int32)
    d64 = np.zeros(1, np.int64)
    d8 = np.zeros(1, np.uint8)
    d32 = np.zeros(1, np.float32)
    pairs(hoff, hflat, coff, cflat, ix.flat, ix.indptr, ix.posl, CAP, 8, KH, False, cnt, d64, d8, d32, d32)
    ptr = np.zeros(len(cflat) + 1, np.int64)
    np.cumsum(cnt, out=ptr[1:])
    ev = np.empty(ptr[-1], np.uint8)
    vn = np.empty(ptr[-1], np.float32)
    vf = np.empty(ptr[-1], np.float32)
    pairs(hoff, hflat, coff, cflat, ix.flat, ix.indptr, ix.posl, CAP, 8, KH, True, cnt, ptr[:-1], ev, vn, vf)
    return ptr, ev, vn, vf


def on_rows(ix, f, rows):
    """Пары для строк rows файла: (позиции кандидатов в файле, ptr, ev, vn, vf, всего кандидатов в файле)."""
    t = pq.read_table(f, columns=["item_id", "history__item_id"])
    coff_full, _ = cv.lists(t.column("item_id"))
    hoff, hflat = cv.lists(t.column("history__item_id"), rows)
    coff, cflat = cv.lists(t.column("item_id"), rows)
    ptr, ev, vn, vf = run(ix, hoff, hflat, coff, cflat)
    return cv.flat_positions(coff_full, rows), ptr, ev, vn, vf, int(coff_full[-1])


def merge(n_c, parts_):
    """Склейка результатов по непересекающимся наборам строк в порядке кандидатов файла."""
    cnt = np.zeros(n_c, np.int64)
    for pos, ptr, _, _, _ in parts_:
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


def load_meta(files):
    meta = []
    for f in files:
        t = pq.read_table(f, columns=["user_id", "timestamp"])
        ts = t.column("timestamp").to_numpy()
        meta.append((t.column("user_id").to_numpy(), ts, cv.day_of(ts)))
    return meta


def main():
    a = ARGS
    train = parts(DATA, "train")
    if a.val2:
        v2 = Path(a.val2)
        out = v2 / "covis_seq"
        if (out / "DONE").exists():
            log("уже готово")
            return
        vf_ = sorted((v2 / "train" / "impressions").glob("*.parquet"))
        todo = [f for f in vf_ if not (out / "train" / (f.name + ".npz")).exists()]
        if todo:
            ix = SeqIndex(load_meta(train), train, 8, a.anon)
            for k, f in enumerate(todo):
                d = cv.day_of(pq.read_table(f, columns=["timestamp"]).column("timestamp").to_numpy())
                assert d.min() >= 9, "val2: ожидаются ленты дней >= 9 (индекс P2)"
                pos, ptr, ev, vn, vf, n_c = on_rows(ix, f, np.arange(len(d)))
                full, ev, vn, vf = merge(n_c, [(pos, ptr, ev, vn, vf)])
                save(out / "train" / (f.name + ".npz"), ptr=full, ev=ev, vn=vn, vf=vf)
                beat(f"val2: файл {k + 1}/{len(todo)}")
        (out / "DONE").write_text("ok")
        log("готово (val2)")
        return
    if (OUT / "DONE").exists():
        log("уже готово")
        return
    only = set(a.only.split(","))
    tr = []
    if "train" in only:
        tr = [(k, f) for k, f in enumerate(train)]
        if a.oof:
            tr = [x for x in tr if x[0] % 16 == 0]
        if a.nfiles:
            tr = tr[:a.nfiles]
    ev_files = [(s, f) for s in ("val", "test") if s in only for f in parts(DATA, s)]
    partial = a.oof or a.nfiles or only != {"train", "val", "test"}
    meta = load_meta(train)
    log(f"train: файлов к расчёту {len(tr)}, val/test: {len(ev_files)}")
    fin = lambda f: OUT / "train" / (f.name + ".npz")
    p1f = lambda f: OUT / "_p1" / (f.name + ".npz")
    p2f = lambda s, f: OUT / "_p2" / s / (f.name + ".npz")
    efin = lambda s, f: OUT / s / (f.name + ".npz")

    # --- P1: строки train дней 5–8
    need = [(k, f) for k, f in tr if not fin(f).exists() and not p1f(f).exists()]
    if need:
        ix = SeqIndex(meta, train, 4, a.anon)
        for i, (k, f) in enumerate(need):
            rows = np.nonzero((meta[k][2] >= 5) & (meta[k][2] <= 8))[0]
            pos, ptr, ev, vn, vf, _ = on_rows(ix, f, rows)
            save(p1f(f), pos=pos, ptr=ptr, ev=ev, vn=vn.astype(np.float16), vf=vf.astype(np.float16))
            beat(f"P1: файл {i + 1}/{len(need)}")
        del ix
    # --- P2: строки train дней >= 9, склейка; val/test набор 2
    need = [(k, f) for k, f in tr if not fin(f).exists()]
    need_e = [(s, f) for s, f in ev_files if not efin(s, f).exists() and not p2f(s, f).exists()]
    if need or need_e:
        ix = SeqIndex(meta, train, 8, a.anon)
        tot = 0
        for i, (k, f) in enumerate(need):
            z = np.load(p1f(f))
            rs = [(z["pos"], z["ptr"], z["ev"], z["vn"], z["vf"])]
            rows = np.nonzero(meta[k][2] >= 9)[0]
            pos, ptr, ev, vn, vf, n_c = on_rows(ix, f, rows)
            rs.append((pos, ptr, ev, vn, vf))
            full, ev, vn, vf = merge(n_c, rs)
            save(fin(f), ptr=full, ev=ev, vn=vn, vf=vf)
            tot += len(ev)
            beat(f"P2: файл {i + 1}/{len(need)}, пар {tot:,}")
        for i, (s, f) in enumerate(need_e):
            n = pq.read_metadata(f).num_rows
            pos, ptr, ev, vn, vf, n_c = on_rows(ix, f, np.arange(n))
            full, ev, vn, vf = merge(n_c, [(pos, ptr, ev, vn, vf)])
            save(p2f(s, f), ptr2=full, ev2=ev, vn2=vn, vf2=vf)
            beat(f"P2: {s} {i + 1}/{len(need_e)}")
        del ix
        log("P2 готов")
    # --- P3: val/test набор 3
    need_e = [(s, f) for s, f in ev_files if not efin(s, f).exists()]
    if need_e:
        ix = SeqIndex(meta, train, 99, a.anon)
        for i, (s, f) in enumerate(need_e):
            n = pq.read_metadata(f).num_rows
            pos, ptr, ev, vn, vf, n_c = on_rows(ix, f, np.arange(n))
            full, ev, vn, vf = merge(n_c, [(pos, ptr, ev, vn, vf)])
            z = np.load(p2f(s, f))
            save(efin(s, f), ptr2=z["ptr2"], ev2=z["ev2"], vn2=z["vn2"], vf2=z["vf2"], ptr3=full, ev3=ev, vn3=vn, vf3=vf)
            beat(f"P3: {s} {i + 1}/{len(need_e)}")
        del ix
    if not partial:
        ok = all(fin(f).exists() for f in train) and all(efin(s, f).exists() for s, f in ev_files)
        assert ok, "не все файлы готовы"
        for d in (OUT / "_p1", OUT / "_p2" / "val", OUT / "_p2" / "test", OUT / "_p2"):
            if d.exists():
                for p in d.glob("*.npz"):
                    p.unlink()
                d.rmdir()
        (OUT / "DONE").write_text("ok")
    log("готово" + (" (частичный запуск, DONE не пишется)" if partial else ""))


if __name__ == "__main__":
    main()
