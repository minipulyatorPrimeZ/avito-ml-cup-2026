#!/usr/bin/env python3
"""Коллаборативный признак «товар–товар» (08.11): совместная встречаемость товаров в историях train.

U(x) = пользователи train, у которых товар x есть в истории их ПОСЛЕДНЕЙ ленты (до 256 событий) в окне индекса.
Для кандидата c ленты с историей h_1..h_H (от новых к старым):
  cv30  = sum_{j<=30}  |U(h_j) & U(c)| / sqrt(|U(h_j)| |U(c)|)   (сумма косинусов по последним 30 событиям)
  cv256 = то же по всей истории;  nU = |U(c)| на 1 млн пользователей индекса.
Проба (covis_probe, дальний режим, post-hoc к far_e3): +0.0018, одинаково на обеих половинах val и в оба дня.

Индексы без утечки (как istat): P1 = дни 0–4 (A), P2 = дни 0–8 (A+B), P3 = все дни train (A+B+C).
  train: лента дня 5–8 -> P1, дня >= 11 -> P2, дня <= 4 -> нет индекса (флаг 0);
  val/test: окно 2 -> P2 («дальний val»), окно 3 -> P3.
Выход:
  для сети  D:\\avitoTech\\feats\\covis_nn\\{train,val,test}\\<файл>.npz — строки = кандидаты файла по порядку,
            [log1p(1000 cv30), log1p(1000 cv256), log1p(nU), флаг]; train: x; val/test: x2, x3;
  для стека D:\\avitoTech\\feats\\covis\\{train,val,test}\\<файл>.parquet (файлы feats\\<split>; val/test — окно 3):
            cv30, cv256, cv_nu, cv_has, cv256_z (z в ленте), cv256_rk (доля ленты с большим cv256).
Готово -> D:\\avitoTech\\feats\\covis_nn\\DONE (повторный запуск ничего не делает). ~20–30 мин CPU, 4 потока.
  python 16_covis.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import parts  # noqa: E402

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

DATA = r"D:\avitoTech\competition\competition"
FEATS = Path(r"D:\avitoTech\feats")
OUT_NN = FEATS / "covis_nn"
OUT_ST = FEATS / "covis"
K = 256        # событий истории train-пользователя в индексе
KH1 = 30       # событий истории ленты для cv30
KH2 = 256      # ... для cv256
CAP = 3000     # подвыборка длинных списков пользователей (несмещённая: номера пользователей случайны)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


def day_of(ts):
    return (np.asarray(ts).astype(np.int64) + 3 * 3600) // 86400 - 20702


@njit(parallel=True)
def score_feeds(hp, hi, cp, ci, indptr, ulist, nusers, cap, nchunks, kh1, kh2, out1, out2):
    nf = len(hp) - 1
    nmax = len(indptr) - 1
    for ch in prange(nchunks):
        w = np.zeros(nusers, np.float32)
        touched = np.empty(cap * kh2 + 1, np.int64)
        for f in range(ch, nf, nchunks):
            nt = 0
            h0, h1 = hp[f], hp[f + 1]
            nh = min(h1 - h0, kh2)
            for j in range(nh):
                h = hi[h0 + j]
                if 0 < h < nmax:
                    a, b = indptr[h], indptr[h + 1]
                    n = b - a
                    if n > 0:
                        m = min(n, cap)
                        sc = (n / m) / np.sqrt(n)
                        for k in range(a, a + m):
                            u = ulist[k]
                            if w[u] == 0.0:
                                touched[nt] = u
                                nt += 1
                            w[u] += sc
                last = (j == nh - 1)
                if j == kh1 - 1 or last:
                    for q in range(cp[f], cp[f + 1]):
                        c = ci[q]
                        s = 0.0
                        if 0 < c < nmax:
                            a, b = indptr[c], indptr[c + 1]
                            n = b - a
                            if n > 0:
                                m = min(n, cap)
                                for k in range(a, a + m):
                                    s += w[ulist[k]]
                                s *= (n / m) / np.sqrt(n)
                        if j <= kh1 - 1:
                            out1[q] = s
                        if last:
                            out2[q] = s
            for k in range(nt):
                w[touched[k]] = 0.0


def lists(col, rows=None):
    """list-колонка -> (смещения int64 от 0, плоские значения int64; null -> 0)."""
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if rows is not None:
        a = a.take(pa.array(rows))
    ln = pc.fill_null(pc.list_value_length(a), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    off = np.zeros(len(ln) + 1, np.int64)
    np.cumsum(ln, out=off[1:])
    flat = pc.fill_null(pc.list_flatten(a), 0).to_numpy(zero_copy_only=False).astype(np.int64)
    return off, flat


class Index:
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
            col = pc.list_slice(col.take(pa.array(rsel[a:b])), 0, K)
            off, flat = lists(col)
            u = np.repeat(uidx[a:b], np.diff(off))
            m = flat > 0
            keys.append(flat[m] * 4_000_000 + u[m])
        key = np.concatenate(keys)
        del keys
        key = np.unique(key)
        items = (key // 4_000_000).astype(np.int64)
        self.ulist = (key % 4_000_000).astype(np.int32)
        del key
        self.nmax = int(items.max()) + 1
        cnt = np.bincount(items, minlength=self.nmax)
        del items
        self.indptr = np.zeros(self.nmax + 1, np.int64)
        np.cumsum(cnt, out=self.indptr[1:])
        self.cnt = cnt.astype(np.int32)
        log(f"индекс дни <= {dmax}: пользователей {self.nusers:,}, пар {len(self.ulist):,}, "
            f"товаров {int((cnt > 0).sum()):,}")

    def score(self, hoff, hflat, coff, cflat):
        o1 = np.zeros(len(cflat), np.float32)
        o2 = np.zeros(len(cflat), np.float32)
        score_feeds(hoff, hflat, coff, cflat, self.indptr, self.ulist, self.nusers, CAP, 8, KH1, KH2, o1, o2)
        ok = (cflat > 0) & (cflat < self.nmax)
        nu = np.where(ok, self.cnt[np.where(ok, cflat, 0)], 0).astype(np.float32) * (1e6 / self.nusers)
        x = np.zeros((len(cflat), 4), np.float32)
        x[:, 0] = np.log1p(1000 * o1)
        x[:, 1] = np.log1p(1000 * o2)
        x[:, 2] = np.log1p(nu)
        x[:, 3] = 1.0
        return x


def flat_positions(coff, rows):
    """Позиции кандидатов строк rows в плоском массиве кандидатов файла."""
    ln = coff[rows + 1] - coff[rows]
    start = np.repeat(coff[rows], ln)
    within = np.arange(int(ln.sum())) - np.repeat(np.cumsum(ln) - ln, ln)
    return start + within


def score_file(ix, f, rows):
    t = pq.read_table(f, columns=["item_id", "history__item_id"])
    coff_full, _ = lists(t.column("item_id"))
    hoff, hflat = lists(t.column("history__item_id"), rows)
    coff, cflat = lists(t.column("item_id"), rows)
    return flat_positions(coff_full, rows), ix.score(hoff, hflat, coff, cflat), int(coff_full[-1])


def save_npz(path, **arrs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **{k: v.astype(np.float16) for k, v in arrs.items()})
    os.replace(tmp, path)


def main():
    if (OUT_NN / "DONE").exists():
        log("уже готово:", OUT_NN / "DONE")
        return
    files = {s: parts(DATA, s) for s in ("train", "val", "test")}
    meta = []
    for f in files["train"]:
        t = pq.read_table(f, columns=["user_id", "timestamp"])
        u = t.column("user_id").to_numpy()
        ts = t.column("timestamp").to_numpy()
        meta.append((u, ts, day_of(ts)))
    log(f"train: {sum(len(m[0]) for m in meta):,} лент")
    tr_x = [None] * len(files["train"])
    ev = {(s, w): [None] * len(files[s]) for s in ("val", "test") for w in (2, 3)}

    # P1 -> ленты train дней 5–8
    ix = Index(meta, files["train"], 4)
    for k, f in enumerate(files["train"]):
        d = meta[k][2]
        t = pq.read_table(f, columns=["item_id"])
        n_c = int(pc.sum(pc.list_value_length(t.column("item_id"))).as_py())
        tr_x[k] = np.zeros((n_c, 4), np.float16)
        rows = np.nonzero((d >= 5) & (d <= 8))[0]
        if len(rows):
            pos, x, _ = score_file(ix, f, rows)
            tr_x[k][pos] = x
        if k % 64 == 0:
            log(f"P1: файл {k}/{len(files['train'])}")
    del ix
    # P2 -> ленты train дней >= 9, val/test окно 2
    ix = Index(meta, files["train"], 8)
    for k, f in enumerate(files["train"]):
        rows = np.nonzero(meta[k][2] >= 9)[0]
        if len(rows):
            pos, x, _ = score_file(ix, f, rows)
            tr_x[k][pos] = x
        save_npz(OUT_NN / "train" / (Path(f).name + ".npz"), x=tr_x[k])
        if k % 64 == 0:
            log(f"P2: файл {k}/{len(files['train'])}")
    for s in ("val", "test"):
        for k, f in enumerate(files[s]):
            n = pq.read_metadata(f).num_rows
            _, x, _ = score_file(ix, f, np.arange(n))
            ev[(s, 2)][k] = x.astype(np.float16)
    log("P2: val/test окно 2 готово")
    del ix
    # P3 -> val/test окно 3
    ix = Index(meta, files["train"], 99)
    for s in ("val", "test"):
        for k, f in enumerate(files[s]):
            n = pq.read_metadata(f).num_rows
            _, x, _ = score_file(ix, f, np.arange(n))
            ev[(s, 3)][k] = x.astype(np.float16)
            save_npz(OUT_NN / s / (Path(f).name + ".npz"), x2=ev[(s, 2)][k], x3=ev[(s, 3)][k])
    log("P3: val/test окно 3 готово")
    del ix

    # папка для стека: train — по корзинам, val/test — окно 3
    for s in ("train", "val", "test"):
        names = {Path(f).name: k for k, f in enumerate(files[s])}
        (OUT_ST / s).mkdir(parents=True, exist_ok=True)
        for src in sorted((FEATS / s).glob("*.parquet")):
            k = names[src.name]
            x = (tr_x[k] if s == "train" else ev[(s, 3)][k]).astype(np.float32)
            imp = pq.read_table(files[s][k], columns=["feed_id", "item_id"])
            coff, cflat = lists(imp.column("item_id"))
            feed = np.repeat(imp.column("feed_id").to_numpy().astype(np.int64), np.diff(coff))
            ft = pq.read_table(src, columns=["feed_id", "item_id"])
            assert np.array_equal(ft.column("feed_id").to_numpy().astype(np.int64), feed), src
            assert np.array_equal(ft.column("item_id").to_numpy().astype(np.int64), cflat), src
            v = x[:, 1].astype(np.float64)
            ln = np.diff(coff)
            fs = np.repeat(np.arange(len(ln)), ln)
            mu = np.bincount(fs, v, len(ln)) / np.maximum(ln, 1)
            sd = np.sqrt(np.maximum(np.bincount(fs, v * v, len(ln)) / np.maximum(ln, 1) - mu * mu, 0))
            z = (v - mu[fs]) / (sd[fs] + 1e-3)
            o = np.lexsort((-v, fs))
            rk = np.empty(len(v))
            rk[o] = np.arange(len(v)) - np.repeat(coff[:-1], ln)
            rk = rk / np.maximum(ln[fs] - 1, 1)
            tbl = pa.table({"feed_id": ft.column("feed_id"), "item_id": ft.column("item_id"), "cv30": x[:, 0], "cv256": x[:, 1], "cv_nu": x[:, 2], "cv_has": x[:, 3],
                            "cv256_z": z.astype(np.float32), "cv256_rk": rk.astype(np.float32)})
            tmp = OUT_ST / s / (src.name + ".tmp")
            pq.write_table(tbl, tmp)
            os.replace(tmp, OUT_ST / s / src.name)
        log(f"стек: {s} готово")
    for s, w in (("val", 2), ("val", 3)):
        x = np.concatenate(ev[(s, w)]).astype(np.float32)
        log(f"{s} окно {w}: cv30>0 {np.mean(x[:, 0] > 0):.3f}, cv256>0 {np.mean(x[:, 1] > 0):.3f}, nU>0 {np.mean(x[:, 2] > 0):.3f}")
    xt = np.concatenate([a for a in tr_x]).astype(np.float32)
    log(f"train: флаг {np.mean(xt[:, 3]):.3f}, cv256>0 {np.mean(xt[:, 1] > 0):.3f} (среди строк с индексом "
        f"{np.mean(xt[xt[:, 3] > 0, 1] > 0):.3f})")
    (OUT_NN / "DONE").write_text("ok")
    log("ГОТОВО")


if __name__ == "__main__":
    main()
