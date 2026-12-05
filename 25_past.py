#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 25: прошлые показы тому же пользователю (вход сети, флаг nn_rank.py --past).

Гипотеза (13.11, «человеческий взгляд»): история в данных — только ДЕЙСТВИЯ пользователя. Что ему уже показывали и что он
пролистал, сеть не видит. Человек, которому десятки раз показывали диваны и который ни разу не нажал, ведёт себя иначе, чем тот,
кто их ещё не видел. Лента train обрезана у последнего клика, поэтому всё, что в ней не ниже последнего клика, точно просмотрено.

Для ленты берём до P последних ПРОШЛЫХ лент того же пользователя в train (строго раньше по времени; аноним user 0 — нет):
просмотренные товары (pos <= позиции последнего клика; без клика — первые 10), до CAP на ленту (клики всегда).
Признаки кандидата (NP = 12):
  0 прошлое есть, 1 log1p(дней с последней прошлой ленты), 2 log1p(просмотрено всего), 3 log1p(кликов всего),
  4 max cos с пролистанными, 5 среднее top-3 cos с пролистанными, 6 log1p(пролистанных той же категории с cos > 0.9),
  7 max cos с кликнутыми, 8 log1p(просмотрено той же категории), 9 log1p(кликов в той же категории),
  10 сам товар уже показывали, 11 сам товар уже кликали.
train — прошлые ленты train; val/test — ленты train пользователя: окно 2 (дальний режим: только дни 0–8) и окно 3 (весь train).

Выход D:\\avitoTech\\feats\\past_nn\\<split>\\<файл>.npz (разреженно: только кандидаты лент с прошлым):
  train: idx int32 (номер кандидата в файле), x float16 [len, NP]; val/test: idx2, x2, idx3, x3. DONE в конце.
  python 25_past.py [--heartbeat 120]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parts  # noqa: E402

T0 = time.time()
DATA = Path(r"D:\avitoTech\competition\competition")
OUT = Path(r"D:\avitoTech\feats\past_nn")
P = 4          # прошлых лент
CAP = 48       # просмотренных товаров с одной ленты
NP = 12
DAY0 = 20702
FAR_DAY_MAX = 8


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def day_of(ts):
    return (np.asarray(ts).astype(np.int64) + 3 * 3600) // 86400 - DAY0


def flat(col):
    a = col.combine_chunks()
    return a.offsets.to_numpy(), a.values.to_numpy()


def load_emb(split):
    meta = json.loads((DATA / split / "item_embeddings" / "data.meta").read_text())
    t0 = time.time()
    E = np.fromfile(DATA / split / "item_embeddings" / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
    log(f"эмбеддинги {split} в RAM: {E.nbytes / 1e9:.1f} GB за {time.time() - t0:.0f}s")
    return E


def norm_rows(E, idx):
    ok = idx >= 0
    X = np.zeros((len(idx), 128), np.float32)
    if ok.any():
        X[ok] = E[idx[ok]].astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    return X, ok


def main():
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
    if (OUT / "DONE").exists():
        log("уже готово")
        return
    for s in ("train", "val", "test"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    files = parts(DATA, "train")
    # ---------------- проход 1: индекс лент train
    ix = []
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=["feed_id", "user_id", "timestamp"])
        n = t.num_rows
        ix.append(np.stack([t.column("user_id").to_numpy().astype(np.int64), t.column("timestamp").to_numpy().astype(np.int64),
                            np.full(n, fi), np.arange(n), t.column("feed_id").to_numpy().astype(np.int64)], 1))
        if fi % 128 == 0:
            log(f"индекс train: файл {fi + 1}/{len(files)}")
    ix = np.concatenate(ix)
    N = len(ix)
    foff = np.r_[0, np.cumsum(np.bincount(ix[:, 2], minlength=len(files)))]       # начало файла в исходном порядке
    o = np.lexsort((ix[:, 1], ix[:, 0]))
    us, ts = ix[o, 0], ix[o, 1]
    orig2s = np.empty(N, np.int64)
    orig2s[o] = np.arange(N)
    # прошлые ленты строки train: s-k того же пользователя строго раньше по времени
    past = np.full((N, P), -1, np.int64)
    for k in range(1, P + 1):
        j = np.arange(N) - k
        ok = (j >= 0) & (us[np.maximum(j, 0)] == us) & (ts[np.maximum(j, 0)] < ts) & (us != 0)
        past[ok, k - 1] = j[ok]
    has = (past >= 0).any(1)
    # давность — до самой свежей СУЩЕСТВУЮЩЕЙ прошлой ленты (past[:, 0] = -1, если предыдущая лента с тем же timestamp)
    first = np.where(past[:, 0] >= 0, past[:, 0], np.where(past[:, 1] >= 0, past[:, 1], np.where(past[:, 2] >= 0, past[:, 2], past[:, 3])))
    gap = np.where(first >= 0, (ts - ts[np.maximum(first, 0)]) / 86400.0, np.nan)
    log(f"лент train {N:,}; с прошлой лентой того же пользователя {has.mean():.3f}; "
        f"дней до последней прошлой: квантили 10/50/90% {np.nanpercentile(gap, [10, 50, 90]).round(2).tolist()}, "
        f">= 3 дней {np.nanmean(gap >= 3):.3f}, >= 7 дней {np.nanmean(gap >= 7):.3f}")
    # val/test: последние P лент пользователя в train (окно 3) и среди дней 0..8 (окно 2)
    ev = {}
    for split in ("val", "test"):
        for f in parts(DATA, split):
            t = pq.read_table(f, columns=["user_id", "timestamp"])
            u = t.column("user_id").to_numpy().astype(np.int64)
            lo, hi = np.searchsorted(us, u, "left"), np.searchsorted(us, u, "right")
            lo[u == 0], hi[u == 0] = 0, 0
            res = {}
            for w in (2, 3):
                pp = np.full((len(u), P), -1, np.int64)
                for r in np.flatnonzero(hi > lo):
                    cand = np.arange(lo[r], hi[r])
                    if w == 2:
                        cand = cand[day_of(ts[cand]) <= FAR_DAY_MAX]
                    cand = cand[::-1][:P]
                    pp[r, :len(cand)] = cand
                res[w] = pp
            ev[(split, f.name)] = (res, t.column("timestamp").to_numpy().astype(np.int64))
    for split in ("val", "test"):
        for w in (2, 3):
            hv = np.concatenate([(v[0][w] >= 0).any(1) for (s, _), v in ev.items() if s == split])
            gv = np.concatenate([np.where(v[0][w][:, 0] >= 0, (v[1] - ts[np.maximum(v[0][w][:, 0], 0)]) / 86400.0, np.nan)
                                 for (s, _), v in ev.items() if s == split])
            log(f"{split} окно {w}: лент с прошлым {hv.mean():.3f}; дней до последней прошлой 10/50/90% "
                f"{np.nanpercentile(gv, [10, 50, 90]).round(2).tolist() if np.isfinite(gv).any() else '-'}")
    need = np.zeros(N, bool)
    need[past[past >= 0]] = True
    for v in ev.values():
        for w in (2, 3):
            pp = v[0][w]
            need[pp[pp >= 0]] = True
    log(f"нужных прошлых лент: {need.sum():,}")
    # ---------------- проход 2: просмотренные товары нужных лент (кэш)
    cache = OUT / "cache.npz"
    if cache.exists():
        z = np.load(cache)
        slot, Poff, Pemb, Pcat, Pclk, Pitem = z["slot"], z["off"], z["emb"], z["cat"], z["clk"], z["item"]
        log(f"кэш прошлых показов: {len(Poff) - 1:,} лент, {len(Pemb):,} товаров")
    else:
        slot = np.full(N, -1, np.int64)
        need_orig = np.zeros(N, bool)
        need_orig[o[need]] = True
        lens, E_, C_, K_, I_ = [], [], [], [], []
        k = 0
        last_hb = time.time()
        for fi, f in enumerate(files):
            rows = np.flatnonzero(need_orig[foff[fi]:foff[fi + 1]])
            if len(rows) == 0:
                continue
            t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx", "category_id", "target", "pos"])
            coff, iv = flat(t.column("item_id"))
            _, ev_ = flat(t.column("item_id__embedding_idx"))
            _, cv = flat(t.column("category_id"))
            _, yv = flat(t.column("target"))
            _, pv = flat(t.column("pos"))
            for r in rows.tolist():
                a, b = coff[r], coff[r + 1]
                y, pos = yv[a:b], pv[a:b].astype(np.int64)
                if y.any():
                    m = pos <= pos[y > 0].max()
                else:
                    m = pos < 10
                sel = np.flatnonzero(m)
                if len(sel) > CAP:
                    clk = sel[y[sel] > 0]
                    rest = sel[y[sel] == 0]
                    rest = rest[np.argsort(pos[rest], kind="stable")][:max(CAP - len(clk), 0)]
                    sel = np.r_[clk, rest]
                E_.append(ev_[a:b][sel].astype(np.int32))
                C_.append(cv[a:b][sel].astype(np.int8))
                K_.append((y[sel] > 0).astype(np.int8))
                I_.append(iv[a:b][sel].astype(np.int32))
                lens.append(len(sel))
                slot[orig2s[foff[fi] + r]] = k
                k += 1
            if fi % 64 == 0 or time.time() - last_hb > 120:
                last_hb = time.time()
                log(f"просмотренные: файл {fi + 1}/{len(files)}, лент {k:,}")
        Poff = np.r_[0, np.cumsum(lens)].astype(np.int64)
        Pemb, Pcat, Pclk, Pitem = np.concatenate(E_), np.concatenate(C_), np.concatenate(K_), np.concatenate(I_)
        tmp = OUT / "cache.tmp.npz"
        np.savez(tmp, slot=slot, off=Poff, emb=Pemb, cat=Pcat, clk=Pclk, item=Pitem)
        os.replace(tmp, cache)
        log(f"просмотренные: {k:,} лент, {len(Pemb):,} товаров (в среднем {len(Pemb) / max(k, 1):.1f}), кликов {Pclk.mean():.3f}")
    # ---------------- проход 3: признаки кандидатов
    Etr = load_emb("train")

    def gather(pl):
        """прошлые ленты (индексы в отсортированном порядке, новые -> старые) -> массивы просмотренных товаров"""
        sl = [slot[j] for j in pl if j >= 0 and slot[j] >= 0]
        if not sl:
            return None
        e = np.concatenate([Pemb[Poff[s]:Poff[s + 1]] for s in sl])
        c = np.concatenate([Pcat[Poff[s]:Poff[s + 1]] for s in sl])
        y = np.concatenate([Pclk[Poff[s]:Poff[s + 1]] for s in sl])
        it = np.concatenate([Pitem[Poff[s]:Poff[s + 1]] for s in sl])
        return e, c, y, it

    def feats(Cn, cok, ccat, citem, pst, gap_d):
        e, pc, py, pit = pst
        n = len(ccat)
        x = np.zeros((n, NP), np.float32)
        x[:, 0] = 1.0
        x[:, 1] = np.log1p(max(gap_d, 0.0)) if np.isfinite(gap_d) else 0.0
        x[:, 2] = np.log1p(len(e))
        x[:, 3] = np.log1p(py.sum())
        V, vok = norm_rows(Etr, e)
        S = Cn @ V.T                                         # [кандидаты, прошлые товары]
        same = ccat[:, None] == pc[None, :]
        sk = (py == 0) & vok
        cl = (py > 0) & vok
        if sk.any():
            Ssk = S[:, sk]
            x[:, 4] = Ssk.max(1)
            kk = min(3, Ssk.shape[1])
            x[:, 5] = np.partition(Ssk, Ssk.shape[1] - kk, axis=1)[:, -kk:].mean(1)
            x[:, 6] = np.log1p(((Ssk > 0.9) & same[:, sk]).sum(1))
        if cl.any():
            x[:, 7] = S[:, cl].max(1)
        x[~cok, 4:8] = 0.0
        x[:, 8] = np.log1p(same.sum(1))
        x[:, 9] = np.log1p((same & (py > 0)[None, :]).sum(1))
        x[:, 10] = np.isin(citem, pit)
        x[:, 11] = np.isin(citem, pit[py > 0])
        return x

    def save(dst, **arrs):
        tmp = dst.with_name(dst.name[:-4] + ".tmp.npz")
        np.savez(tmp, **arrs)
        os.replace(tmp, dst)

    last_hb = time.time()
    n_rows = n_has = 0
    for fi, f in enumerate(files):
        dst = OUT / "train" / (f.name + ".npz")
        if dst.exists():
            continue
        t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx", "category_id"])
        coff, iv = flat(t.column("item_id"))
        _, ev_ = flat(t.column("item_id__embedding_idx"))
        _, cv = flat(t.column("category_id"))
        idx_l, x_l = [], []
        sidx = orig2s[foff[fi]:foff[fi + 1]]
        for r in np.flatnonzero(has[sidx]).tolist():
            s = sidx[r]
            pst = gather(past[s])
            if pst is None:
                continue
            a, b = coff[r], coff[r + 1]
            Cn, cok = norm_rows(Etr, ev_[a:b].astype(np.int64))
            x_l.append(feats(Cn, cok, cv[a:b], iv[a:b], pst, gap[s]))
            idx_l.append(np.arange(a, b, dtype=np.int32))
        n_rows += len(iv)
        idx = np.concatenate(idx_l) if idx_l else np.zeros(0, np.int32)
        n_has += len(idx)
        save(dst, idx=idx, x=(np.concatenate(x_l) if x_l else np.zeros((0, NP), np.float32)).astype(np.float16))
        if fi % 32 == 0 or time.time() - last_hb > 120:
            last_hb = time.time()
            el = time.time() - T0
            log(f"признаки train: файл {fi + 1}/{len(files)}; кандидатов с прошлым {n_has / max(n_rows, 1):.3f}")
    for split in ("val", "test"):
        Es = load_emb(split)
        for f in parts(DATA, split):
            dst = OUT / split / (f.name + ".npz")
            if dst.exists():
                continue
            res, vts = ev[(split, f.name)]
            t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx", "category_id"])
            coff, iv = flat(t.column("item_id"))
            _, ev_ = flat(t.column("item_id__embedding_idx"))
            _, cv = flat(t.column("category_id"))
            out = {}
            for w in (2, 3):
                pp = res[w]
                idx_l, x_l = [], []
                for r in np.flatnonzero((pp >= 0).any(1)).tolist():
                    pst = gather(pp[r])
                    if pst is None:
                        continue
                    a, b = coff[r], coff[r + 1]
                    Cn, cok = norm_rows(Es, ev_[a:b].astype(np.int64))
                    gd = (vts[r] - ts[pp[r, 0]]) / 86400.0
                    x_l.append(feats(Cn, cok, cv[a:b], iv[a:b], pst, gd))
                    idx_l.append(np.arange(a, b, dtype=np.int32))
                out[f"idx{w}"] = np.concatenate(idx_l) if idx_l else np.zeros(0, np.int32)
                out[f"x{w}"] = (np.concatenate(x_l) if x_l else np.zeros((0, NP), np.float32)).astype(np.float16)
            save(dst, **out)
        log(f"признаки {split}: готово")
        del Es
    (OUT / "DONE").write_text("ok")
    log(f"готово: кандидатов train с прошлым {n_has:,} из {n_rows:,}")


if __name__ == "__main__":
    main()
