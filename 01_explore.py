#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 1: разведка данных + мини-выборка.

Что делает (один проход по каждой части датасета, память ~ несколько ГБ):
  * обзор файлов, схемы, размеров;
  * статистика лент: кандидаты, история, позитивы, время, пользователи, пересечения;
  * позиционный сдвиг в train (target по pos);
  * NDCG простых "одноколоночных" скорингов на val (f1..f5, эмбеддинги, история,
    популярность из train, и проверка "будущей истории" того же пользователя);
  * собирает маленькую самодостаточную копию датасета competition_mini.zip
    (те же файлы и колонки, эмбеддинги переиндексированы), чтобы я мог
    отлаживать код у себя.

Запуск:
  pip install numpy pyarrow
  python 01_explore.py --data /path/to/competition --out explore_out

Пришлите мне: explore_out/report.txt и explore_out/competition_mini.zip
"""
import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SPLITS = ["val", "test", "train"]  # порядок проходов
FEATS = ["f1", "f2", "f3", "f4", "f5"]
DISC = 1.0 / np.log2(np.arange(2, 20002))
_REPORT = None
T0 = time.time()


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _REPORT.write(s + "\n")
    _REPORT.flush()


def stage(name):
    log(f"\n{'=' * 78}\n== {name}   (t={time.time() - T0:.0f}s)\n{'=' * 78}")


# ----------------------------------------------------------------------------- io
def parts(data, split):
    return sorted((data / split / "impressions").glob("part-*.parquet"))


def iter_batches(data, split, batch_size):
    for f in parts(data, split):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=batch_size):
            yield b


def col(b, name):
    i = b.schema.get_field_index(name)
    return None if i < 0 else b.column(i)


def load_emb(data, split):
    d = data / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    mm = np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r",
                   shape=tuple(meta["shape"]), order=meta.get("order", "C"))
    return mm, meta


class L:
    """Плоское представление list-колонки: L[i] -> numpy-срез i-й строки."""

    def __init__(self, arr):
        if isinstance(arr, pa.ChunkedArray):
            arr = arr.combine_chunks()
        self.off = arr.offsets.to_numpy()
        self.val = arr.values.to_numpy(zero_copy_only=False)

    def __getitem__(self, i):
        return self.val[self.off[i]:self.off[i + 1]]

    def lens(self):
        return np.diff(self.off)

    def flat(self):
        return self.val[self.off[0]:self.off[-1]]

    def segsum(self, x):  # x — массив той же длины, что self.val
        cs = np.concatenate([[0], np.cumsum(x, dtype=np.float64)])
        return cs[self.off[1:]] - cs[self.off[:-1]]


def uhash(x, salt):
    x = (np.asarray(x).astype(np.uint64) + np.uint64(salt)) * np.uint64(2654435761)
    return (x % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32


class Counter:
    """Счётчик по item_id (bincount с автоматическим расширением)."""

    def __init__(self):
        self.a = np.zeros(1, np.float32)

    def add(self, ids, w=None):
        ids = np.asarray(ids, dtype=np.int64)
        ids = ids[ids >= 0] if w is None else ids
        if len(ids) == 0:
            return
        b = np.bincount(ids, weights=w)
        if len(b) > len(self.a):
            self.a = np.pad(self.a, (0, len(b) - len(self.a)))
        self.a[:len(b)] += b.astype(np.float32)

    def get(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        out = np.zeros(len(ids), np.float64)
        m = (ids >= 0) & (ids < len(self.a))
        out[m] = self.a[ids[m]]
        return out


# ------------------------------------------------------------------------ metric
def ndcg(score, tgt, k=None):
    """Эталонные правила: при равных score отрицательные идут раньше положительных."""
    P = int(tgt.sum())
    if P == 0:
        return 1.0
    n = len(tgt)
    order = np.lexsort((tgt, -score))
    t = tgt[order]
    kk = n if k is None else min(k, n)
    dcg = float((t[:kk] * DISC[:kk]).sum())
    idcg = float(DISC[:min(P, kk)].sum())
    return dcg / idcg


def count_in(c, h):
    if len(h) == 0:
        return np.zeros(len(c))
    hs = np.sort(h)
    return (np.searchsorted(hs, c, "right") - np.searchsorted(hs, c, "left")).astype(np.float64)


def normalize(X):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-6)


def pct(x, qs=(0, 5, 25, 50, 75, 95, 99, 100)):
    if len(x) == 0:
        return "empty"
    v = np.percentile(x, qs)
    return "  ".join(f"p{q}={val:.4g}" for q, val in zip(qs, v))


def find_root(p):
    """Ищет папку, внутри которой лежат train/impressions, val/impressions, test/impressions."""
    p = p.expanduser().resolve()
    cands = [p] + [d for d in p.iterdir() if d.is_dir()] if p.is_dir() else []
    for d in list(cands[1:]):
        try:
            cands += [x for x in d.iterdir() if x.is_dir()]
        except OSError:
            pass
    for d in cands:
        if all((d / s / "impressions").is_dir() and (d / s / "item_embeddings" / "data.meta").is_file()
               for s in ("train", "val", "test")):
            return d
    msg = [f"\nНе нашёл данные в {p} (и на 2 уровня ниже).",
           "Нужна папка, внутри которой есть train\\, val\\, test\\ с impressions\\ и item_embeddings\\."]
    if p.is_dir():
        msg.append("Содержимое " + str(p) + ":")
        msg += ["   " + x.name + ("\\" if x.is_dir() else "") for x in sorted(p.iterdir())][:40]
    else:
        msg.append("Такой папки не существует.")
    msg.append('Пример для Windows:  python 01_explore.py --data "D:\\avitoTech\\competition"')
    raise SystemExit("\n".join(msg))


# ------------------------------------------------------------------------- main
def main():
    global _REPORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=Path("."), type=Path, help="корень распакованного competition/ (по умолчанию текущая папка)")
    ap.add_argument("--out", default=Path("explore_out"), type=Path)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--diag-val-feeds", type=int, default=30000,
                    help="сколько лент val (примерно) брать для диагностики NDCG")
    ap.add_argument("--train-sample-feeds", type=int, default=30000)
    ap.add_argument("--mini-val-feeds", type=int, default=1000)
    ap.add_argument("--mini-train-feeds", type=int, default=2000)
    ap.add_argument("--skip-mini", action="store_true")
    args = ap.parse_args()

    data = find_root(args.data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _REPORT = open(out / "report.txt", "w", encoding="utf-8")

    # ---------------------------------------------------------------- overview
    stage("0. Обзор файлов")
    log(f"Данные: {data}")
    n_meta = {}
    emb = {}
    for s in ["train", "val", "test"]:
        fs = parts(data, s)
        size = sum(f.stat().st_size for f in fs)
        n_meta[s] = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
        rg = sum(pq.ParquetFile(f).metadata.num_row_groups for f in fs)
        emb[s], meta = load_emb(data, s)
        log(f"[{s}] parquet files={len(fs)} size={size / 1e9:.2f} GB feeds={n_meta[s]:,} row_groups={rg} "
            f"emb_meta={meta} emb_file={(data / s / 'item_embeddings/data.memmap').stat().st_size / 1e9:.2f} GB")
    log("\nСхема train:\n" + str(pq.ParquetFile(parts(data, "train")[0]).schema_arrow))
    log("\nСхема test:\n" + str(pq.ParquetFile(parts(data, "test")[0]).schema_arrow))
    ss = data / "sample_submission.parquet"
    if ss.exists():
        t = pq.read_table(ss)
        log(f"\nsample_submission: rows={t.num_rows:,} schema={t.schema}")

    diag_frac = min(1.0, args.diag_val_feeds / max(n_meta["val"], 1))
    tr_frac = min(1.0, args.train_sample_feeds / max(n_meta["train"], 1))
    mini_frac = min(1.0, args.mini_val_feeds / max(n_meta["val"], 1))
    mini_tr_frac = min(1.0, args.mini_train_feeds / max(mini_frac * n_meta["train"], 1))
    log(f"\ndiag_frac={diag_frac:.4f} train_sample_frac={tr_frac:.4f} "
        f"mini_user_frac={mini_frac:.4f} mini_train_feed_frac={mini_tr_frac:.4f}")

    # ----------------------------------------------------------------- passes
    feed_idx = {}
    imps = {s: Counter() for s in SPLITS}        # показы кандидатов
    hist_pop = {s: Counter() for s in SPLITS}    # появления в истории
    train_pos = Counter()                        # позитивы в train
    diag_batches = []
    mini_batches = defaultdict(list)
    pos_cnt = np.zeros(20001)
    pos_tgt = np.zeros(20001)
    tr_ndcg = defaultdict(list)
    cat_cnt = defaultdict(lambda: np.zeros(256))
    cat_pos = defaultdict(lambda: np.zeros(256))
    evt_codes = {}
    rng = np.random.default_rng(0)

    for s in SPLITS:
        stage(f"1. Проход по {s}")
        rows = defaultdict(list)
        n_done = 0
        evc = Counter()
        for b in iter_batches(data, s, args.batch_size):
            fid = col(b, "feed_id").to_numpy()
            uid = col(b, "user_id").to_numpy()
            ts = col(b, "timestamp").to_numpy()
            it = L(col(b, "item_id"))
            hi = L(col(b, "history__item_id"))
            ei = L(col(b, "item_id__embedding_idx"))
            cat = L(col(b, "category_id"))
            has_t = col(b, "target") is not None
            rows["feed_id"].append(fid)
            rows["user_id"].append(uid)
            rows["timestamp"].append(ts)
            rows["n_cand"].append(it.lens())
            rows["n_hist"].append(hi.lens())
            rows["n_noemb"].append(ei.segsum(ei.val < 0))
            items = it.flat().astype(np.int64)
            imps[s].add(items)
            hist_pop[s].add(hi.flat().astype(np.int64))
            cats = cat.flat().astype(np.int64) + 128
            cat_cnt[s] += np.bincount(cats, minlength=256)[:256]
            if has_t:
                tg = L(col(b, "target"))
                rows["n_pos"].append(tg.segsum(tg.val))
                tflat = tg.flat().astype(np.float64)
                cat_pos[s] += np.bincount(cats, weights=tflat, minlength=256)[:256]
                if s == "train":
                    train_pos.add(items, w=tflat)
            ev = L(col(b, "history__event_type")).flat().astype(np.int64) + 128
            src = L(col(b, "history__event_source")).flat().astype(np.int64) + 128
            evc.add(ev * 256 + src)

            if s == "train":
                pos = L(col(b, "pos"))
                p = np.clip(pos.flat().astype(np.int64), 0, 20000)
                pos_cnt[:] += np.bincount(p, minlength=20001)[:20001]
                pos_tgt[:] += np.bincount(p, weights=tflat, minlength=20001)[:20001]
                sel = np.nonzero(uhash(fid, 7) < tr_frac)[0]
                if len(sel):
                    F = {k: L(col(b, k)) for k in FEATS}
                    for i in sel:
                        y = tg[i].astype(np.float64)
                        sc = {"-pos": -pos[i].astype(np.float64), "random": rng.random(len(y))}
                        for k in FEATS:
                            v = F[k][i].astype(np.float64)
                            sc[k], sc["-" + k] = v, -v
                        for name, v in sc.items():
                            tr_ndcg[name].append((ndcg(v, y), ndcg(v, y, 30)))

            if s == "val":
                m = uhash(uid, 13) < diag_frac
                if m.any():
                    diag_batches.append(b.filter(pa.array(m)))
            if not args.skip_mini:
                m = uhash(uid, 101) < mini_frac
                if s == "train":
                    m &= uhash(fid, 202) < mini_tr_frac
                if m.any():
                    mini_batches[s].append(b.filter(pa.array(m)))
            n_done += len(fid)
            if n_done % (args.batch_size * 50) < args.batch_size:
                log(f"  {s}: {n_done:,}/{n_meta[s]:,} лент  (t={time.time() - T0:.0f}s)")
        feed_idx[s] = {k: np.concatenate(v) for k, v in rows.items()}
        evt_codes[s] = evc
        pq.write_table(pa.table(feed_idx[s]), out / f"feeds_{s}.parquet")

    # ----------------------------------------------------------------- stats
    stage("2. Статистика лент")
    for s in ["train", "val", "test"]:
        F = feed_idx[s]
        t0, t1 = F["timestamp"].min(), F["timestamp"].max()
        log(f"\n[{s}] feeds={len(F['feed_id']):,} users={len(np.unique(F['user_id'])):,} "
            f"time={time.strftime('%Y-%m-%d %H:%M', time.gmtime(t0))} .. "
            f"{time.strftime('%Y-%m-%d %H:%M', time.gmtime(t1))} UTC")
        log(f"  кандидатов в ленте: {pct(F['n_cand'])}   всего={F['n_cand'].sum():,}")
        log(f"  длина истории:      {pct(F['n_hist'])}   пустая история={np.mean(F['n_hist'] == 0):.3%}")
        log(f"  без эмбеддинга (доля кандидатов) = {F['n_noemb'].sum() / F['n_cand'].sum():.3%}")
        if "n_pos" in F:
            log(f"  позитивов в ленте:  {pct(F['n_pos'])}   доля лент без позитивов={np.mean(F['n_pos'] == 0):.3%}")
            log(f"  доля позитивов среди кандидатов = {F['n_pos'].sum() / F['n_cand'].sum():.4%}")
        fpu = np.unique(F["user_id"], return_counts=True)[1]
        log(f"  лент на пользователя: {pct(fpu)}")
        day = (F["timestamp"] // 86400)
        d, c = np.unique(day, return_counts=True)
        log("  лент по дням: " + ", ".join(f"{time.strftime('%m-%d', time.gmtime(x * 86400))}:{y}" for x, y in zip(d, c)))

    stage("3. Пересечения между частями")
    U = {s: np.unique(feed_idx[s]["user_id"]) for s in feed_idx}
    for a, b in [("val", "train"), ("test", "train"), ("test", "val")]:
        log(f"  пользователи {a} ∩ {b}: {np.isin(U[a], U[b]).mean():.2%} пользователей {a}")
    for a in ["val", "test"]:
        ia = imps[a].a
        n = len(ia)
        for ref in ["train", "val"] if a == "test" else ["train"]:
            rb = imps[ref].a
            seen = np.zeros(n, bool)
            seen[:min(n, len(rb))] = rb[:min(n, len(rb))] > 0
            log(f"  кандидаты {a}: доля показов с item, который был кандидатом в {ref} = "
                f"{ia[seen].sum() / ia.sum():.2%}; уникальных item = {(ia > 0).sum():,}, из них в {ref} = {(seen & (ia > 0)).sum():,}")
        hb = hist_pop[a].a
        m = min(n, len(hb))
        log(f"  кандидаты {a}: доля показов, где item встречался в истории ({a}) = {ia[:m][hb[:m] > 0].sum() / ia.sum():.2%}")

    stage("4. Позиционный сдвиг в train (target rate по pos)")
    edges = [0, 1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 301, 20001]
    for lo, hi_ in zip(edges[:-1], edges[1:]):
        c = pos_cnt[lo:hi_].sum()
        if c:
            log(f"  pos [{lo:>4}, {hi_:>5}): cand={int(c):>12,}  target_rate={pos_tgt[lo:hi_].sum() / c:.4%}")
    log("\n  NDCG на выборке лент train (одна колонка как score):")
    log(f"  {'score':<12}{'NDCG':>10}{'NDCG@30':>10}")
    for name, v in sorted(tr_ndcg.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
        v = np.array(v)
        log(f"  {name:<12}{v[:, 0].mean():>10.4f}{v[:, 1].mean():>10.4f}   n={len(v)}")

    stage("5. Категории и события")
    for s in ["train", "val"]:
        c, p = cat_cnt[s], cat_pos[s]
        top = np.argsort(-c)[:25]
        log(f"\n[{s}] топ категорий кандидатов (код: доля показов, target rate):")
        log("  " + "; ".join(f"{k - 128}: {c[k] / c.sum():.1%}, {p[k] / max(c[k], 1):.3%}" for k in top if c[k] > 0))
    for s in SPLITS:
        a = evt_codes[s].a
        nz = np.nonzero(a)[0]
        tot = a.sum()
        order = nz[np.argsort(-a[nz])][:30]
        log(f"\n[{s}] история: (event_type, event_source): доля")
        log("  " + "; ".join(f"({k // 256 - 128},{k % 256 - 128}): {a[k] / tot:.2%}" for k in order))

    # ---------------------------------------------------------------- val diag
    stage("6. Диагностика на val: NDCG одноколоночных скорингов")
    T = pa.Table.from_batches(diag_batches).combine_chunks()
    log(f"  лент в диагностике: {T.num_rows:,} (все ленты выбранных пользователей)")
    run_diag(T, emb["val"], imps, hist_pop, train_pos)

    # ---------------------------------------------------------------- mini
    if not args.skip_mini:
        stage("7. Сборка competition_mini")
        build_mini(data, out, mini_batches, emb)

    stage("Готово")
    log(f"Пришлите мне {out / 'report.txt'}" + ("" if args.skip_mini else f" и {out / 'competition_mini.zip'}"))


def run_diag(T, E, imps, hist_pop, train_pos):
    C = {n: L(T.column(n)) for n in T.column_names if pa.types.is_list(T.schema.field(n).type)
         or pa.types.is_large_list(T.schema.field(n).type)}
    uid = T.column("user_id").to_numpy()
    ts = T.column("timestamp").to_numpy()
    latest = {}
    for i in range(len(uid)):
        j = latest.get(uid[i])
        if j is None or ts[i] > ts[j]:
            latest[uid[i]] = i
    et_all = np.unique(C["history__event_type"].flat())
    res = defaultdict(list)
    fut = []
    leak_stat = np.zeros((2, 2))  # [delta>0?][target]
    rng = np.random.default_rng(1)
    prior = train_pos.a.sum() / max(imps["train"].a.sum(), 1)

    for i in range(len(uid)):
        c = C["item_id"][i].astype(np.int64)
        y = C["target"][i].astype(np.float64)
        n = len(c)
        sc = {}
        for r in range(3):
            sc[f"random{r}"] = rng.random(n)
        for k in FEATS:
            v = C[k][i].astype(np.float64)
            sc[k], sc["-" + k] = v, -v
        # эмбеддинги
        u = C["user_embedding"][i].astype(np.float32)
        ci = C["item_id__embedding_idx"][i]
        X = np.zeros((n, 128), np.float32)
        ok = ci >= 0
        if ok.any():
            X[ok] = E[ci[ok]].astype(np.float32)
        Xn = normalize(X)
        sc["user_dot"] = X @ u
        sc["user_cos"] = Xn @ normalize(u)
        h = C["history__item_id"][i].astype(np.int64)
        he = C["history__event_type"][i]
        hc = C["history__category_id"][i]
        hidx = C["history__item_id__embedding_idx"][i]
        hidx = hidx[hidx >= 0]
        if len(hidx):
            Hn = normalize(E[hidx].astype(np.float32))
            S = Xn @ Hn.T
            sc["hist_max_cos"] = S.max(1)
            sc["hist_max_cos_last20"] = S[:, :20].max(1)
            sc["hist_mean_cos"] = Xn @ normalize(Hn.mean(0))
        else:
            for k in ["hist_max_cos", "hist_max_cos_last20", "hist_mean_cos"]:
                sc[k] = np.zeros(n)
        cnt = count_in(c, h)
        sc["in_hist_cnt"] = cnt
        cnt_et = {}
        for e in et_all:
            cnt_et[e] = count_in(c, h[he == e])
            sc[f"in_hist_et{e}"] = cnt_et[e]
        cat = C["category_id"][i]
        sc["cat_share_hist"] = count_in(cat, hc) / max(len(hc), 1)
        sc["cat_in_last10"] = count_in(cat, hc[:10])
        # популярность
        ti, tp = imps["train"].get(c), train_pos.get(c)
        sc["item_train_imps"] = ti
        sc["item_train_pos"] = tp
        sc["item_train_ctr"] = (tp + 20 * prior) / (ti + 20)
        sc["item_split_imps"] = imps["val"].get(c)
        sc["item_split_histpop"] = hist_pop["val"].get(c)
        sc["item_train_histpop"] = hist_pop["train"].get(c)
        # "будущая история" того же пользователя в этой же части
        j = latest[uid[i]]
        has_f = ts[j] > ts[i]
        fut.append(has_f)
        if has_f:
            hl = C["history__item_id"][j].astype(np.int64)
            hel = C["history__event_type"][j]
            d = count_in(c, hl) - cnt
            sc["future_delta"] = d
            for e in et_all:
                sc[f"future_delta_et{e}"] = count_in(c, hl[hel == e]) - cnt_et[e]
            pos_d = d > 0
            leak_stat[1] += [(pos_d & (y == 0)).sum(), (pos_d & (y == 1)).sum()]
            leak_stat[0] += [((~pos_d) & (y == 0)).sum(), ((~pos_d) & (y == 1)).sum()]
        else:
            sc["future_delta"] = np.zeros(n)
            for e in et_all:
                sc[f"future_delta_et{e}"] = np.zeros(n)
        for name, v in sc.items():
            v = np.nan_to_num(np.asarray(v, np.float64))
            res[name].append((ndcg(v, y), ndcg(v, y, 30)))
        if (i + 1) % 5000 == 0:
            log(f"  diag {i + 1:,}/{len(uid):,}  (t={time.time() - T0:.0f}s)")

    fut = np.array(fut)
    log("\n  Основная метрика лидерборда = NDCG по всей ленте (столбец NDCG). SE = стандартная ошибка среднего.")
    log(f"  {'score':<26}{'NDCG':>9}{'SE':>8}{'NDCG@30':>9}{'NDCG|future':>13}")
    rows = []
    for name, v in res.items():
        v = np.array(v)
        rows.append((name, v[:, 0].mean(), v[:, 0].std() / np.sqrt(len(v)), v[:, 1].mean(),
                     v[fut, 0].mean() if fut.any() else np.nan))
    rows.sort(key=lambda r: -r[1])
    for name, a, se, b, cfut in rows:
        log(f"  {name:<26}{a:>9.4f}{se:>8.4f}{b:>9.4f}{cfut:>13.4f}")
    log(f"\n  лент, у которых есть более поздняя лента того же пользователя в val: {fut.mean():.2%}")
    for k, lab in [(1, "future_delta>0"), (0, "future_delta<=0")]:
        tot = leak_stat[k].sum()
        if tot:
            log(f"  {lab}: кандидатов={int(tot):,} target_rate={leak_stat[k][1] / tot:.3%}")


def remap_list(arr, keep):
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    v = arr.flatten().to_numpy(zero_copy_only=False).astype(np.int64)
    nv = np.full(len(v), -1, np.int32)
    m = v >= 0
    nv[m] = np.searchsorted(keep, v[m]).astype(np.int32)
    lens = pc.list_value_length(arr).to_numpy(zero_copy_only=False).astype(np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(offs), pa.array(nv, type=pa.int32()))


def build_mini(data, out, mini_batches, emb):
    root = out / "competition_mini"
    if root.exists():
        shutil.rmtree(root)
    for s in ["train", "val", "test"]:
        if not mini_batches[s]:
            log(f"  [{s}] пусто, пропускаю")
            continue
        T = pa.Table.from_batches(mini_batches[s]).combine_chunks()
        a = T.column("item_id__embedding_idx").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        b = T.column("history__item_id__embedding_idx").combine_chunks().flatten().to_numpy(zero_copy_only=False)
        allv = np.concatenate([a, b]).astype(np.int64)
        keep = np.unique(allv[allv >= 0])
        for name in ["item_id__embedding_idx", "history__item_id__embedding_idx"]:
            T = T.set_column(T.schema.get_field_index(name), name, remap_list(T.column(name), keep))
        (root / s / "impressions").mkdir(parents=True)
        (root / s / "item_embeddings").mkdir(parents=True)
        pq.write_table(T, root / s / "impressions" / "part-00000.parquet", compression="zstd")
        (root / s / "impressions" / "_SUCCESS").touch()
        src = emb[s]
        dst = np.memmap(root / s / "item_embeddings" / "data.memmap", dtype=src.dtype, mode="w+",
                        shape=(max(len(keep), 1), src.shape[1]))
        for st in range(0, len(keep), 200000):
            dst[st:st + 200000] = src[keep[st:st + 200000]]
        dst.flush()
        meta = json.loads((data / s / "item_embeddings" / "data.meta").read_text())
        meta["shape"] = [int(max(len(keep), 1)), int(src.shape[1])]
        (root / s / "item_embeddings" / "data.meta").write_text(json.dumps(meta))
        log(f"  [{s}] лент={T.num_rows:,} эмбеддингов={len(keep):,}")
        if s == "test":
            it = L(T.column("item_id"))
            fid = np.repeat(T.column("feed_id").to_numpy(), it.lens())
            sub = pa.table({"feed_id": pa.array(fid, pa.int32()),
                            "item_id": pa.array(it.flat(), pa.int32()),
                            "score": pa.array(np.zeros(len(fid), np.float32))})
            pq.write_table(sub, root / "sample_submission.parquet")
    z = shutil.make_archive(str(out / "competition_mini"), "zip", root_dir=out, base_dir="competition_mini")
    log(f"  архив: {z}  ({Path(z).stat().st_size / 1e6:.1f} MB)")
    log("  если архив > ~300 MB, перезапустите с меньшими --mini-val-feeds / --mini-train-feeds")


if __name__ == "__main__":
    main()
