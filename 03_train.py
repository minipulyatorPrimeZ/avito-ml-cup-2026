#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 3: LightGBM-ранкер + валидация + локальный экспорт.

Режимы:
  train  — учим на признаках train (по умолчанию с pos как признаком: на val/test
           pos подставляется константой, это снимает позиционный сдвиг), early stopping по val.
  cv     — 5-fold по пользователям на val (val устроен как test). Опционально
           --stage1 model.txt: добавляет скор train-модели как признак (стекинг).
           Для test усредняются модели фолдов.

Примеры:
  python 03_train.py train --feats feats --data "D:\\avitoTech\\competition" --out runs/lgb_train
  python 03_train.py cv    --feats feats --data "D:\\avitoTech\\competition" --out runs/lgb_cv
  python 03_train.py cv    --feats feats --data "D:\\avitoTech\\competition" --out runs/lgb_stack \\
                           --stage1 runs/lgb_train/model.txt
"""
import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common import Eta, find_root, lgb_heartbeat, ndcg

ID_COLS = ["feed_id", "item_id", "user_id", "target", "pos"]
CAT_COLS = ["category_id"]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load(feats, split, neg_frac=1.0, max_feeds=0, seed=0):
    """feats — одна папка или несколько через запятую (основные + доп. признаки).
    Файлы сопоставляются по имени, строки должны совпадать по (feed_id, item_id)."""
    roots = [Path(x) for x in str(feats).split(",") if x]
    files = sorted((roots[0] / split).glob("*.parquet"))
    if not files:
        raise SystemExit(f"Нет признаков в {roots[0] / split}. Сначала запустите 02_features.py")
    tables, nfeeds, canon = [], 0, None
    rng = np.random.default_rng(seed)
    for f in files:
        t = pq.read_table(f)
        for r in roots[1:]:
            ef = r / split / f.name
            if not ef.exists():
                raise SystemExit(f"Нет файла доп. признаков {ef}")
            e = pq.read_table(ef)
            if not (np.array_equal(e.column("feed_id").to_numpy(), t.column("feed_id").to_numpy())
                    and np.array_equal(e.column("item_id").to_numpy(), t.column("item_id").to_numpy())):
                raise SystemExit(f"Строки {ef} не совпадают с {f}")
            for n in e.column_names:
                if n not in t.column_names:
                    t = t.append_column(n, e.column(n))
        # единый порядок колонок и float32 (в старых файлах порядок мог отличаться)
        canon = canon or t.column_names
        t = t.select(canon)
        t = t.cast(pa.schema([pa.field(n, pa.float32() if pa.types.is_floating(ty) else ty)
                              for n, ty in zip(t.schema.names, t.schema.types)]))
        if neg_frac < 1.0:
            y = t.column("target").to_numpy()
            keep = (y == 1) | (rng.random(len(y)) < neg_frac)
            t = t.filter(pa.array(keep))
        tables.append(t)
        nfeeds += len(np.unique(t.column("feed_id").to_numpy()))
        if max_feeds and nfeeds >= max_feeds:
            break
    t = pa.concat_tables(tables)
    log(f"{split}: {t.num_rows:,} строк, {nfeeds:,} лент, {len(tables)} файлов, {len(roots)} папок признаков")
    return t


def matrix(t, names):
    return np.column_stack([t.column(n).to_numpy(zero_copy_only=False).astype(np.float32) for n in names])


def groups(feed):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    return np.diff(np.r_[start, len(feed)])


DROP = set()   # --drop: признаки, которые не берём (например, утекающий в train pop_hist)


def feature_names(t, use_pos):
    names = [n for n in t.column_names if n not in ID_COLS and n not in DROP]
    return names + (["pos"] if use_pos else [])


def params(args):
    return {
        "objective": args.objective,
        "metric": "ndcg",
        "eval_at": [300],                      # >= длины ленты => NDCG по всей ленте
        "lambdarank_truncation_level": 300,
        "learning_rate": args.lr,
        "num_leaves": args.leaves,
        "min_data_in_leaf": args.min_leaf,
        "feature_fraction": args.ff,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": args.l2,
        "max_bin": 255,
        "verbose": -1,
        "seed": args.seed,
        "num_threads": args.threads,
    }


def set_pos(X, names, value):
    if "pos" in names:
        X = X.copy()
        X[:, names.index("pos")] = value
    return X


def report_importance(model, names, out):
    imp = model.feature_importance("gain")
    order = np.argsort(-imp)
    lines = [f"{names[i]:<28}{imp[i] / imp.sum():8.2%}" for i in order]
    (out / "importance.txt").write_text("\n".join(lines), encoding="utf-8")
    log("топ-25 признаков по gain:\n  " + "\n  ".join(lines[:25]))


def write_submission(data, test, score, path):
    sub = pa.table({"feed_id": test.column("feed_id").cast(pa.int32()),
                    "item_id": test.column("item_id").cast(pa.int32()),
                    "score": pa.array(np.asarray(score, np.float32))})
    sample = data / "sample_submission.parquet"
    if sample.exists():
        s = pq.read_table(sample, columns=["feed_id", "item_id"])
        a = np.sort(s.column("feed_id").to_numpy().astype(np.int64) * 2 ** 32 + s.column("item_id").to_numpy())
        b = np.sort(sub.column("feed_id").to_numpy().astype(np.int64) * 2 ** 32 + sub.column("item_id").to_numpy())
        if len(a) != len(b) or not np.array_equal(a, b):
            raise SystemExit(f"Пары (feed_id,item_id) не совпадают с sample_submission: {len(a)} vs {len(b)}")
    if not np.isfinite(score).all():
        raise SystemExit("В score есть NaN/inf")
    pq.write_table(sub, path)
    log(f"локальный экспорт: {path} ({sub.num_rows:,} строк, проверен по sample_submission)")


# ----------------------------------------------------------------------- train
def cmd_train(args, data):
    out = args.out
    tr = load(args.feats, "train", args.neg_frac, args.max_train_feeds)
    va = load(args.feats, "val")
    names = feature_names(tr, args.use_pos)
    Xtr, ytr = matrix(tr, names), tr.column("target").to_numpy()
    Xva, yva = matrix(va, names), va.column("target").to_numpy()
    fva = va.column("feed_id").to_numpy()
    Xva = set_pos(Xva, names, args.pos_value)
    log(f"признаков: {len(names)}; позитивов в train {ytr.mean():.3%}")
    weight = None
    if args.ips > 0:
        # позитивы на верхних позициях "дешевле": вес ~ (средний rate / rate(pos))^ips
        p = np.clip(np.nan_to_num(tr.column("pos").to_numpy(zero_copy_only=False), nan=0), 0, 2047).astype(np.int64)
        cnt = np.bincount(p, minlength=2048).astype(float)
        pos_ = np.bincount(p, weights=ytr.astype(float), minlength=2048)
        cs_c, cs_p = np.r_[0, np.cumsum(cnt)], np.r_[0, np.cumsum(pos_)]
        i = np.arange(2048)
        lo, hi = np.maximum(0, i - np.maximum(1, i // 10)), np.minimum(2048, i + np.maximum(1, i // 10) + 1)
        rate = (cs_p[hi] - cs_p[lo] + 1e-3) / (cs_c[hi] - cs_c[lo] + 1e-1)
        w = np.clip((ytr.mean() / rate[p]) ** args.ips, 0.1, 10.0)
        weight = np.where(ytr == 1, w, 1.0).astype(np.float32)
        log(f"IPS: вес позитивов pos=0: {np.clip((ytr.mean() / rate[0]) ** args.ips, 0.1, 10):.2f}, "
            f"pos=100: {np.clip((ytr.mean() / rate[100]) ** args.ips, 0.1, 10):.2f}")
    if args.recency_tau > 0:
        # дрейф каталога: свежие дни train важнее. День ленты — из сырых файлов (имена совпадают с файлами признаков)
        fts = {}
        root = Path(str(args.feats).split(",")[0])
        for f in sorted((root / "train").glob("*.parquet")):
            t_ = pq.read_table(Path(data) / "train" / "impressions" / f.name, columns=["feed_id", "timestamp"])
            fts.update(zip(t_.column("feed_id").to_numpy().tolist(), t_.column("timestamp").to_numpy().tolist()))
        ftr = tr.column("feed_id").to_numpy()
        uf, inv = np.unique(ftr, return_inverse=True)
        dd = (np.array([fts[x] for x in uf.tolist()], np.int64) + 3 * 3600) // 86400 - 20702
        rw = np.exp((dd[inv] - 14.0) / args.recency_tau).astype(np.float32)
        weight = rw if weight is None else weight * rw
        log(f"веса по давности (tau {args.recency_tau}): день 0 -> {np.exp(-14 / args.recency_tau):.3f}, день 13 -> {np.exp(-1 / args.recency_tau):.3f}")
    init = None
    if args.pal_run:
        # PAL для бустинга: стартовый скор строки train = выученная сетью поправка на позицию b(pos); деревья учат только rel.
        # На val/test стартовый скор 0 (позиции нет) -> предсказание = rel.
        import torch
        ck = torch.load(Path(args.pal_run) / "model.pt", map_location="cpu", weights_only=False)
        b = ck["state_dict"]["pos_bias.weight"].numpy().ravel().astype(np.float64)
        ptr = np.clip(np.nan_to_num(tr.column("pos").to_numpy(zero_copy_only=False), nan=0), 0, len(b) - 1).astype(np.int64)
        init = (b[ptr] - b[0]) * args.pal_scale
        log(f"PAL: b(pos) из {args.pal_run} x{args.pal_scale}: pos 0,1,5,20,100,200 -> " + " ".join(f"{(b[i] - b[0]) * args.pal_scale:+.2f}" for i in (0, 1, 5, 20, 100, 200)))
    dtr = lgb.Dataset(Xtr, ytr, group=groups(tr.column("feed_id").to_numpy()), feature_name=names, weight=weight,
                      categorical_feature=[c for c in CAT_COLS if c in names], free_raw_data=True, init_score=init)
    dva = lgb.Dataset(Xva, yva, group=groups(fva), reference=dtr)
    del Xtr
    log("обучение...")
    model = lgb.train(params(args), dtr, num_boost_round=args.rounds, valid_sets=[dva], valid_names=["val"],
                      callbacks=[lgb.early_stopping(args.early, verbose=False), lgb.log_evaluation(50),
                                 lgb_heartbeat(log, "train", args.heartbeat)])
    log(f"лучшая итерация {model.best_iteration}")
    res = {"best_iteration": model.best_iteration, "features": names}
    if args.use_pos:
        for v in [0, 5, 10, 20, 30, 50]:
            s = model.predict(set_pos(Xva, names, v), num_iteration=model.best_iteration)
            res[f"val_ndcg_pos{v}"] = ndcg(fva, s, yva)
            log(f"val NDCG (pos={v:>3}): {res[f'val_ndcg_pos{v}']:.5f}")
    s = model.predict(Xva, num_iteration=model.best_iteration)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"feed_id": va.column("feed_id"), "item_id": va.column("item_id"),
                             "target": va.column("target"), "score": s}), out / "val_pred.parquet")
    res["val_ndcg"] = ndcg(fva, s, yva)
    res["val_ndcg30"] = ndcg(fva, s, yva, 30)
    log(f"val NDCG = {res['val_ndcg']:.5f}   NDCG@30 = {res['val_ndcg30']:.5f}")
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "model.txt"), num_iteration=model.best_iteration)
    (out / "model_meta.json").write_text(json.dumps({"features": names, "pos_value": args.pos_value}))
    report_importance(model, names, out)
    te = load(args.feats, "test")
    st = model.predict(set_pos(matrix(te, names), names, args.pos_value), num_iteration=model.best_iteration)
    write_submission(data, te, st, out / "submission.parquet")
    (out / "metrics.json").write_text(json.dumps(res, indent=2))


# ----------------------------------------------------------------------- additive
def fit_pos_bias(r, pos, y, feed, b0=None, iters=20):
    """Поправка b(pos) при фиксированной релевантности r: максимизируем listwise-softmax
    правдоподобие  Σ_feeds Σ_i y_i log softmax(r + b[pos])_i  (диагональный Ньютон)."""
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(feed)]))
    Y = np.bincount(gid, y.astype(np.float64))[gid]
    b = np.zeros(301) if b0 is None else b0.copy()
    for _ in range(iters):
        sc = r + b[pos]
        m = np.maximum.reduceat(sc, start)[gid]
        e = np.exp(sc - m)
        p = e / np.bincount(gid, e)[gid]
        g = np.bincount(pos, y - Y * p, minlength=301)
        h = np.bincount(pos, Y * p * (1 - p), minlength=301)
        b += np.clip(g / (h + 1.0), -1, 1)
        b -= np.average(b[pos])
    return b


def cmd_additive(args, data):
    """Модель релевантности без pos + аддитивная поправка: score_train = r(x) + b(pos).
    b(pos) и r(x) уточняются по очереди (backfitting). На val/test — только r(x)."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tr = load(args.feats, "train", args.neg_frac, args.max_train_feeds)
    va = load(args.feats, "val")
    names = feature_names(tr, False)
    Xtr, ytr = matrix(tr, names), tr.column("target").to_numpy()
    ftr = tr.column("feed_id").to_numpy()
    ptr = np.clip(np.nan_to_num(tr.column("pos").to_numpy(zero_copy_only=False), nan=0), 0, 300).astype(np.int64)
    del tr
    Xva, yva = matrix(va, names), va.column("target").to_numpy()
    fva = va.column("feed_id").to_numpy()
    b = fit_pos_bias(np.zeros(len(ytr)), ptr, ytr, ftr)
    log("наивная кривая b(pos) [0,1,2,5,10,20,50,100,200]: " + " ".join(f"{b[i]:+.2f}" for i in [0, 1, 2, 5, 10, 20, 50, 100, 200]))
    dtr = lgb.Dataset(Xtr, ytr, group=groups(ftr), feature_name=names, init_score=b[ptr],
                      categorical_feature=[c for c in CAT_COLS if c in names], free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, group=groups(fva), reference=dtr)
    best, best_model, hist = -1, None, []
    for rnd in range(args.backfit + 1):
        if rnd:
            dtr.set_init_score(b[ptr])
        log(f"раунд {rnd}/{args.backfit}: обучение...")
        model = lgb.train(params(args), dtr, num_boost_round=args.rounds, valid_sets=[dva], valid_names=["val"],
                          callbacks=[lgb.early_stopping(args.early, verbose=False), lgb.log_evaluation(100),
                                     lgb_heartbeat(log, f"раунд {rnd}", args.heartbeat)])
        sv = model.predict(Xva, num_iteration=model.best_iteration)
        score = ndcg(fva, sv, yva)
        hist.append({"round": rnd, "iter": model.best_iteration, "val_ndcg": score, "b": b.tolist()})
        log(f"раунд {rnd}: iter={model.best_iteration} val NDCG = {score:.5f}")
        if score > best:
            best, best_model, best_sv = score, model, sv
        if rnd < args.backfit:
            log(f"предсказание на train ({len(Xtr):,} строк) для уточнения b(pos)...")
            r = model.predict(Xtr, num_iteration=model.best_iteration)
            b = fit_pos_bias(r, ptr, ytr, ftr, b0=b)
            log("уточнённая b(pos) [0,1,2,5,10,20,50,100,200]: " + " ".join(f"{b[i]:+.2f}" for i in [0, 1, 2, 5, 10, 20, 50, 100, 200]))
    model = best_model
    pq.write_table(pa.table({"feed_id": va.column("feed_id"), "item_id": va.column("item_id"),
                             "target": va.column("target"), "score": best_sv}), out / "val_pred.parquet")
    model.save_model(str(out / "model.txt"), num_iteration=model.best_iteration)
    (out / "model_meta.json").write_text(json.dumps({"features": names, "pos_value": None}))
    report_importance(model, names, out)
    te = load(args.feats, "test")
    st = model.predict(matrix(te, names), num_iteration=model.best_iteration)
    write_submission(data, te, st, out / "submission.parquet")
    (out / "metrics.json").write_text(json.dumps({"val_ndcg": best, "history": hist}, indent=2))
    log(f"лучший val NDCG = {best:.5f}")


def stage1_scores(path, t):
    meta = json.loads((Path(path).parent / "model_meta.json").read_text())
    m = lgb.Booster(model_file=str(path))
    X = set_pos(matrix(t, meta["features"]), meta["features"], meta["pos_value"])
    return m.predict(X).astype(np.float32)


# ----------------------------------------------------------------------- cv
def fold_of(user_id, k):
    """Фолд пользователя — общий для всей команды (см. PROTOCOL.md)."""
    u = np.asarray(user_id).astype(np.uint64)
    return (((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) % np.uint64(k)).astype(np.int64)


def fit_predict(args, names, X, y, f, w, preds, seed, label="", es=None, rounds=None, init=None):
    """init=(init_train, init_es, [init_pred...]) — стартовый скор (init_score) для LightGBM; деревья учат поправку."""
    """Обучить на (X,y,f[,w]).
    es=(Xe,ye,fe) — early stopping по этому набору; иначе ровно `rounds` итераций.
    preds — список матриц для предсказания. Возвращает (список предсказаний, число итераций, модель)."""
    cats = [c for c in CAT_COLS if c in names]
    if args.algo == "lgb":
        dtr = lgb.Dataset(X, y, group=groups(f), weight=w, feature_name=names, categorical_feature=cats,
                          init_score=None if init is None else init[0])
        p = params(args)
        p["seed"] = seed
        if es is not None:
            dva = lgb.Dataset(es[0], es[1], group=groups(es[2]), reference=dtr,
                              init_score=None if init is None else init[1])
            m = lgb.train(p, dtr, num_boost_round=args.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(args.early, verbose=False),
                                     lgb_heartbeat(log, label, args.heartbeat)])
            it = m.best_iteration
        else:
            m = lgb.train(p, dtr, num_boost_round=rounds, callbacks=[lgb_heartbeat(log, label, args.heartbeat)])
            it = rounds
        out = [m.predict(P, num_iteration=it) for P in preds]
        if init is not None:
            out = [o + ip for o, ip in zip(out, init[2])]
        return out, it, m
    import pandas as pd
    from catboost import CatBoostRanker, Pool

    def pool(XX, yy=None, ff=None, ww=None):
        df = pd.DataFrame(XX, columns=names)
        for c in cats:
            df[c] = df[c].fillna(-999).astype(np.int64)
        return Pool(df, label=yy, group_id=ff, cat_features=cats, group_weight=ww)

    kw = dict(loss_function="YetiRank", learning_rate=args.lr, depth=args.depth, l2_leaf_reg=args.l2,
              random_seed=seed, task_type="CPU" if args.cpu else "GPU", verbose=500, allow_writing_files=False,
              thread_count=args.threads if args.threads else -1)
    if es is not None:
        m = CatBoostRanker(iterations=args.rounds, eval_metric="NDCG:type=Base", od_type="Iter", od_wait=args.early,
                           use_best_model=True, **kw)
        m.fit(pool(X, y, f, w), eval_set=pool(*es))
        it = m.get_best_iteration() + 1
    else:
        m = CatBoostRanker(iterations=rounds, **kw)
        m.fit(pool(X, y, f, w))
        it = rounds
    return [m.predict(pool(P)) for P in preds], it, m


def init_prior(args, va, te):
    """Стартовый скор: сумма z-скоров (в ленте) моделей, обученных только на train (val_pred.parquet + submission.parquet).
    Формат --init-runs: runs\a,runs\b или runs\a:0.5,runs\b:1."""
    if args.with_train or args.algo != "lgb":
        raise SystemExit("--init-runs: только lgb и без --with-train")
    res = []
    for t, fname in [(va, "val_pred.parquet"), (te, "submission.parquet")]:
        fe = t.column("feed_id").to_numpy()
        kk = fe.astype(np.int64) * (1 << 31) + t.column("item_id").to_numpy().astype(np.int64)
        tot = np.zeros(t.num_rows)
        for spec in args.init_runs.split(","):
            path, _, wt = spec.partition(":")
            r = pq.read_table(Path(path) / fname, columns=["feed_id", "item_id", "score"])
            k = r.column("feed_id").to_numpy().astype(np.int64) * (1 << 31) + r.column("item_id").to_numpy().astype(np.int64)
            o = np.argsort(k)
            j = np.searchsorted(k[o], kk)
            assert (k[o][np.minimum(j, len(k) - 1)] == kk).all(), f"{path}: не все строки {fname}"
            sc = r.column("score").to_numpy().astype(np.float64)[o][j]
            tot += float(wt or 1.0) * feed_z_simple(fe, sc)
        res.append(args.init_scale * feed_z_simple(fe, tot))
    log(f"init_score: {args.init_runs}, масштаб {args.init_scale}; NDCG prior на val = "
        f"{ndcg(va.column('feed_id').to_numpy(), res[0], va.column('target').to_numpy()):.5f}")
    return res


def cmd_cv(args, data):
    """K фолдов по пользователям на val. С --with-train к обучению каждого фолда добавляется
    подвыборка train (флаг is_val=0, pos известен), а у val/test is_val=1 и pos=NaN:
    модель берёт объём из train, а калибруется на несмещённом val."""
    out = args.out
    va = load(args.feats, "val")
    te = load(args.feats, "test")
    names = feature_names(va, False)
    Xva, yva = matrix(va, names), va.column("target").to_numpy()
    Xte = matrix(te, names)
    fte = te.column("feed_id").to_numpy()
    if args.stage1:
        log(f"стекинг: добавляю скор {args.stage1}")
        Xva = np.column_stack([Xva, stage1_scores(args.stage1, va)])
        Xte = np.column_stack([Xte, stage1_scores(args.stage1, te)])
        names = names + ["stage1"]
    fva = va.column("feed_id").to_numpy()
    uva = va.column("user_id").to_numpy()
    Iva = Ite = None
    if args.init_runs:
        Iva, Ite = init_prior(args, va, te)
    Xtr = ytr = ftr = None
    if args.with_train:
        tr = load(args.feats, "train", args.neg_frac, args.max_train_feeds)
        base = list(names)
        Xtr = np.column_stack([matrix(tr, base), np.zeros(tr.num_rows, np.float32),
                               tr.column("pos").to_numpy(zero_copy_only=False).astype(np.float32)])
        ytr = tr.column("target").to_numpy()
        ftr = tr.column("feed_id").to_numpy()
        del tr
        Xva = np.column_stack([Xva, np.ones(len(Xva), np.float32), np.full(len(Xva), np.nan, np.float32)])
        Xte = np.column_stack([Xte, np.ones(len(Xte), np.float32), np.full(len(Xte), np.nan, np.float32)])
        names = names + ["is_val", "pos"]
        log(f"смешанное обучение: train {len(Xtr):,} строк + val (вес {args.val_weight})")
    fold = fold_of(uva, args.folds)
    oof = np.zeros(len(yva))
    st = np.zeros(len(Xte))
    iters = []
    model = None
    eta = Eta(args.folds * args.seeds)
    log(f"старт: {args.folds} фолдов x {args.seeds} сидов, {args.algo}")
    # ---- продолжение после обрыва: после каждого фолда сохраняем частичный результат
    out.mkdir(parents=True, exist_ok=True)
    part_path = out / "partial.npz"
    sig = json.dumps({k: str(v) for k, v in sorted(vars(args).items())})
    k0 = 0
    if part_path.exists():
        # with: файл обязательно закрывается (Windows не даёт заменить открытый файл)
        with np.load(part_path, allow_pickle=False) as z:
            ok = str(z["sig"]) == sig and len(z["oof"]) == len(oof) and len(z["st"]) == len(st)
            if ok:
                oof, st, iters, k0 = z["oof"].copy(), z["st"].copy(), z["iters"].tolist(), int(z["k_done"])
        log(f"ПРОДОЛЖАЮ: готово фолдов {k0}/{args.folds}" if ok else "partial.npz от другого запуска — начинаю заново")
    for k in range(k0, args.folds):
        va_m = fold == k
        tr_m = ~va_m
        # честный OOF: итерацию подбираем на СОСЕДНЕМ фолде, а не на том, где считаем оценку
        es_m = fold == (k + 1) % args.folds
        fit_m = tr_m & ~es_m

        def build(mask):
            if Xtr is not None:
                return (np.concatenate([Xtr, Xva[mask]]), np.concatenate([ytr, yva[mask]]),
                        np.concatenate([ftr, fva[mask]]),
                        np.concatenate([np.ones(len(Xtr), np.float32),
                                        np.full(int(mask.sum()), args.val_weight, np.float32)]))
            return Xva[mask], yva[mask], fva[mask], None

        for sd in range(args.seeds):
            seed = args.seed + 1000 * sd
            lab = f"фолд {k + 1}/{args.folds} сид {sd + 1}/{args.seeds}"
            X, y, f, w = build(fit_m)
            ini = None if Iva is None else (Iva[fit_m], Iva[es_m], [Iva[va_m], Ite])
            (o, s), it, model = fit_predict(args, names, X, y, f, w, [Xva[va_m], Xte], seed, lab,
                                            es=(Xva[es_m], yva[es_m], fva[es_m]), init=ini)
            if args.refit:
                # дообучение на всех 9 фолдах с найденным числом итераций (+10% на больший объём)
                X, y, f, w = build(tr_m)
                ini = None if Iva is None else (Iva[tr_m], None, [Iva[va_m], Ite])
                (o, s), it, model = fit_predict(args, names, X, y, f, w, [Xva[va_m], Xte], seed, lab + " refit",
                                                rounds=max(10, int(it * 1.1)), init=ini)
            del X
            oof[va_m] += feed_z_simple(fva[va_m], o) / args.seeds
            st += feed_z_simple(fte, s) / (args.folds * args.seeds)
            iters.append(int(it))
        log(f"fold {k + 1}/{args.folds}: iters={iters[-args.seeds:]} NDCG={ndcg(fva[va_m], oof[va_m], yva[va_m]):.5f}"
            f"  | {eta((k + 1 - k0) * args.seeds)}")
        tmp = out / "partial.tmp.npz"
        np.savez(tmp, oof=oof, st=st, iters=np.array(iters), k_done=k + 1, sig=np.array(sig))
        os.replace(tmp, part_path)
    res = {"oof_ndcg": ndcg(fva, oof, yva), "oof_ndcg30": ndcg(fva, oof, yva, 30), "iters": iters, "features": names}
    log(f"OOF val NDCG = {res['oof_ndcg']:.5f}   NDCG@30 = {res['oof_ndcg30']:.5f}")
    out.mkdir(parents=True, exist_ok=True)
    if model is None:
        pass
    elif args.algo == "lgb":
        report_importance(model, names, out)
    else:
        imp = model.get_feature_importance(type="PredictionValuesChange")
        order = np.argsort(-imp)
        lines = [f"{names[i]:<28}{imp[i] / imp.sum():8.2%}" for i in order]
        (out / "importance.txt").write_text("\n".join(lines), encoding="utf-8")
        log("топ-25 признаков:\n  " + "\n  ".join(lines[:25]))
    pq.write_table(pa.table({"feed_id": va.column("feed_id"), "item_id": va.column("item_id"),
                             "target": va.column("target"), "score": oof}), out / "oof_val.parquet")
    write_submission(data, te, st, out / "submission.parquet")
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    part_path.unlink(missing_ok=True)


def feed_z_simple(feed, s):
    """z-score скоров внутри ленты (строки ленты идут подряд)."""
    s = np.asarray(s, np.float64)
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(feed)]))
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    return (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "cv", "additive"])
    ap.add_argument("--feats", default="feats", type=Path)
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--objective", default="lambdarank", choices=["lambdarank", "rank_xendcg"])
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--min-leaf", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--early", type=int, default=100)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--neg-frac", type=float, default=1.0, help="доля негативов train (ускорение)")
    ap.add_argument("--max-train-feeds", type=int, default=0)
    ap.add_argument("--no-pos", dest="use_pos", action="store_false", help="не использовать pos в train")
    ap.add_argument("--pos-value", type=float, default=20.0, help="значение pos на val/test")
    ap.add_argument("--ips", type=float, default=0.0, help="степень IPS-весов позитивов (0 = выкл, пробовать 0.5-1)")
    ap.add_argument("--backfit", type=int, default=2, help="additive: число уточнений b(pos)")
    ap.add_argument("--heartbeat", type=int, default=180, help="строка прогресса не реже раза в N секунд")
    ap.add_argument("--algo", default="lgb", choices=["lgb", "catboost"], help="cv: LightGBM или CatBoost")
    ap.add_argument("--depth", type=int, default=8, help="catboost: глубина")
    ap.add_argument("--cpu", action="store_true", help="catboost: на CPU вместо GPU")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1, help="сколько моделей с разными seed усреднять в каждом фолде")
    ap.add_argument("--with-train", action="store_true", help="cv: добавить train к обучению каждого фолда")
    ap.add_argument("--no-refit", dest="refit", action="store_false",
                    help="cv: не дообучать на всех фолдах после подбора числа итераций")
    ap.add_argument("--val-weight", type=float, default=5.0, help="вес строк val при --with-train")
    ap.add_argument("--ff", type=float, default=0.8, help="feature_fraction")
    ap.add_argument("--l2", type=float, default=10.0, help="lambda_l2")
    ap.add_argument("--stage1", default=None)
    ap.add_argument("--recency-tau", type=float, default=0.0, help="train: вес ленты exp((день-14)/tau); 0 = выкл")
    ap.add_argument("--init-runs", default=None, help="cv: стартовый скор (init_score) из train-моделей")
    ap.add_argument("--init-scale", type=float, default=1.0, help="масштаб init_score (z-score в ленте)")
    ap.add_argument("--drop", default="", help="через запятую: признаки, которые не использовать")
    ap.add_argument("--pal-run", default="", help="train: стартовый скор = b(pos) из чекпойнта сети (PAL для бустинга), с --no-pos")
    ap.add_argument("--pal-scale", type=float, default=1.0, help="масштаб b(pos) для --pal-run")
    args = ap.parse_args()
    DROP.update(x.strip() for x in args.drop.split(",") if x.strip())
    data = find_root(args.data)
    {"train": cmd_train, "cv": cmd_cv, "additive": cmd_additive}[args.mode](args, data)


if __name__ == "__main__":
    main()
