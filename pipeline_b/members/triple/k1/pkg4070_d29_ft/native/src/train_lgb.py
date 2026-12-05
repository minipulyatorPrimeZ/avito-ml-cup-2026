"""Recipe-driven LightGBM experiment.  python -m src.train_lgb queue/running/<id>.json

Evaluation protocol (frozen, see R1.md):
  val is split once by hash(user_id or feed_id) into VAL_ES (25%, early stopping for train modes)
  and VAL_EVAL (75%). Every mode reports NDCG on VAL_EVAL:
    val_kfold : 5-fold GroupKFold by user over all val; OOF scores; ES on an inner 10% of each train fold.
    train     : fit on train subset, ES on VAL_ES, report VAL_EVAL.
    train+val : fit on train subset + VAL_ES (weighted); ES on 10% of train feeds; report VAL_EVAL.
Outputs runs/<id>/: result.json, val_pred.parquet (feed_id,item_id,score,target), test_pred.parquet,
and submissions/<id>.parquet if export_test."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil

from src import data, export, metric, recipe

KEYS = {"feed_id", "timestamp", "user_id", "item_id", "cand_idx", "target", "pos", "category_id"}
BASE_PARAMS = {
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.7,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1,
    "lambdarank_truncation_level": 300, "eval_at": [300],
}


def group_key(df: pl.DataFrame) -> pl.Expr:
    return pl.when(pl.col("user_id") > 0).then(pl.col("user_id").cast(pl.Int64)).otherwise(-pl.col("feed_id").cast(pl.Int64))


def val_split(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(((group_key(df).hash(seed=42) % 4) == 0).alias("_es"))


def load_cached_with_addons(split: str, cfg: dict, version: str, addons: list[str]) -> pl.DataFrame:
    df = data.load_cached(split, cfg=cfg, version=version)
    for addon in addons:
        addon_dir = Path(cfg["cache_dir"]) / split / addon
        paths = sorted(addon_dir.glob("*.parquet"))
        assert paths, f"no parquet files for addon {addon!r} in {addon_dir}"
        features = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
        keys = ["feed_id", "cand_idx"]
        assert features.select(pl.struct(keys).n_unique()).item() == len(features), f"duplicate keys in addon {addon!r}"
        assert not features.select(pl.any_horizontal(pl.all().is_null()).any()).item(), f"null in addon {addon!r}"
        marker = "__addon_matched"
        assert marker not in df.columns and marker not in features.columns
        features = features.with_columns(pl.lit(True).alias(marker))
        n_rows = len(df)
        df = df.join(features, on=["feed_id", "cand_idx"], how="left", maintain_order="left")
        assert len(df) == n_rows, f"addon {addon!r} changed row count for {split}: {n_rows} -> {len(df)}"
        assert df[marker].null_count() == 0, f"unmatched rows in addon {addon!r} for {split}"
        df = df.drop(marker)
    return df


def feature_list(df: pl.DataFrame, r: dict) -> list[str]:
    feats = r.get("features") or [c for c in df.columns if c not in KEYS and not c.startswith("_")
                                   and df.schema[c].is_numeric()]
    feats = [f for f in feats if f not in set(r.get("drop_features", []))]
    if r.get("pos_mode", "none") != "none":
        feats = feats + ["pos"]
    return feats


def prep_train(df: pl.DataFrame, r: dict) -> pl.DataFrame:
    if r.get("only_pos_feeds", True):
        df = df.filter(pl.col("target").max().over("feed_id") > 0)
    keep = r.get("neg_downsample", 1.0)
    if keep < 1.0:
        rnd = (pl.struct("feed_id", "item_id").hash(seed=7) % 10_000) / 10_000
        df = df.filter((pl.col("target") == 1) | (rnd < keep))
    return df


def fit(train: pl.DataFrame, valid: pl.DataFrame | None, feats: list[str], r: dict, seed: int,
        weight: np.ndarray | None = None) -> lgb.Booster:
    import lightgbm as lgb

    if weight is not None:
        train = train.with_columns(pl.Series("__fit_weight", weight))
    train = train.sort("feed_id")
    if weight is not None:
        weight = train["__fit_weight"].to_numpy()
    if r.get("weight_mode", "none") == "inv_M":
        inv = 1.0 / train["M"].to_numpy()
        assert np.isfinite(inv).all() and (inv > 0).all(), "M must be finite and positive"
        inv = inv / inv.mean()
        weight = inv if weight is None else weight * inv
    params = {**BASE_PARAMS, **r.get("params", {}), "seed": seed,
              "objective": {"lgb_lambdarank": "lambdarank", "lgb_xendcg": "rank_xendcg",
                            "lgb_binary": "binary"}[r["model"]],
              "num_threads": r.get("num_threads", psutil.cpu_count(logical=False) or 4)}
    if params["objective"] != "lambdarank":
        params.pop("lambdarank_truncation_level", None)
    if params["objective"] == "binary":
        params["metric"] = "binary_logloss"
    else:
        params["metric"] = "ndcg"
    grp = train.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
    dtr = lgb.Dataset(train.select(feats).to_numpy(), train["target"].to_numpy(), group=grp,
                      weight=weight, feature_name=feats, free_raw_data=True)
    sets, cbs = [dtr], [lgb.log_evaluation(200)]
    if valid is not None and len(valid):
        valid = valid.sort("feed_id")
        vg = valid.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
        sets.append(lgb.Dataset(valid.select(feats).to_numpy(), valid["target"].to_numpy(), group=vg, reference=dtr))
        cbs.append(lgb.early_stopping(100, verbose=False))
    return lgb.train(params, dtr, num_boost_round=int(r.get("num_boost_round", 2000)), valid_sets=sets[1:] or None,
                     callbacks=cbs)


def predict(models: list[lgb.Booster], df: pl.DataFrame, feats: list[str], const_pos: float | None, num_threads: int | None = None) -> np.ndarray:
    if const_pos is not None:
        df = df.with_columns(pl.lit(const_pos, dtype=pl.Float32).alias("pos"))
    x = df.select(feats).to_numpy()
    kwargs = {"num_threads": num_threads} if num_threads is not None else {}
    return np.mean([m.predict(x, num_iteration=m.best_iteration or None, **kwargs) for m in models], axis=0)


def run(recipe_path: str) -> dict:
    t0 = time.time()
    r = recipe.load(recipe_path)
    assert r["train_on"] == "val_kfold" or not r["addons"], \
        "addons are currently supported only for train_on=val_kfold"
    cfg = data.load_cfg()
    fv = r.get("feature_version", "v0")
    out = Path("runs") / r["id"]
    out.mkdir(parents=True, exist_ok=True)
    for flag in ["model", "train_on", "pos_mode", "neg_downsample", "train_files", "val_weight", "seeds"]:
        if flag in r:
            print(f"FLAG {flag}={r[flag]} active", flush=True)
    val = val_split(load_cached_with_addons("val", cfg, fv, r["addons"]))
    feats = feature_list(val if r["train_on"] == "val_kfold" else val.with_columns(pl.lit(0.0).alias("pos")), r)
    seeds = r.get("seeds", [0])
    const_pos = None
    models_all: list[lgb.Booster] = []
    best_iters = []

    if r["train_on"] == "val_kfold":
        from sklearn.model_selection import GroupKFold
        g = val.select(group_key(val)).to_series().to_numpy()
        val = val.with_columns(pl.lit(np.nan).alias("score"))
        oof = np.zeros(len(val))
        for k, (tr_i, te_i) in enumerate(GroupKFold(5).split(np.zeros(len(val)), groups=g)):
            tr = val[tr_i]
            if r.get("es_mode", "inner") == "fixed":
                fit_tr, fit_valid = tr, None
            else:
                inner = (tr.select(group_key(tr).hash(seed=k) % 10 == 0).to_series())
                fit_tr, fit_valid = tr.filter(~inner), tr.filter(inner)
            ms = [fit(fit_tr, fit_valid, feats, r, s) for s in seeds]
            best_iters.extend({"fold": k, "seed": seed, "iteration": m.best_iteration or m.current_iteration()}
                              for seed, m in zip(seeds, ms))
            oof[te_i] = predict(ms, val[te_i], feats, None, r.get("num_threads"))
            models_all += ms
        val = val.with_columns(pl.Series("score", oof))
        del tr, fit_tr, fit_valid, ms
        gc.collect()
    else:
        tr = prep_train(data.load_cached("train", int(r["train_files"]), cfg=cfg, version=fv), r)
        if r.get("pos_mode", "none") != "none":
            const_pos = 0.0 if r["pos_mode"] == "const0" else float(tr["pos"].median())
        es = val.filter(pl.col("_es"))
        if r["train_on"] == "train":
            models_all = [fit(tr, es.with_columns(pl.lit(const_pos or 0.0, dtype=pl.Float32).alias("pos")), feats, r, s)
                          for s in seeds]
        else:  # train+val
            fold = (tr.select(pl.col("feed_id").hash(seed=3) % 10 == 0).to_series())
            cols = list(dict.fromkeys([*feats, "feed_id", "target"] + (["M"] if r.get("weight_mode", "none") == "inv_M" else [])))
            both = pl.concat([tr.filter(~fold).select(cols),
                              es.select(cols)], how="vertical_relaxed").sort("feed_id")
            w = np.where(np.isin(both["feed_id"].to_numpy(), es["feed_id"].unique().to_numpy()),
                         float(r.get("val_weight", 3.0)), 1.0)
            models_all = [fit(both, tr.filter(fold), feats, r, s, weight=w) for s in seeds]
        best_iters.extend({"fold": None, "seed": seed, "iteration": m.best_iteration or m.current_iteration()}
                          for seed, m in zip(seeds, models_all))
        val = val.with_columns(pl.Series("score", predict(models_all, val, feats, const_pos, r.get("num_threads"))))

    ev = val.filter(~pl.col("_es"))
    fids, per_feed = metric.ndcg_per_feed(ev["feed_id"].to_numpy(), ev["target"].to_numpy(), ev["score"].to_numpy())
    res = {"id": r["id"], "val_eval_ndcg": float(per_feed.mean()), "n_eval_feeds": int(len(fids)),
           "val_full_ndcg": metric.ndcg_frame(val), "features": feats, "n_features": len(feats),
           "best_iters": best_iters, "relative_feature_version": data.RELATIVE_FEATURE_VERSION}
    val.select("feed_id", "item_id", "score", "target", "_es").write_parquet(out / "val_pred.parquet")
    np.save(out / "per_feed.npy", np.stack([fids, per_feed]))

    if r.get("control"):
        cp = Path("runs") / r["control"] / "per_feed.npy"
        if cp.exists():
            cf, cv = np.load(cp)
            m = dict(zip(cf.astype(np.int64), cv))
            common = np.array([f in m for f in fids.astype(np.int64)])
            res["vs_control"] = metric.paired_bootstrap(per_feed[common], np.array([m[f] for f in fids[common].astype(np.int64)]))

    del ev
    gc.collect()
    imp = models_all[0].feature_importance("gain")
    res["top_features"] = sorted(zip(feats, map(float, imp)), key=lambda x: -x[1])[:15]
    if r.get("full_fit"):
        rounds = max(1, int(round(np.mean([x["iteration"] for x in best_iters]) * 1.1)))
        res["full_fit_rounds"] = rounds
        full_recipe = {**r, "num_boost_round": rounds}
        full_models = [fit(val, None, feats, full_recipe, seed) for seed in seeds]

    if r.get("export_test", True):
        del val
        gc.collect()
        test = load_cached_with_addons("test", cfg, fv, r["addons"])
        if r.get("full_fit"):
            fold_test = test.with_columns(pl.Series("score", predict(models_all, test, feats, const_pos, r.get("num_threads"))))
            res["folds_submission"] = f"submissions/{r['id']}_folds.parquet"
            res["folds_submission_sha256"] = export.write_submission(
                fold_test, res["folds_submission"], cfg["sample_submission"], tiebreak=r.get("tiebreak", "f1"))
            del fold_test
        test_models = full_models if r.get("full_fit") else models_all
        test = test.with_columns(pl.Series("score", predict(test_models, test, feats, const_pos, r.get("num_threads"))))
        test.select("feed_id", "item_id", "score", r.get("tiebreak", "f1")).write_parquet(out / "test_pred.parquet")
        sha = export.write_submission(test, Path("submissions") / f"{r['id']}.parquet", cfg["sample_submission"],
                                      tiebreak=r.get("tiebreak", "f1"))
        res["submission"] = f"submissions/{r['id']}.parquet"
        res["submission_sha256"] = sha
    res["minutes"] = round((time.time() - t0) / 60, 1)
    res["peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2**30, 2) if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    (out / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("features", "top_features")}), flush=True)
    return res


if __name__ == "__main__":
    run(sys.argv[1])
