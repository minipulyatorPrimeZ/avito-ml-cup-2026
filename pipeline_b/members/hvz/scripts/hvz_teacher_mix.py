"""g153 · учитель + внешний z-нормированный канал (смешанный учитель Fable L1).

    python hvz_teacher_mix.py --teacher T.npy --external E.(npy|parquet) --weight w [--scale teacher_std|unit] --out O.npy

T — их учитель (05_build_teacher.py average: центрированное по ленте среднее логитов членов, порядок flat hivaze,
246 745 836 значений). E — внешний канал: .npy в том же порядке flat или .parquet с колонками feed_id, item_id, score
(сопоставление по ключам; повторы (feed_id, item_id) внутри ленты — по порядку появления). z(E) — per-feed z-score
строго по конечной маске (np.isfinite, std + 1e-9). По умолчанию любые NaN/Inf в T/E или несовпадение ключей
выбрасывают ValueError; с явным флагом --allow-nonfinite не-конечные значения E маскируются до mean/std и получают z = 0.

    T' = центр_ленты((1 - w) · T + w · s · z(E)),  s = std(T) в ленте (scale teacher_std) или 1 (unit)

При scale teacher_std внешний канал входит в масштабе учителя (температура softmax учителя в ленте почти не меняется).
Отчёт (--report): корреляция T и E, доля/счётчики конечных значений и ключей, средний std, сколько лент.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _validate_feed_layout(n: int, offsets: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offs = np.asarray(offsets, dtype=np.int64)
    szs = np.asarray(sizes, dtype=np.int64)
    if offs.ndim != 1 or szs.ndim != 1 or len(offs) != len(szs):
        raise ValueError(f"некорректная раскладка лент: offsets={offs.shape}, sizes={szs.shape}")
    if len(szs) > 0:
        if np.any(szs <= 0):
            raise ValueError("размеры лент должны быть положительными")
        if int(szs.sum()) != n:
            raise ValueError(f"сумма размеров лент {int(szs.sum())} != длине массива {n}")
    elif n != 0:
        raise ValueError(f"пустой список лент при длине массива {n}")
    return offs, szs


def centre_per_feed_64(scores: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Центрирование внутри ленты в float64 (идентично avito_ranker.training.teacher.centre_per_feed)."""
    vals = np.asarray(scores, dtype=np.float64)
    offs, szs = _validate_feed_layout(len(vals), offsets, sizes)
    if len(szs) == 0:
        return vals.copy()
    means = np.add.reduceat(vals, offs) / szs
    return vals - np.repeat(means, szs)


def masked_feed_zscore(scores: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Per-feed z-score в float32 строго по конечным элементам (np.isfinite); не-конечные -> 0.0."""
    x = np.asarray(scores, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"ожидался 1D массив, получено {x.shape}")
    offs, szs = _validate_feed_layout(len(x), offsets, sizes)
    if len(szs) == 0:
        return np.zeros(0, dtype=np.float32)
    finite = np.isfinite(x)
    vals = np.where(finite, x.astype(np.float64), 0.0)
    cnt = np.add.reduceat(finite.astype(np.int64), offs)
    denom = np.maximum(cnt, 1)
    mean_f = np.add.reduceat(vals, offs) / denom
    mean_rep = np.repeat(mean_f, szs)
    diff = np.where(finite, vals - mean_rep, 0.0)
    var_f = np.add.reduceat(diff * diff, offs) / denom
    sd_rep = np.repeat(np.sqrt(var_f) + 1e-9, szs)
    return np.where(finite, (vals - mean_rep) / sd_rep, 0.0).astype(np.float32)


def align_parquet_frame(feeds_df, cand_item_id: np.ndarray, ext_df) -> tuple[np.ndarray, dict[str, int | bool]]:
    """Выровнять внешний parquet по (feed_id, item_id, cum_count) с проверкой 1:1 покрытия ключей."""
    import polars as pl  # noqa: PLC0415

    req_cols = ("feed_id", "item_id", "score")
    missing_cols = [c for c in req_cols if c not in ext_df.columns]
    if missing_cols:
        raise ValueError(f"во внешнем parquet нет колонок: {missing_cols}")
    for id_col in ("feed_id", "item_id"):
        if not ext_df.schema[id_col].is_integer():
            raise ValueError(f"колонка {id_col} должна быть целочисленной, получено {ext_df.schema[id_col]}")
        nulls = int(ext_df[id_col].null_count())
        if nulls:
            raise ValueError(f"колонка {id_col} содержит {nulls} null-значений")

    sizes = feeds_df["M"].to_numpy().astype(np.int64)
    expected_rows = int(sizes.sum())
    cand_items = np.asarray(cand_item_id, dtype=np.int64)
    if len(cand_items) != expected_rows:
        raise ValueError(f"длина cand_item_id {len(cand_items)} != сумме M {expected_rows}")

    keys = pl.DataFrame(
        {
            "feed_id": np.repeat(feeds_df["feed_id"].to_numpy().astype(np.int64), sizes),
            "item_id": cand_items,
            "row": np.arange(expected_rows, dtype=np.int64),
        }
    ).with_columns(pl.cum_count("row").over(["feed_id", "item_id"]).alias("k"))

    ext_rows = int(ext_df.height)
    ext_keyed = (
        ext_df.select(["feed_id", "item_id", "score"])
        .with_columns(
            pl.col("feed_id").cast(pl.Int64),
            pl.col("item_id").cast(pl.Int64),
            pl.lit(1, dtype=pl.UInt8).alias("_matched"),
        )
        .with_row_index("i")
        .with_columns(pl.cum_count("i").over(["feed_id", "item_id"]).alias("k"))
        .drop("i")
    )

    joined = keys.join(ext_keyed, on=["feed_id", "item_id", "k"], how="left").sort("row")
    matched_keys = int(joined["_matched"].fill_null(0).sum())
    missing_keys = expected_rows - matched_keys
    extra_keys = ext_rows - matched_keys
    key_stats: dict[str, int | bool] = {
        "keys_expected": expected_rows,
        "keys_external": ext_rows,
        "keys_matched": matched_keys,
        "keys_missing": missing_keys,
        "keys_extra": extra_keys,
        "key_alignment_ok": (missing_keys == 0 and extra_keys == 0 and ext_rows == expected_rows),
    }
    if not key_stats["key_alignment_ok"]:
        raise ValueError(
            f"несовпадение ключей внешнего parquet: expected={expected_rows}, external={ext_rows}, "
            f"matched={matched_keys}, missing={missing_keys}, extra={extra_keys}"
        )
    return joined["score"].cast(pl.Float32).fill_null(np.nan).to_numpy(), key_stats


def align_parquet(file: Path) -> tuple[np.ndarray, dict[str, int | bool]]:
    import polars as pl  # noqa: PLC0415

    from avito_ranker.data.flatten import read_feeds, read_flat  # noqa: PLC0415

    feeds = read_feeds("train")
    cand_item_id = np.asarray(read_flat("train", "cand_item_id", mmap=False))
    ext = pl.read_parquet(file, columns=["feed_id", "item_id", "score"])
    return align_parquet_frame(feeds, cand_item_id, ext)


def mix_teacher(
    teacher: np.ndarray,
    ext: np.ndarray,
    offsets: np.ndarray,
    sizes: np.ndarray,
    weight: float,
    scale: str = "teacher_std",
    allow_nonfinite: bool = False,
    key_stats: dict[str, int | bool] | None = None,
    external_format: str = "npy",
    out_path: Path | None = None,
) -> tuple[np.ndarray, dict]:
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"--weight должен быть в [0, 1], получено {weight}")
    if scale not in ("teacher_std", "unit"):
        raise ValueError(f"неизвестный scale={scale!r}")

    t_arr = np.asarray(teacher, dtype=np.float32)
    e_arr = np.asarray(ext, dtype=np.float32)
    offs, szs = _validate_feed_layout(len(t_arr), offsets, sizes)
    n = len(t_arr)
    if t_arr.shape != (n,):
        raise ValueError(f"учитель: {t_arr.shape}, ожидалось ({n},)")
    if e_arr.shape != (n,):
        raise ValueError(f"внешний канал: {e_arr.shape}, ожидалось ({n},) в порядке flat hivaze")

    t_finite = np.isfinite(t_arr)
    t_finite_cnt = int(t_finite.sum())
    t_nonfinite_cnt = n - t_finite_cnt
    if t_nonfinite_cnt > 0:
        raise ValueError(f"учитель содержит {t_nonfinite_cnt} из {n} не-конечных значений (NaN/Inf)")

    e_finite = np.isfinite(e_arr)
    e_finite_cnt = int(e_finite.sum())
    e_nonfinite_cnt = n - e_finite_cnt
    if e_nonfinite_cnt > 0 and not allow_nonfinite:
        raise ValueError(
            f"внешний канал содержит {e_nonfinite_cnt} из {n} не-конечных значений (NaN/Inf); "
            "передайте --allow-nonfinite для явного маскирования"
        )

    z = masked_feed_zscore(e_arr, offs, szs)
    if scale == "teacher_std":
        t64 = t_arr.astype(np.float64)
        mean = np.add.reduceat(t64, offs) / szs
        var = np.add.reduceat((t64 - np.repeat(mean, szs)) ** 2, offs) / szs
        s = np.repeat(np.sqrt(var), szs).astype(np.float32)
    else:
        s = np.ones(n, dtype=np.float32)

    mixed = (1.0 - weight) * t_arr.astype(np.float64) + weight * (s * z).astype(np.float64)
    out = centre_per_feed_64(mixed, offs, szs).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("выходной массив смешанного учителя содержит не-конечные значения")

    zt = masked_feed_zscore(t_arr, offs, szs)
    cnt_finite = np.add.reduceat(e_finite.astype(np.int64), offs)
    prod = np.add.reduceat(np.where(e_finite, (zt * z).astype(np.float64), 0.0), offs) / np.maximum(cnt_finite, 1)
    multi = (szs > 1) & (cnt_finite > 1)
    multi_t = szs > 1
    ks = key_stats or {
        "keys_expected": n,
        "keys_external": n,
        "keys_matched": n,
        "keys_missing": 0,
        "keys_extra": 0,
        "key_alignment_ok": True,
    }
    report = {
        "rows": n,
        "feeds": int(len(szs)),
        "weight": float(weight),
        "scale": scale,
        "allow_nonfinite": bool(allow_nonfinite),
        "external_format": external_format,
        "teacher_finite_count": t_finite_cnt,
        "teacher_nonfinite_count": t_nonfinite_cnt,
        "external_finite_count": e_finite_cnt,
        "external_nonfinite_count": e_nonfinite_cnt,
        "external_finite_share": round(float(e_finite_cnt / n), 6) if n else 1.0,
        "external_nan_share": round(float(e_nonfinite_cnt / n), 6) if n else 0.0,
        "feeds_with_nonfinite_external": int(np.sum(cnt_finite < szs)),
        "feeds_all_nonfinite_external": int(np.sum(cnt_finite == 0)),
        **ks,
        "mean_feed_corr_teacher_external": round(float(prod[multi].mean()), 6) if multi.any() else 0.0,
        "mean_teacher_feed_std": round(float(s[offs[multi_t]].mean()), 6) if (scale == "teacher_std" and multi_t.any()) else 1.0,
        "out": str(out_path) if out_path is not None else "",
    }
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--external", type=Path, required=True)
    ap.add_argument("--weight", type=float, required=True)
    ap.add_argument("--scale", choices=("teacher_std", "unit"), default="teacher_std")
    ap.add_argument("--allow-nonfinite", action="store_true",
                    help="разрешить NaN/Inf во внешнем канале с маскированием в z-score (по умолчанию ValueError)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args()
    if not 0 <= a.weight <= 1:
        raise ValueError(f"--weight должен быть в [0, 1], получено {a.weight}")

    from avito_ranker.data.flatten import read_feeds  # noqa: PLC0415

    feeds = read_feeds("train")
    sizes = feeds["M"].to_numpy().astype(np.int64)
    offsets = feeds["cand_off"].to_numpy().astype(np.int64)
    teacher = np.load(a.teacher).astype(np.float32)
    n = int(sizes.sum())
    if teacher.shape != (n,):
        raise ValueError(f"учитель: {teacher.shape}, ожидалось ({n},)")

    if a.external.suffix == ".parquet":
        ext, key_stats = align_parquet(a.external)
        ext_fmt = "parquet"
    else:
        ext = np.load(a.external).astype(np.float32)
        if ext.shape != (n,):
            raise ValueError(f"внешний канал: {ext.shape}, ожидалось ({n},) в порядке flat hivaze")
        key_stats = {
            "keys_expected": n,
            "keys_external": n,
            "keys_matched": n,
            "keys_missing": 0,
            "keys_extra": 0,
            "key_alignment_ok": True,
        }
        ext_fmt = "npy"

    out, report = mix_teacher(
        teacher,
        ext,
        offsets,
        sizes,
        weight=a.weight,
        scale=a.scale,
        allow_nonfinite=a.allow_nonfinite,
        key_stats=key_stats,
        external_format=ext_fmt,
        out_path=a.out,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".part.npy")
    np.save(tmp, out)
    os.replace(tmp, a.out)

    print(json.dumps(report), flush=True)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
