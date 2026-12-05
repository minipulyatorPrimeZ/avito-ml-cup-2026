#!/usr/bin/env python3
"""Итоговые файлы команды: WZP-смесь конвейера B (Efresh_S989) и eq_kd7. Веса заданы заранее.

  eq_kd7     = равный z-бленд 7 учеников, ровно как blend_eq.py: сумма feed_z (z в ленте, ddof=0, +1e-9) в float64 -> float32;
  mix_ab_w50 = 0.5·WZP(Efresh_S989) + 0.5·WZP(eq_kd7)   — основная смесь;
  mix_ab_w70 = 0.7·WZP(Efresh_S989) + 0.3·WZP(eq_kd7)   — вариант с большим весом конвейера B;
  WZP = pipeline_b/build/b_common.wzp: 0.5·clip(z_ddof1, −3, 3) + 0.5·Φ⁻¹((r + 0.5)/n) внутри ленты.
Экспорт: float32 без ничьих внутри ленты (b_common.untie), строки по (feed_id, item_id), parquet через polars, 24 группы строк.

  python final/build_final.py --efresh runs/efresh_s989/submission.parquet --out runs/final_ab
Члены eq_kd7 по умолчанию берутся из AVITO_RUNS (runs)/<имя>/submission.parquet; другой список — --kd7-runs через запятую."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline_b" / "build"))
from b_common import (RUNS, Feeds, check_sub, content_sha256, current_writers, keyof, log, peak_mb,  # noqa: E402
                      read_keyed, sample_keys_equal, sha256, untie, wait_mem, write_sha_file, write_sub_polars, wzp)

# порядок важен: сумма float64 зависит от порядка членов (как в runs/eq_kd7/blend.json)
KD7 = ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_all_e10_s95", "nn_hz_lead_kd_e10_s96",
       "nn_hz_lead_kd_all_e10_s97", "nn_hz_lead_kd_b4_e10_s98", "nn_hz_lead_kd_all_e10_s99"]
MIXES = {"mix_ab_w50": (0.5, 0.5), "mix_ab_w70": (0.7, 0.3)}   # (вес B, вес eq_kd7)
ROW_GROUPS = 24


def feed_z(feed, s):
    """Копия 04_blend.feed_z: z-score внутри ленты; строки должны быть отсортированы по feed."""
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(feed)]))
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    return (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)


def read_sorted(path, cols):
    """Копия 04_blend.read_sorted."""
    t = pq.read_table(path, columns=cols)
    f = t.column("feed_id").to_numpy().astype(np.int64)
    i = t.column("item_id").to_numpy().astype(np.int64)
    o = np.lexsort((i, f))
    return {c: t.column(c).to_numpy()[o] for c in cols}


def eq_blend(runs):
    """Тест-часть blend_eq.py: та же арифметика, те же типы."""
    st = rt = None
    for r in runs:
        t = read_sorted(Path(r) / "submission.parquet", ["feed_id", "item_id", "score"])
        if rt is None:
            rt, st = t, 0
        if not (np.array_equal(rt["feed_id"], t["feed_id"]) and np.array_equal(rt["item_id"], t["item_id"])):
            raise ValueError(f"Член eq_kd7 имеет другой набор ключей (feed_id, item_id): {r}")
        st = st + feed_z(t["feed_id"], t["score"].astype(np.float64))
    assert np.isfinite(st).all()
    return rt["feed_id"].astype(np.int32), rt["item_id"].astype(np.int32), st.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--efresh", type=Path, default=RUNS / "efresh_s989" / "submission.parquet", help="Efresh_S989 (выход build_efresh.py)")
    ap.add_argument("--kd7-runs", default=",".join(str(RUNS / n) for n in KD7))
    ap.add_argument("--out", type=Path, default=RUNS / "final_ab")
    a = ap.parse_args()
    runs = a.kd7_runs.split(",")
    assert len(runs) == 7, "eq_kd7 — ровно 7 членов"
    wait_mem()
    rep = {"env": current_writers(), "efresh": {"path": str(a.efresh), "sha256": sha256(a.efresh)},
           "kd7_runs": [{"run": Path(r).name, "sha256": sha256(Path(r) / "submission.parquet")} for r in runs]}

    # 1. eq_kd7 из 7 учеников (как blend_eq.py; файл пишется pyarrow, как у него)
    feed, item, kd7 = eq_blend(runs)
    key = keyof(feed, item)
    assert np.all(key[1:] > key[:-1])
    F = Feeds(feed)
    od = a.out / "eq_kd7"
    od.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"feed_id": pa.array(feed), "item_id": pa.array(item), "score": pa.array(kd7)}), od / "submission.parquet")
    rep["eq_kd7"] = {"file": str(od / "submission.parquet"), "sha256": write_sha_file(od / "submission.parquet"),
                     "content_sha256": content_sha256(feed, item, kd7), **check_sub(feed, item, kd7, F)}
    log(f"eq_kd7: sha256 {rep['eq_kd7']['sha256'][:8]}…, content {rep['eq_kd7']['content_sha256'][:8]}…")
    rep["sample_keys_equal"] = sample_keys_equal(key)
    if rep["sample_keys_equal"] is False:
        raise ValueError("Ключи eq_kd7 отличаются от sample_submission")

    # 2. WZP обеих половин в одном порядке строк
    W_b = wzp(read_keyed(a.efresh, key), F)
    W_kd = wzp(kd7, F)
    del kd7
    log(f"WZP готовы, пик памяти {peak_mb()} МБ")

    # 3. смеси
    for name, (wb, wk) in MIXES.items():
        sc = wb * W_b + wk * W_kd
        s32, nudged = untie(sc, F)
        hyg = check_sub(feed, item, s32, F)
        assert hyg["rows"] == 2_904_806 and hyg["feeds"] == 28_595 and hyg["nan_or_inf"] == 0 and hyg["dup_keys"] == 0, hyg
        assert hyg["tied_rows_in_feed"] == 0, hyg
        o = a.out / name
        p = o / "submission.parquet"
        h = write_sub_polars(p, feed, item, s32, ROW_GROUPS)
        shutil.copyfile(p, o / f"submission_{name}.parquet")   # копия для загрузки на сайт
        r = {"formula": f"{wb}*WZP(Efresh_S989) + {wk}*WZP(eq_kd7)", "file": str(p), "sha256": h,
             "content_sha256": content_sha256(feed, item, s32), "f32_ulp_nudged_rows": nudged, **hyg}
        (o / "blend.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
        rep[name] = r
        log(f"{name}: sha256 {h[:8]}…, content {r['content_sha256'][:8]}…, ulp-сдвигов {nudged}")
        del sc, s32
    rep["peak_mb"] = peak_mb()
    (a.out / "build_final.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"готово: {a.out}, пик памяти {rep['peak_mb']} МБ")


if __name__ == "__main__":
    main()
