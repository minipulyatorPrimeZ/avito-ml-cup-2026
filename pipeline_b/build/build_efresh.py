#!/usr/bin/env python3
"""Конвейер B: итоговый файл половины B — Efresh_S989 (sha256 631008fb…) из трёх готовых предиктов test.

  Efresh_S989 = WZP(S989)                          в лентах без маршрута,
              = 0.6·WZP(S989) + 0.4·M              в лентах fresh50 (доля свежих холодных строк >= 0.5, см. build_gate.py),
  S989 = FD_me16dedup_S989_wzrp_sym_tr_a16_4aeadd35: 0.84·HWZRP(№8) + 0.16·HWZRP(ученик me16dedup s989),
  M    = FD_H3_D7w100_e7f394c0: WZP-смесь 9 моделей, обученных только на train (смесь для холодных лент).
WZP — b_common.wzp. Повторяет исходный сборщик B (e_fresh_build.py) операция в операцию, включая порядок и типы
(0.4·M считается во float32, как numpy делает для float-скаляра на float32-массиве).
Эта команда собирает тестовый экспорт из упакованных входов.
  python pipeline_b/build/build_efresh.py --out runs/efresh_s989       # + --e-abs-out runs/e_s989: ещё E_S989 (маршрут cold50)"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import (ART_B, RUNS, check_sub, content_sha256, current_writers, log, peak_mb, read_keyed,  # noqa: E402
                      sample_keys_equal, sha256, wait_mem, write_sub_polars, wzp)
from build_gate import fresh_gate, summary  # noqa: E402

W = 0.4
ROW_GROUPS = 20
S989_NAME = "FD_me16dedup_S989_wzrp_sym_tr_a16_4aeadd35.parquet"
M_NAME = "FD_H3_D7w100_e7f394c0.parquet"


def route(Wb, M, gate_feed, F):
    return np.where(gate_feed[F.fi], (1 - W) * Wb + W * M, Wb)


def write(out_dir, name, g, sc, row_groups):
    s32 = sc.astype(np.float32)
    hyg = check_sub(g["feed"], g["item"], s32, g["F"])
    assert hyg["rows"] == 2_904_806 and hyg["feeds"] == 28_595 and hyg["nan_or_inf"] == 0 and hyg["dup_keys"] == 0, hyg
    p = Path(out_dir) / "submission.parquet"
    h = write_sub_polars(p, g["feed"], g["item"], s32, row_groups)
    shutil.copyfile(p, Path(out_dir) / f"submission_{name}.parquet")   # копия для загрузки на сайт, как в blend_eq.py
    rep = {"file": str(p), "sha256": h, "content_sha256": content_sha256(g["feed"], g["item"], s32), **hyg}
    log(f"{name}: sha256 {h[:8]}…, content {rep['content_sha256'][:8]}…, {hyg}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s989", type=Path, default=ART_B / "inputs" / S989_NAME)
    ap.add_argument("--m", type=Path, default=ART_B / "inputs" / M_NAME)
    ap.add_argument("--base-test", type=Path, default=ART_B / "inputs" / "base_test.parquet")
    ap.add_argument("--base-val", type=Path, default=ART_B / "inputs" / "base_val.parquet")
    ap.add_argument("--out", type=Path, default=RUNS / "efresh_s989")
    ap.add_argument("--e-abs-out", type=Path, default=None,
                    help="если задано — ещё E_S989 (тот же рецепт с маршрутом cold50, d14143c4) в эту папку")
    ap.add_argument("--row-groups", type=int, default=ROW_GROUPS,
                    help="групп строк в parquet; 20 — как в исходных файлах B (разбиение унаследовано от файла №8)")
    a = ap.parse_args()
    wait_mem()
    rep = {"recipe": "where(fresh50, 0.6*WZP(S989) + 0.4*M, WZP(S989))", "env": current_writers(),
           "inputs": {nm: {"path": str(p), "sha256": sha256(p)} for nm, p in
                      (("S989", a.s989), ("M_H3_D7w100", a.m), ("base_test", a.base_test), ("base_val", a.base_val))}}
    g = fresh_gate(a.base_test, a.base_val)
    rep["gate"] = summary(g)
    log(f"маршрут: {rep['gate']}")
    F = g["F"]
    Wb = wzp(read_keyed(a.s989, g["key"]), F)
    M = read_keyed(a.m, g["key"])
    rep["sample_keys_equal"] = sample_keys_equal(g["key"])
    if rep["sample_keys_equal"] is False:
        raise ValueError("Ключи Efresh_S989 отличаются от sample_submission")
    a.out.mkdir(parents=True, exist_ok=True)
    rep["efresh_s989"] = write(a.out, a.out.name, g, route(Wb, M, g["routed_fresh50"], F), a.row_groups)
    if a.e_abs_out:
        a.e_abs_out.mkdir(parents=True, exist_ok=True)
        rep["e_s989"] = write(a.e_abs_out, a.e_abs_out.name, g, route(Wb, M, g["routed_cold50"], F), a.row_groups)
    rep["peak_mb"] = peak_mb()
    (a.out / "build.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"готово, пик памяти {rep['peak_mb']} МБ")


if __name__ == "__main__":
    main()
