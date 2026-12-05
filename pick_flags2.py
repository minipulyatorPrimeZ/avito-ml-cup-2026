#!/usr/bin/env python3
"""Флаги для длинных прогонов (nn_aux_e8b, nn_aux_e8c): база --istat; каждый тест (1 эпоха, seed 1, с --istat) сравниваем с
nn_aux_ist (0.37486) — флаг берём, если тест лучше хотя бы на свой порог. Печатает строку флагов.
Порог --idemb выше (+0.002): эмбеддинги id держатся на товарах из train, а в test их меньше (54% против 65% в val),
выигрыш istat к 24.09 уже вдвое меньше, чем 22.09, а test — 26–29.09 (7–10 дней после train).
Скорость обучения/инференса ограничением не считаем (ограничений на решение нет) — только перенос на test."""
import json
import sys
from pathlib import Path

BASE = 0.37486
TESTS = [("nn_aux_ist2", "--istat2", 0.0010), ("nn_aux_hf", "--hf", 0.0010), ("nn_aux_fcat", "--fcat", 0.0010),
         ("nn_aux_idemb", "--idemb", 0.0020), ("nn_aux_dw", "--dw", 0.0010)]
# --cpop снят: популярность «в своём периоде» в val/test включает чужие события ПОСЛЕ ленты (утечка будущего)
root = Path(__file__).resolve().parent / "runs"
flags, rep = ["--istat"], []
for run, flag, min_gain in TESTS:
    h, done = root / run / "history.json", (root / run / "submission.parquet").exists()
    if not (h.exists() and done):
        rep.append(f"{run}: нет результата")
        continue
    best = max(x["val_ndcg"] for x in json.loads(h.read_text()))
    take = best >= BASE + min_gain
    rep.append(f"{run}: {best:.5f} ({best - BASE:+.5f}, порог +{min_gain:.4f}) -> {'берём ' + flag if take else 'не берём'}")
    if take:
        flags.append(flag)
print("; ".join(rep), file=sys.stderr)
print(" ".join(flags))
