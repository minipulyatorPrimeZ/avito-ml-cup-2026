#!/usr/bin/env python3
"""Выбор флагов для длинного прогона по итогам быстрых тестов (1 эпоха, seed 1) против nn_aux = 0.37216.
Флаг берём, если тест лучше базы хотя бы на MIN_GAIN. Печатает строку флагов (может быть пустой)."""
import json
import sys
from pathlib import Path

BASE = 0.37216
MIN_GAIN = 0.0010
TESTS = [("nn_aux_ist", "--istat"), ("nn_aux_catf", "--catf"), ("nn_aux_bmlp", "--bias-mlp")]
root = Path(__file__).resolve().parent / "runs"
flags, report = [], []
for run, flag in TESTS:
    h = root / run / "history.json"
    done = (root / run / "submission.parquet").exists()
    if not (h.exists() and done):
        report.append(f"{run}: нет результата")
        continue
    best = max(x["val_ndcg"] for x in json.loads(h.read_text()))
    take = best >= BASE + MIN_GAIN
    report.append(f"{run}: {best:.5f} ({best - BASE:+.5f}) -> {'берём ' + flag if take else 'не берём'}")
    if take:
        flags.append(flag)
print("; ".join(report), file=sys.stderr)
print(" ".join(flags))
