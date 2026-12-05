#!/usr/bin/env python3
"""Архитектура для длинных прогонов nn_aux_e8b / nn_aux_e8c: тесты 1 эпохи (seed 1, --istat) против nn_aux_ist (0.37486).
Берём ОДИН лучший вариант, если он лучше базы хотя бы на MIN_GAIN (комбинации не проверены и сильно удлиняют обучение).
Печатает флаги архитектуры (пусто = d128, 2 слоя декодера, 1 слой истории)."""
import json
import sys
from pathlib import Path

BASE, MIN_GAIN = 0.37486, 0.0010
TESTS = [("nn_l3_ist", "--layers 3"), ("nn_hl2_ist", "--hist-layers 2"), ("nn_d192_ist", "--d 192 --heads 6 --lr 7e-4")]
root = Path(__file__).resolve().parent / "runs"
best_flag, best_score, rep = "", BASE + MIN_GAIN, []
for run, flag in TESTS:
    h, done = root / run / "history.json", (root / run / "submission.parquet").exists()
    if not (h.exists() and done):
        rep.append(f"{run}: нет результата")
        continue
    best = max(x["val_ndcg"] for x in json.loads(h.read_text()))
    rep.append(f"{run}: {best:.5f} ({best - BASE:+.5f})")
    if best >= best_score:
        best_flag, best_score = flag, best
rep.append(f"выбрано: [{best_flag}]")
print("; ".join(rep), file=sys.stderr)
print(best_flag)
