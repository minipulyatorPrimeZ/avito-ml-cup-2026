"""g152 · обучение одной базы на Modal: fedos_train.py (g147) с теми же подменами, что production.py hivaze46 (Глеб).

    python hvz_train.py --eval-feeds eval_feeds_10791.txt -- <аргументы fedos_train.py>

Как в production.py: (1) `train.validation_ndcg` считает NDCG только по 10 791 лентам EVAL (на выбор весов не влияет —
веса выбирает holdout; меняется только число val_ndcg в логе и done.json, как у s951 Глеба); (2) torch.set_num_threads(1).
Отличие от hivaze46 — загрузчик: штатный CUDA (весь train на GPU, как у hivaze), а не host-cache loader_cpu.py
(Глеб сверил: 20 реальных батчей побитово равны штатному). Хранилище состояния — штатный StateStore fedos_train.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

import avito_ranker
import fedos_train
from avito_ranker.data.flatten import feed_offsets, read_feeds, rows_of_feeds
from avito_ranker.metrics import ndcg
from avito_ranker.training import train
from avito_ranker.training.predict import predict

EVAL_FEEDS = 10_791


def _assert_overlay_if_active() -> None:
    overlay_env = os.environ.get("HIVAZE_OVERLAY")
    if not overlay_env:
        return
    over = Path(overlay_env).resolve()
    for mod in (avito_ranker, train):
        mod_path = Path(mod.__file__).resolve()
        if not mod_path.is_relative_to(over):
            raise RuntimeError(f"HIVAZE_OVERLAY leak: {mod.__name__} loaded from {mod_path}, expected under {over}")


_assert_overlay_if_active()


def eval_mask(file: Path) -> np.ndarray:
    ids = np.array([int(x) for x in file.read_text().split()], dtype=np.int64)
    feed_ids = read_feeds("val")["feed_id"].to_numpy().astype(np.int64)
    mask = np.isin(feed_ids, ids)
    if len(ids) != EVAL_FEEDS or int(mask.sum()) != EVAL_FEEDS:
        raise ValueError(f"EVAL: {len(ids)} в файле, {int(mask.sum())} найдено в val; нужно {EVAL_FEEDS}")
    return mask


def install_evaluation(mask: np.ndarray) -> None:
    """production.py hivaze46: validate() → (все предсказания val, NDCG по лентам EVAL)."""
    def validate(model, val):
        values = predict(model, val)
        rows = rows_of_feeds(val.candidate_offsets[mask], val.feed_sizes[mask])
        return values, ndcg(values[rows], val.targets[rows], feed_offsets(val.feed_sizes[mask]), val.feed_sizes[mask])

    train.validation_ndcg = validate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-feeds", type=Path, required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    torch.set_num_threads(1)
    install_evaluation(eval_mask(a.eval_feeds))
    print("[g152] validation_ndcg = NDCG по 10 791 лентам EVAL (как production.py hivaze46); torch threads 1", flush=True)
    sys.argv = ["fedos_train", *rest]
    return fedos_train.main()


if __name__ == "__main__":
    sys.exit(main())
