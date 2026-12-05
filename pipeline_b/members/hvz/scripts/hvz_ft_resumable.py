"""g153 · дообучение члена на val (fedos_finetune.py g147) с продолжением после обрыва.

    python hvz_ft_resumable.py <аргументы fedos_finetune.py>      (в окружении hivaze; PYTHONPATH = g147/dev)

Как ft_base в production.py Глеба (релиз dir44-g153-hivaze-admission-20261121): каждая из 15 моделей фолдов
(5 фолдов x 3 сида) после обучения сохраняется в <drive-dir>/checkpoints/finetune-<sha256 чекпойнта базы>/seed-XXXX.pt;
при новом запуске готовые снимки читаются вместо обучения. Снимки привязаны к sha256 базы, поэтому от другой базы
не подхватятся. Они же — входы точного пересчёта (exact) по требованию Глеба.

``--extras all`` — все 42 доп. входа их FINETUNE_EXTRAS (с 11 pre_* энкодера), как их scripts/07_finetune.py; по
умолчанию (noenc) — 31 без энкодера, как fedos_finetune.py.
``--outer-eval-exclude`` — чистый outer-FT: исключает EVAL-ленты и их user_id > 0 из GroupKFold и fit'а extras,
изолируя снимки фолдов (finetune-<sha>-outerft-<eval_sha>) и добавляя суффикс outerft в выходы.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import fedos_finetune
from avito_ranker.model import load_ranker, save_checkpoint
from avito_ranker.training import finetune

DEFAULT_EVAL_FEEDS = Path(__file__).resolve().parent / "eval_feeds_10791.txt"


def main() -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--drive-dir", type=Path, required=True)
    ap.add_argument("--extras", choices=("noenc", "all"), default="noenc")
    ap.add_argument("--outer-eval-exclude", action="store_true")
    ap.add_argument("--eval-feeds", type=Path, default=None)
    known, rest = ap.parse_known_args()
    orig_extras = fedos_finetune.EXTRAS_NO_ENCODER
    if known.extras == "all":
        from avito_ranker.features.names import FINETUNE_EXTRAS  # noqa: PLC0415
        fedos_finetune.EXTRAS_NO_ENCODER = tuple(FINETUNE_EXTRAS)     # main() читает имя модуля при вызове
        print(f"[g153] FT: все {len(FINETUNE_EXTRAS)} доп. входов (с энкодером), как их 07_finetune.py", flush=True)
    base = known.checkpoint
    snap_name = f"finetune-{fedos_finetune.sha256(base)}"
    eval_feeds = None
    if known.outer_eval_exclude:
        eval_feeds = known.eval_feeds or DEFAULT_EVAL_FEEDS
        if not eval_feeds.is_file():
            raise FileNotFoundError(f"EVAL feeds file not found for --outer-eval-exclude: {eval_feeds}")
        snap_name = f"{snap_name}-outerft-{fedos_finetune.sha256(eval_feeds)[:12]}"
        print(f"[g153] FT: режим outer-eval-exclude (eval={eval_feeds})", flush=True)
    snapshots = known.drive_dir / "checkpoints" / snap_name
    snapshots.mkdir(parents=True, exist_ok=True)
    original = finetune.train_fold_model

    def save_fold(checkpoint, val, training, seed, recipe):
        file = snapshots / f"seed-{seed:04d}.pt"
        if file.is_file():
            print(f"[g153] fold/seed {seed}: снимок с Drive", flush=True)
            return load_ranker(file, val.device)
        model = original(checkpoint, val, training, seed, recipe)
        pending = file.with_suffix(".pending")
        save_checkpoint(pending, model, source=base.name, fold_seed=seed)
        pending.replace(file)
        print(f"[g153] fold/seed {seed}: снимок сохранён {file}", flush=True)
        return model

    finetune.train_fold_model = save_fold
    try:
        argv = list(sys.argv[1:])
        if "--extras" in argv:                  # пара «--extras <вид>» — только для этой обёртки
            i = argv.index("--extras")
            del argv[i:i + 2]
        argv = [a for a in argv if not a.startswith("--extras=")]
        if known.outer_eval_exclude and "--eval-feeds" not in argv and not any(a.startswith("--eval-feeds=") for a in argv):
            argv += ["--eval-feeds", str(eval_feeds)]
        sys.argv = ["fedos_finetune", *argv]
        return fedos_finetune.main()
    finally:
        finetune.train_fold_model = original
        fedos_finetune.EXTRAS_NO_ENCODER = orig_extras


if __name__ == "__main__":
    sys.exit(main())
