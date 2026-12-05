"""g153 · обучение базы вида «без f» (R1 C2): патч hvz_fmask.py, затем штатный hvz_train.py -> fedos_train.py.

    python hvz_train_fmask.py --drop-f 1,2,3 --eval-feeds eval_feeds_10791.txt -- <аргументы fedos_train.py>

Всё, кроме входов f, как у базы hl: рецепт = teacher_hard_label_noenc.toml hivaze46 на модели без ctx_nd_knn_f1
(hvz_recipes_nof.py), тот же holdout 30 000 и position_proxy, та же цель (клики + прод-порядок), выбор весов по holdout.
В --drive-dir пишется fmask.json (набор f и колонки); продолжение с другим набором f отказывается (код 2).
В чекпойнт (info) добавляется fmask: без того же патча его не прочитать.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import hvz_fmask


def split_args(argv: list[str]) -> tuple[tuple[int, ...], list[str]]:
    if len(argv) < 2 or argv[0] != "--drop-f":
        raise SystemExit("hvz_train_fmask.py: первым аргументом нужен --drop-f <номера f через запятую>")
    return hvz_fmask.parse_drop(argv[1]), argv[2:]


def option(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None


def main() -> int:
    drop, rest = split_args(sys.argv[1:])
    info = hvz_fmask.install(drop)
    drive = option(rest, "--drive-dir")
    if drive:
        marker = Path(drive) / "fmask.json"
        if marker.exists():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            if saved.get("drop_f") != info["drop_f"]:
                print(f"[fmask] ОТКАЗ: в {drive} состояние вида без f{saved.get('drop_f')}, а просят {info['drop_f']}", flush=True)
                return 2
        else:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(info, indent=1), encoding="utf-8")

    import fedos_train
    import hvz_train
    stock_save = fedos_train.save_checkpoint

    def save_checkpoint(file, model, **kw):
        stock_save(file, model, fmask=info, **kw)

    fedos_train.save_checkpoint = save_checkpoint
    sys.argv = ["hvz_train", *rest]
    return hvz_train.main()


if __name__ == "__main__":
    sys.exit(main())
