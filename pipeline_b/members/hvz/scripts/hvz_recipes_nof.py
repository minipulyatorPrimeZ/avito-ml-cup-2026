"""g153 · рецепты вида «без f» (R1 C2) из рецептов hl той же папки (после fedos_make_recipes.py).

    python hvz_recipes_nof.py --repo <клон hivaze> --out <папка рецептов>     (в окружении hivaze)

* ``model_nof13_noenc.toml`` / ``model_nof15_noenc.toml``   ``model_full_noenc.toml`` (28 входов hivaze46) без строки
                                                            ``ctx_nd_knn_f1`` (единственный вход вида, считанный из f):
                                                            27 входов; остальные строки побайтно те же
* ``teacher_hard_label_nof13_noenc.toml`` / ``..._nof15_...`` ``teacher_hard_label_noenc.toml`` (w128, 10 эпох, клики +
                                                            прод-порядок, holdout 30 000, выбор с 12 000) — заменена
                                                            только строка ``model = ...``

Колонки f1..f3 (nof13) или f1..f5 (nof15) в плотном блоке убирает патч hvz_fmask.py при обучении
(hvz_train_fmask.py --drop-f). Печатает размер сети с патчем в формате fedos_make_recipes.py.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import fedos_make_recipes as M
import hvz_fmask

VARIANTS = {"nof13": (1, 2, 3), "nof15": (1, 2, 3, 4, 5)}
N_INPUTS = 27


def write_variant(out: Path, name: str, drop: tuple[int, ...]) -> Path:
    src_model, src_train = out / "model_full_noenc.toml", out / "teacher_hard_label_noenc.toml"
    banned = hvz_fmask.forbidden_inputs(drop)
    lines = src_model.read_text().splitlines()
    kept = [x for x in lines if not any(f'file = "{b}"' in x for b in banned)]
    if len(lines) - len(kept) != len(banned):
        raise ValueError(f"{src_model.name}: ожидалось убрать {sorted(banned)}, убрано строк {len(lines) - len(kept)}")
    if not kept[0].startswith("#"):
        raise ValueError(f"{src_model.name}: первая строка не комментарий")
    kept[0] = f"# fedos g153 {name}: model_full_noenc.toml without f-derived inputs {sorted(banned)}; " \
              f"dense f{','.join(map(str, drop))} columns dropped by hvz_fmask.py"
    model = out / f"model_{name}_noenc.toml"
    model.write_text("\n".join(kept) + "\n")
    text, k = re.subn(r'(?m)^model = ".*"$', lambda _: f"model = {M.fmt(str(model))}", src_train.read_text())
    if k != 1:
        raise ValueError(f"{src_train.name}: нет строки model = \"...\"")
    training = out / f"teacher_hard_label_{name}_noenc.toml"
    training.write_text(text)
    return training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    files = {name: write_variant(a.out, name, drop) for name, drop in VARIANTS.items()}

    from avito_ranker.model import Ranker
    from avito_ranker.training.train import TrainingRecipe

    for name, file in files.items():
        hvz_fmask.install(VARIANTS[name], log=lambda s: None)
        try:
            recipe = TrainingRecipe.read(file)
            if recipe.model.view.n_inputs != N_INPUTS:
                raise ValueError(f"{file.name}: {recipe.model.view.n_inputs} входов, ожидалось {N_INPUTS}")
            n_params = sum(p.numel() for p in Ranker(recipe.model).parameters())
            print(f"{file.name}: width {recipe.model.d_model}, {recipe.model.view.n_inputs} inputs, dense block "
                  f"{recipe.model.n_dense}, {n_params:,} parameters, epochs {recipe.epochs}, holdout {recipe.holdout_feeds}, "
                  f"eval every {recipe.eval_every}, select from step {recipe.select_from_step}, drop f{VARIANTS[name]}")
        finally:
            hvz_fmask.uninstall()


if __name__ == "__main__":
    main()
