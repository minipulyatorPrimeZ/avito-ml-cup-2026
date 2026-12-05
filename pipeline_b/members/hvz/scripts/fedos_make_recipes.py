"""fedos: recipes of the Colab run, derived from the package's own recipes.

* ``model_full_noenc.toml``      ``model_full.toml`` without the 6 trajectory-encoder inputs (``pre2_*``): 28 inputs
* ``teacher_hard_label_noenc.toml``  ``teacher_hard_label.toml`` (width 128, 10 epochs, clicks only, holdout 30,000
                                 feeds, kept weights chosen on the holdout) on that model
* ``smoke_noenc.toml``           the same, shortened to a few hundred steps with frequent evaluations
* ``finetune_noenc.toml``        ``finetune.toml`` with its own ``file_tag``
* ``finetune_smoke.toml``        one seed, one epoch

Each training recipe is read back with the package's reader and the model is
built on the CPU to print its size.
"""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

ENCODER_PREFIX = "pre2_"


def fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (int, float)):
        return repr(value)
    raise TypeError(f"unsupported TOML value {value!r}")


def table_lines(name: str, table: dict) -> list[str]:
    return [f"[{name}]", *(f"{key} = {fmt(value)}" for key, value in table.items()), ""]


def write_model(source: Path, target: Path) -> int:
    with source.open("rb") as handle:
        recipe = tomllib.load(handle)
    inputs = [row for row in recipe["view"]["inputs"] if not row["file"].startswith(ENCODER_PREFIX)]
    lines = [f"# fedos: {source.name} without the trajectory-encoder inputs ({ENCODER_PREFIX}*)", "",
             *table_lines("model", recipe["model"]), "[view]", "inputs = ["]
    lines += ["  { " + ", ".join(f"{k} = {fmt(v)}" for k, v in row.items()) + " }," for row in inputs]
    lines += ["]", ""]
    target.write_text("\n".join(lines))
    return len(inputs)


def write_training(source: Path, target: Path, model_file: Path, schedule: dict | None = None,
                   holdout: dict | None = None, note: str = "") -> None:
    with source.open("rb") as handle:
        recipe = tomllib.load(handle)
    lines = [f"# fedos: {source.name} on {model_file.name}{note}", "",
             f"model = {fmt(str(model_file))}", f"width = {fmt(recipe['width'])}", ""]
    lines += table_lines("targets", recipe["targets"])
    lines += table_lines("schedule", {**recipe["schedule"], **(schedule or {})})
    lines += table_lines("batches", recipe["batches"])
    lines += table_lines("holdout", {**recipe["holdout"], **(holdout or {})})
    target.write_text("\n".join(lines))


def write_finetune(source: Path, target: Path, **changes) -> None:
    with source.open("rb") as handle:
        recipe = tomllib.load(handle)
    unknown = set(changes) - set(recipe)
    if unknown:
        raise KeyError(f"unknown fine-tune settings {unknown}")
    recipe.update(changes)
    lines = [f"# fedos: {source.name} with {changes}", ""]
    lines += [f"{key} = {fmt(value)}" for key, value in recipe.items()]
    target.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, required=True, help="checkout of the hivaze repository")
    parser.add_argument("--out", type=Path, required=True, help="folder for the recipes")
    parser.add_argument("--smoke-epochs", type=float, default=0.025)
    parser.add_argument("--smoke-eval-every", type=int, default=100)
    args = parser.parse_args()

    recipes = args.repo / "configs" / "recipes"
    args.out.mkdir(parents=True, exist_ok=True)
    model = args.out / "model_full_noenc.toml"
    n_inputs = write_model(recipes / "model_full.toml", model)
    if n_inputs != 28:
        raise ValueError(f"expected 28 inputs without the encoder, got {n_inputs}")
    production = args.out / "teacher_hard_label_noenc.toml"
    write_training(recipes / "teacher_hard_label.toml", production, model)
    smoke = args.out / "smoke_noenc.toml"
    write_training(recipes / "teacher_hard_label.toml", smoke, model,
                   schedule={"epochs": args.smoke_epochs},
                   holdout={"eval_every": args.smoke_eval_every, "select_from_step": args.smoke_eval_every},
                   note=" (smoke: shortened)")
    write_finetune(recipes / "finetune.toml", args.out / "finetune_noenc.toml", file_tag="n2cpv3s3noenc")
    write_finetune(recipes / "finetune.toml", args.out / "finetune_smoke.toml", file_tag="smoke", seeds=1, epochs=1)

    from avito_ranker.model import Ranker
    from avito_ranker.training.finetune import load_finetune_recipe
    from avito_ranker.training.train import TrainingRecipe

    for file in (production, smoke):
        recipe = TrainingRecipe.read(file)
        n_params = sum(p.numel() for p in Ranker(recipe.model).parameters())
        print(f"{file.name}: width {recipe.model.d_model}, {recipe.model.view.n_inputs} inputs, dense block "
              f"{recipe.model.n_dense}, {n_params:,} parameters, epochs {recipe.epochs}, holdout {recipe.holdout_feeds}, "
              f"eval every {recipe.eval_every}, select from step {recipe.select_from_step}")
    for name in ("finetune_noenc.toml", "finetune_smoke.toml"):
        ft = load_finetune_recipe(args.out / name)
        print(f"{name}: tag {ft.file_tag}, {ft.n_folds} folds x {ft.seeds} seeds x {ft.epochs} epochs, lr {ft.learning_rate}")


if __name__ == "__main__":
    main()
