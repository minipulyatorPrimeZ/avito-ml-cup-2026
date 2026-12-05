"""g153 · траекторный энкодер hivaze (их scripts/03_train_encoder.py + 02_build_features.py encoder) по шагам задания.

    python hvz_encoder.py corpus [--windows 1 2 3]          их corpus.build_all_corpus и build_window_corpus(k)
    python hvz_encoder.py train-score <модель> --out-json F  обучить (их fit_encoder) и посчитать все цели (их score)
    python hvz_encoder.py features --out-json F              6 входов pre2_* (train/val/test) + 11 pre_* FT (val/test)
    python hvz_encoder.py check --out-json F                 полный вид 34 входа и 42 доп. входа FT на месте

Окружение hivaze (AVITO_PATHS задания), PYTHONPATH не нужен. Код hivaze не меняется; отличия:
* ``--host-corpus auto|on|off`` — токены и цели корпуса в ОЗУ хоста, батч собирается индексом на хосте и уходит на GPU
  (те же индексы и те же значения, случайные числа по-прежнему на GPU). Нужно на картах < 120 ГиБ: обучение модели
  ``all_id128_bias`` у hivaze видели на 102 ГБ (ID-таблица 40,25 млн × 128 и два момента SparseAdam ≈ 62 ГБ, таблица
  контента ≈ 14 ГБ, корпус ≈ 16 ГБ). auto = включить, если памяти GPU < 120 ГиБ.
* чекпойнт пишется через .part и os.replace (их train_encoder пишет сразу в цель): обрыв не оставит битый файл;
  после подсчёта всех целей модели чекпойнт удаляется (``--keep-ckpt`` — оставить): 10 чекпойнтов ≈ 140 ГБ.
* сырые оценки пишутся с overwrite (повтор после обрыва переписывает свои же файлы).
* ``--max-steps N`` (смоук): эпоха обрезается до N батчей, epochs = 1.
* ``--host-content on`` — таблица контента обучения (int8 [92,3 млн × 128] ≈ 11 ГиБ) в ОЗУ хоста, строки берутся
  индексом на хосте и уходят на GPU (те же значения; скоринг — их ItemTables на GPU как есть). По умолчанию выключено:
  это запасной путь, если обучение упёрлось в память GPU. Нехватка памяти GPU при обучении -> отчёт с ``oom`` и код
  выхода 7 (задание воркера повторяет модель с ``--host-content on --host-id-adam on``).
* ``--host-id-adam auto|on|off`` — моменты SparseAdam ID-таблицы (2 × таблица: у id128_bias 38–40 ГиБ) в ОЗУ хоста:
  формулы их SparseAdam дословно, затронутые строки ездят на GPU и обратно (побитово те же веса, медленнее шаг).
  auto: включить, если 3 × таблица + 54 ГиБ (замер смоука 22.11: остальная память обучения ≈ 52 ГиБ) не влезает в карту —
  на RTX PRO 6000 это all/no_test/window2/window3 id128_bias (иначе им нужно ≈ 102–112 ГиБ).
Порядок подсчёта целей, размеры кусков и сохранение — их ``scoring_plan`` (импорт из scripts/03_train_encoder.py).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
import tomllib
from pathlib import Path

MODELS = ("all_id64", "all_id128_bias", "no_test_id64", "no_test_id128_bias",
          "window1_id64", "window1_id128_bias", "window2_id64", "window2_id128_bias",
          "window3_id64", "window3_id128_bias")
ENCODER_INPUTS = ("pre2_fe_z", "pre2_new_z", "pre2_fe_s", "pre2_new_s", "pre2_hmax32", "pre2_fe")
ENCODER_EXTRAS = ("pre_fe", "pre_fe_z", "pre_new", "pre_new_z", "pre_hmax32_c", "pre_hmax8_c", "pre_fe_noid",
                  "pre_id_contrib_v2", "pre_idmax32", "pre_idmax32_has", "pre_hmax32_sent")
HOST_CORPUS_BELOW_GIB = 120.0
EXIT_OOM = 7


class TrainOOM(Exception):
    """Обучение модели не влезло в память GPU; report — что успели узнать."""

    def __init__(self, report: dict):
        super().__init__(report.get("error", "CUDA out of memory"))
        self.report = report


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(file: Path, data) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(file.name + ".part")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, file)


def repo_root() -> Path:
    from avito_ranker.paths import recipe_dir  # noqa: PLC0415
    return recipe_dir().parent.parent


def script_module():
    """scripts/03_train_encoder.py клона hivaze как модуль (их scoring_plan)."""
    file = repo_root() / "scripts" / "03_train_encoder.py"
    spec = importlib.util.spec_from_file_location("hivaze_train_encoder_script", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rel(file: Path) -> str:
    from avito_ranker.paths import root  # noqa: PLC0415
    return str(Path(file).resolve().relative_to(root().resolve())).replace("\\", "/")


# ----------------------------------------------------------------------------- корпус в ОЗУ хоста
class HostIndexed:
    """Массив в ОЗУ хоста, который индексируется тензором на GPU: ``a[idx]`` = ``a_cpu[idx.cpu()].to(idx.device)``."""

    def __init__(self, array):
        import torch  # noqa: PLC0415
        self.array = array
        self.t = torch.from_numpy(array)

    def __getitem__(self, idx):
        import torch  # noqa: PLC0415
        if isinstance(idx, torch.Tensor) and idx.device.type != "cpu":
            return self.t[idx.cpu()].to(idx.device)
        return self.t[idx]


def install_host_corpus(train_mod) -> None:
    """Подменить CorpusOnGpu их train.py классом с теми же полями, где токены и цели — HostIndexed."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder.files import corpus_dir  # noqa: PLC0415

    base = train_mod.CorpusOnGpu

    class CorpusHostTokens(base):
        def __init__(self, device, corpus, n_feed_open_targets):  # noqa: D401 — = CorpusOnGpu.__init__, токены на хосте
            folder = corpus_dir(corpus)
            self.exclude_test = corpus == "no_test"
            self.sequence_split = np.load(folder / "seq_split.npy")
            self.off_np = np.load(folder / "seq_off.npy")

            def host(name):
                return HostIndexed(np.load(folder / f"{name}.npy"))

            self.item, self.et, self.es = host("tok_item"), host("tok_et"), host("tok_es")
            self.tgt = {"fe": host("tgt_fe"), "new": host("tgt_new")}
            self.feed_opens = HostIndexed(np.ascontiguousarray(np.load(folder / "tgt_fe_multi.npy")[:, :n_feed_open_targets]))
            start_fe, start_new = train_mod._start_targets(self.off_np, self.item.array, self.et.array, self.es.array)
            self.start_tgt = {"fe": torch.from_numpy(start_fe).to(device), "new": torch.from_numpy(start_new).to(device)}
            self.off = torch.from_numpy(self.off_np).to(device)
            self.lens_np = np.diff(self.off_np)
            self.lens = torch.from_numpy(self.lens_np).to(device)

    train_mod.CorpusOnGpu = CorpusHostTokens


class HostTable(HostIndexed):
    """Таблица контента в ОЗУ хоста; ``device`` — карта, на которую уходят строки (по нему их ItemTables кладёт logq)."""

    def __init__(self, array, device):
        super().__init__(array)
        self.device = device


def install_host_content(train_mod) -> None:
    """Подменить ItemTables их train.py (только обучение: score.py импортирует свой ItemTables) классом, у которого
    таблица контента остаётся в ОЗУ хоста, а маски, категории, строки ID и список предметов корпуса — на GPU."""
    import torch  # noqa: PLC0415

    base = train_mod.ItemTables

    class ItemTablesHostContent(base):
        def __init__(self, device, corpus, min_count, content):  # noqa: D401 — = ItemTables.__init__, tab на хосте
            super().__init__(torch.device("cpu"), corpus, min_count, content)
            device = torch.device(device)
            self.has, self.slot, self.cat, self.corpus_items = (
                x.to(device) for x in (self.has, self.slot, self.cat, self.corpus_items))
            self.tab = HostTable(self.tab.numpy(), device)

    train_mod.ItemTables = ItemTablesHostContent


NON_ID_GIB = 54.0   # смоук 22.11 на RTX PRO 6000: пик обучения минус ID-часть ≈ 52 ГиБ (логиты softmax, активации)


def host_sparse_adam_class():
    """SparseAdam с моментами в ОЗУ хоста: формулы и порядок операций — torch.optim._functional.sparse_adam дословно
    (значения побитово те же: exp_avg.sparse_mask(grad) = строки индекса, dense.add_(sparse) по уникальным строкам =
    old + update), только exp_avg/exp_avg_sq лежат на CPU, а их затронутые строки ездят на GPU и обратно."""
    import math  # noqa: PLC0415

    import torch  # noqa: PLC0415

    class HostStateSparseAdam(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False):
            super().__init__(params, dict(lr=lr, betas=betas, eps=eps, maximize=maximize))

        @torch.no_grad()
        def step(self, closure=None):
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()
            for group in self.param_groups:
                beta1, beta2 = group["betas"]
                eps, lr = group["eps"], float(group["lr"])
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    if not param.grad.is_sparse:
                        raise RuntimeError("SparseAdam does not support dense gradients")
                    state = self.state[param]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros(param.shape, dtype=param.dtype, device="cpu")
                        state["exp_avg_sq"] = torch.zeros(param.shape, dtype=param.dtype, device="cpu")
                    state["step"] += 1
                    step = state["step"]
                    grad = param.grad if not group["maximize"] else -param.grad
                    grad = grad.coalesce()
                    grad_indices = grad._indices()
                    grad_values = grad._values()
                    if grad_values.numel() == 0:
                        continue
                    size = grad.size()
                    rows = grad_indices[0].cpu()
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                    def make_sparse(values, grad=grad, grad_indices=grad_indices, size=size):
                        constructor = grad.new
                        if grad_indices.dim() == 0 or values.dim() == 0:
                            return constructor().resize_as_(grad)
                        return constructor(grad_indices, values, size)

                    old_exp_avg_values = exp_avg.index_select(0, rows).to(param.device)
                    exp_avg_update_values = grad_values.sub(old_exp_avg_values).mul_(1 - beta1)
                    exp_avg.index_copy_(0, rows, old_exp_avg_values.add(exp_avg_update_values).cpu())
                    old_exp_avg_sq_values = exp_avg_sq.index_select(0, rows).to(param.device)
                    exp_avg_sq_update_values = grad_values.pow(2).sub_(old_exp_avg_sq_values).mul_(1 - beta2)
                    exp_avg_sq.index_copy_(0, rows, old_exp_avg_sq_values.add(exp_avg_sq_update_values).cpu())
                    numer = exp_avg_update_values.add_(old_exp_avg_values)
                    exp_avg_sq_update_values.add_(old_exp_avg_sq_values)
                    denom = exp_avg_sq_update_values.sqrt_().add_(eps)
                    del exp_avg_update_values, exp_avg_sq_update_values
                    bias_correction1 = 1 - beta1 ** step
                    bias_correction2 = 1 - beta2 ** step
                    step_size = lr * math.sqrt(bias_correction2) / bias_correction1
                    param.add_(make_sparse(-step_size * numer.div_(denom)))
            return loss

    return HostStateSparseAdam


def install_host_id_adam(mode: str, gpu_gib: float, decision: dict, log) -> None:
    """torch.optim.SparseAdam (им их train.py учит ID-таблицу) -> фабрика: моменты в ОЗУ хоста при mode=on или
    (auto) если 3 × ID-таблица + NON_ID_GIB не влезает в карту. Процесс train-score учит одну модель."""
    import torch  # noqa: PLC0415

    original = torch.optim.SparseAdam
    host_cls = host_sparse_adam_class()

    def factory(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, maximize=False):
        params = list(params)
        gib = sum(p.numel() * p.element_size() for p in params) / 2**30
        use = mode == "on" or (mode == "auto" and gpu_gib > 0 and 3 * gib + NON_ID_GIB > gpu_gib)
        decision.update(host_id_adam=use, id_table_gib=round(gib, 2))
        log(f"ID table {gib:.1f} GiB: SparseAdam moments {'in host memory' if use else 'on the GPU'} "
            f"(--host-id-adam {mode}, GPU {gpu_gib:.0f} GiB)")
        return (host_cls if use else original)(params, lr=lr, betas=betas, eps=eps, maximize=maximize)

    torch.optim.SparseAdam = factory


def install_max_steps(train_mod, recipe: dict, max_steps: int) -> None:
    cls = train_mod.CorpusOnGpu
    original = cls.batches

    def batches(self, token_budget, rng, eval_oversampling):
        return original(self, token_budget, rng, eval_oversampling)[:max_steps]

    cls.batches = batches
    recipe["training"]["epochs"] = 1.0


# ----------------------------------------------------------------------------- шаги
def cmd_corpus(args, recipe, log) -> dict:
    from avito_ranker.features.trajectory_encoder import corpus  # noqa: PLC0415
    out = {"all": corpus.build_all_corpus(True)}
    log(f"all corpus: sequences per split {out['all']}")
    for window in args.windows:
        out[f"window{window}"] = corpus.build_window_corpus(window, True)
        log(f"window corpus: {out[f'window{window}']}")
    return out


def cmd_train_score(args, recipe, log) -> dict:
    import torch  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder import score  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder import train as train_mod  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder.files import checkpoint_file  # noqa: PLC0415

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    name = args.model
    corpus_name, variant = score.split_model_name(name)
    ckpt = checkpoint_file(name)
    report = {"model": name, "device": str(device)}
    gpu_gib = torch.cuda.get_device_properties(device).total_memory / 2**30 if device.type == "cuda" else 0.0
    host = args.host_corpus == "on" or (args.host_corpus == "auto" and device.type == "cuda" and gpu_gib < HOST_CORPUS_BELOW_GIB)
    report["host_corpus"] = host
    report["host_content"] = args.host_content == "on"
    if ckpt.exists():
        log(f"{name}: checkpoint {ckpt} on disk — scoring only")
        report["trained"] = "reused"
    else:
        if host:
            install_host_corpus(train_mod)
            log(f"{name}: corpus tokens in host memory (GPU {gpu_gib:.0f} GiB < {HOST_CORPUS_BELOW_GIB:.0f})")
        if report["host_content"]:
            install_host_content(train_mod)
            log(f"{name}: training content table in host memory (--host-content on)")
        decision: dict = {}
        install_host_id_adam(args.host_id_adam, gpu_gib, decision, lambda s: log(f"{name}: {s}"))
        if args.max_steps:
            install_max_steps(train_mod, recipe, args.max_steps)
            log(f"{name}: SMOKE — at most {args.max_steps} steps, 1 epoch")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        try:
            model = train_mod.fit_encoder(corpus_name, variant, recipe, device, log)
        except torch.cuda.OutOfMemoryError as error:
            report.update(oom=True, error=str(error)[:800], train_seconds=round(time.time() - started, 1),
                          gpu_gib=round(gpu_gib, 1), **decision)
            if device.type == "cuda":
                report["train_peak_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
            log(f"{name}: CUDA out of memory in training (GPU {gpu_gib:.1f} GiB, host corpus {host}, "
                f"host content {report['host_content']})")
            raise TrainOOM(report) from None
        report["train_seconds"] = round(time.time() - started, 1)
        report.update(decision)
        if device.type == "cuda":
            report["train_peak_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_name(ckpt.name + ".part")
        torch.save({"model": model.state_dict()}, tmp)
        os.replace(tmp, ckpt)
        report["checkpoint_bytes"] = ckpt.stat().st_size
        log(f"saved {ckpt} ({ckpt.stat().st_size / 1e9:.1f} GB)")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    # = их 03_train_encoder.py score
    from avito_ranker.features.trajectory_encoder.files import SCORE_KEYS, score_file  # noqa: PLC0415
    started = time.time()
    loaded: dict = {}
    files = {}
    targets = []
    for content, target, chunk_feeds in script_module().scoring_plan(name, recipe["scoring"]):
        if content not in loaded:
            loaded.clear()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            loaded[content] = score.load_encoder(name, content, recipe, device)
            log(f"loaded {name} with the {content} content table")
        model, items = loaded[content]
        split, feeds = score.target_feeds(target, recipe["scoring"]["sample_feeds"])
        scores = score.score_feeds(model, items, split, feeds, chunk_feeds)
        score.save_scores(content, target, name, scores, overwrite=True)
        targets.append({"content": content, "target": target, "feeds": int(len(feeds)), "candidates": int(len(scores["fe"]))})
        log(f"scored {target} ({content}): {len(feeds):,} feeds, {len(scores['fe']):,} candidates")
        for key in SCORE_KEYS:
            f = score_file(content, target, name, key)
            files[rel(f)] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    loaded.clear()
    report["score_seconds"] = round(time.time() - started, 1)
    if device.type == "cuda":
        report["score_peak_gib"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
    report.update(targets=targets, files=files, max_steps=args.max_steps or None)
    if not args.keep_ckpt:
        ckpt.unlink(missing_ok=True)
        log(f"{ckpt.name} removed (scores saved)")
    return report


def column_stats(values) -> dict:
    import numpy as np  # noqa: PLC0415
    finite = np.isfinite(values)
    real = values[finite]
    return {"rows": int(len(values)), "finite_share": round(float(finite.mean()), 6),
            "mean": None if not len(real) else round(float(real.astype(np.float64).mean()), 6),
            "std": None if not len(real) else round(float(real.astype(np.float64).std()), 6)}


def cmd_features(args, recipe, log) -> dict:
    from avito_ranker.features import finetune_extras  # noqa: PLC0415
    from avito_ranker.features.names import ENCODER_INPUTS as NAMES_ENC, FINETUNE_EXTRAS  # noqa: PLC0415
    from avito_ranker.features.store import save_inputs  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder import inputs as encoder_inputs  # noqa: PLC0415
    from avito_ranker.paths import path  # noqa: PLC0415

    if tuple(NAMES_ENC) != ENCODER_INPUTS:
        raise SystemExit(f"names.ENCODER_INPUTS {NAMES_ENC} != {ENCODER_INPUTS}")
    pre = tuple(n for n in FINETUNE_EXTRAS if n.startswith("pre_"))
    if pre != ENCODER_EXTRAS:
        raise SystemExit(f"pre_* of FINETUNE_EXTRAS {pre} != {ENCODER_EXTRAS}")
    out = path("data.feature_cache")
    report = {"inputs": {}, "extras": {}, "files": {}}
    for split in ("train", "val", "test"):        # = 02_build_features.py encoder (build_encoder)
        columns = encoder_inputs.ranker_inputs(split, recipe["scoring"]["sample_feeds"])
        if tuple(columns) != ENCODER_INPUTS:
            raise SystemExit(f"{split}: ranker_inputs gave {list(columns)}")
        save_inputs(out, split, columns, overwrite=True)
        report["inputs"][split] = {n: column_stats(v) for n, v in columns.items()}
        log(f"{split}: {len(columns)} encoder inputs")
    for split in ("val", "test"):                 # = finetune_extras.build_finetune_extras, только encoder_columns
        columns = finetune_extras.encoder_columns(split)
        if tuple(columns) != ENCODER_EXTRAS:
            raise SystemExit(f"{split}: encoder_columns gave {list(columns)}")
        save_inputs(out, split, columns, overwrite=True)
        report["extras"][split] = {n: column_stats(v) for n, v in columns.items()}
        log(f"{split}: {len(columns)} encoder fine-tune extras")
    for split, names in (("train", ENCODER_INPUTS), ("val", ENCODER_INPUTS + ENCODER_EXTRAS),
                         ("test", ENCODER_INPUTS + ENCODER_EXTRAS)):
        for name in names:
            f = out / split / f"{name}.npy"
            report["files"][rel(f)] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    return report


def cmd_check(args, recipe, log) -> dict:
    """Набор колонок полного вида и FT = их names.py; все массивы на месте; размеры полного вида как в их рецептах."""
    from avito_ranker.features.names import FINETUNE_EXTRAS, RANKER_INPUTS  # noqa: PLC0415
    from avito_ranker.features.store import n_candidates  # noqa: PLC0415
    from avito_ranker.model import Ranker, load_recipe  # noqa: PLC0415
    from avito_ranker.paths import path, recipe_dir  # noqa: PLC0415
    from avito_ranker.training.train import TrainingRecipe  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    full = load_recipe("full")
    view_files = [c.file for c in full.view.columns]
    problems = []
    if tuple(view_files) != tuple(RANKER_INPUTS):
        problems.append(f"model_full.toml view {view_files} != names.RANKER_INPUTS")
    if full.view.n_inputs != 34 or full.n_dense != 104:
        problems.append(f"full view: {full.view.n_inputs} inputs, dense {full.n_dense} (expected 34, 104)")
    cache = path("data.feature_cache")
    shapes = {}
    for split, names in (("train", RANKER_INPUTS), ("val", tuple(RANKER_INPUTS) + tuple(FINETUNE_EXTRAS)),
                         ("test", tuple(RANKER_INPUTS) + tuple(FINETUNE_EXTRAS))):
        n = n_candidates(split)
        for name in dict.fromkeys(names):
            f = cache / split / f"{name}.npy"
            if not f.exists():
                problems.append(f"missing {split}/{name}.npy")
                continue
            a = np.load(f, mmap_mode="r")
            if a.shape != (n,) or a.dtype != np.float32:
                problems.append(f"{split}/{name}.npy: {a.shape} {a.dtype}, expected ({n},) float32")
        shapes[split] = n
    sizes = {}
    for name in ("teacher_hard_label.toml", "student_wide.toml"):
        r = TrainingRecipe.read(recipe_dir() / name)
        sizes[name] = {"width": r.model.d_model, "inputs": r.model.view.n_inputs, "dense": r.model.n_dense,
                       "parameters": sum(p.numel() for p in Ranker(r.model).parameters()), "holdout": r.holdout_feeds,
                       "teacher": r.teacher}
    want = {"teacher_hard_label.toml": (128, 34, 1_008_512, 30000), "student_wide.toml": (192, 34, 2_118_848, 0)}
    for name, (w, i, p, h) in want.items():
        s = sizes[name]
        if (s["width"], s["inputs"], s["parameters"], s["holdout"]) != (w, i, p, h):
            problems.append(f"{name}: {s} (expected width {w}, {i} inputs, {p:,} parameters, holdout {h})")
    report = {"passed": not problems, "problems": problems, "ranker_inputs": list(RANKER_INPUTS),
              "finetune_extras": list(FINETUNE_EXTRAS), "candidates": shapes, "recipes": sizes}
    log(f"check: {'passed' if not problems else 'FAILED: ' + '; '.join(problems)}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("corpus", "train-score", "features", "check"))
    ap.add_argument("model", nargs="?", choices=MODELS)
    ap.add_argument("--windows", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--recipe", type=Path, default=None, help="рецепт энкодера (по умолчанию их configs/recipes/encoder.toml)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--host-corpus", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--host-content", choices=("on", "off"), default="off",
                    help="train-score: таблица контента обучения в ОЗУ хоста (запасной путь при нехватке памяти GPU)")
    ap.add_argument("--host-id-adam", choices=("auto", "on", "off"), default="auto",
                    help="train-score: моменты SparseAdam ID-таблицы в ОЗУ хоста (auto: если 3 × таблица + "
                         f"{NON_ID_GIB:.0f} ГиБ не влезает в карту; те же формулы, побитово)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--keep-ckpt", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    if args.step == "train-score" and not args.model:
        ap.error("train-score: нужна модель")

    from avito_ranker.threads import limit_threads  # noqa: PLC0415
    limit_threads(args.threads)
    from avito_ranker.features.store import set_threads  # noqa: PLC0415
    from avito_ranker.features.trajectory_encoder.files import recipe_file  # noqa: PLC0415
    set_threads(args.threads)
    recipe = tomllib.loads((args.recipe or recipe_file()).read_text(encoding="utf-8"))
    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:6.0f} s] {message}", flush=True)

    step = {"corpus": cmd_corpus, "train-score": cmd_train_score, "features": cmd_features, "check": cmd_check}[args.step]
    try:
        report = step(args, recipe, log)
    except TrainOOM as oom:
        oom.report["seconds"] = round(time.time() - started, 1)
        write_json(args.out_json, oom.report)
        return EXIT_OOM
    report["seconds"] = round(time.time() - started, 1)
    write_json(args.out_json, report)
    if args.step == "check" and not report["passed"]:
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
