"""g153 · вид «слепая к проду база» (R1 C2): сеть hivaze без входов, производных от f1..f5 организаторов.

f1 ≈ прод-оценка, то есть посредник позиции прод-выдачи; hivaze ни разу не удалял f1–f5. Где f входят в их сеть
(код aeb69b7, проверено по исходникам):

* плотный блок ``avito_ranker.model.dense.dense_features`` — первые 15 из 63 вычисляемых колонок: для каждого f_k
  сырое значение, z-оценка и перцентиль внутри ленты (колонки 3(k-1), 3(k-1)+1, 3(k-1)+2). Больше ``candidate_numeric``
  нигде в модели не читается;
* из 28 входов вида hl (``model_full_noenc.toml``) от f зависит один: ``ctx_nd_knn_f1`` (среднее f1 ближайших
  по вектору соседей в ленте, feed_context.py). Остальные 27 — счётчики/co-visitation/контекст по векторам.

Вид без входов f убирает ``ctx_nd_knn_f1`` из TOML модели (hvz_recipes_nof.py), а колонки f — из плотного блока этим
патчем. Код клона hivaze не меняется: патч ставится в процессе обучения (hvz_train_fmask.py) до построения сети.
Плотный блок становится уже (hl 95 колонок -> nof13 85, nof15 79), слои ``dense_mlp`` и ``wide`` — меньше.
Чекпойнт такой сети без патча не читается (размер dense_mean не совпадёт) — это громкая ошибка, а не тихая.
"""
from __future__ import annotations

F_COLUMNS = {k: (3 * (k - 1), 3 * (k - 1) + 1, 3 * (k - 1) + 2) for k in range(1, 6)}   # raw, z, rank
F_VIEW_INPUTS = {"ctx_nd_knn_f1": 1}       # входы вида, вычисленные из f_k
_state: dict = {}


def parse_drop(text: str) -> tuple[int, ...]:
    drop = tuple(sorted({int(x) for x in str(text).replace(" ", "").split(",") if x}))
    if not drop or any(k not in F_COLUMNS for k in drop):
        raise ValueError(f"--drop-f: нужны номера из 1..5, получено {text!r}")
    return drop


def forbidden_inputs(drop: tuple[int, ...]) -> set[str]:
    return {name for name, k in F_VIEW_INPUTS.items() if k in drop}


def install(drop: tuple[int, ...], log=print) -> dict:
    """Ставит патч (идемпотентно для того же набора). Возвращает {drop, n_computed, dropped_columns}."""
    import torch
    from avito_ranker import model as M
    from avito_ranker.model import config as C
    from avito_ranker.model import dense as D
    from avito_ranker.model import ranker as R

    drop = tuple(sorted(drop))
    if _state:
        if _state["drop"] == drop:
            return _state["info"]
        raise RuntimeError(f"патч f уже стоит для {_state['drop']}, просят {drop}: сначала uninstall()")
    n_total = C.N_COMPUTED_COLUMNS
    dropped = sorted(i for k in drop for i in F_COLUMNS[k])
    keep = [i for i in range(n_total) if i not in dropped]
    stock_dense, stock_n_dense = D.dense_features, C.RankerConfig.n_dense
    banned = forbidden_inputs(drop)
    cache: dict = {}

    @torch.no_grad()
    def dense_features(batch, view):
        bad = banned & {c.file for c in view.columns}
        if bad:
            raise ValueError(f"вид без f{drop}: во входах остались производные f: {sorted(bad)}")
        block = stock_dense(batch, view)
        key = (block.device, block.shape[-1])
        if key not in cache:
            cache[key] = torch.tensor(keep + list(range(n_total, block.shape[-1])), dtype=torch.long, device=block.device)
        return block.index_select(-1, cache[key])

    D.dense_features = dense_features      # dense_statistics (глобальное имя модуля dense)
    R.dense_features = dense_features      # Ranker.dense_features -> training_loss, predict, finetune
    M.dense_features = dense_features
    C.RankerConfig.n_dense = property(lambda self: len(keep) + self.view.n_dense_columns)
    info = {"drop_f": list(drop), "n_computed": len(keep), "dropped_columns": dropped,
            "forbidden_view_inputs": sorted(banned)}
    _state.update(drop=drop, info=info, stock=(stock_dense, stock_n_dense))
    log(f"[fmask] без f{','.join(map(str, drop))}: из {n_total} вычисляемых колонок плотного блока убраны {dropped} "
        f"-> {len(keep)}; запрещённые входы вида {sorted(banned)}")
    return info


def uninstall() -> None:
    if not _state:
        return
    from avito_ranker import model as M
    from avito_ranker.model import config as C
    from avito_ranker.model import dense as D
    from avito_ranker.model import ranker as R
    stock_dense, stock_n_dense = _state["stock"]
    D.dense_features = R.dense_features = M.dense_features = stock_dense
    C.RankerConfig.n_dense = stock_n_dense
    _state.clear()
