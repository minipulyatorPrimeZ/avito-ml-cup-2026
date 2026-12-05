# g146_t56arch — члены g146 конвейера B

Сеть T56+v3 (d128 × 4 блока над [пользователь, 256 событий, M кандидатов]) с тремя архитектурными добавками с нулевым стартом: x01 — поиск 16 похожих событий истории с вектором разности, x02 — гейт выхода внимания и cos в логитах, x03 — признаки почти-дублей среди кандидатов, e⊙u и линейный обход. Предобучение идёт на train с дистилляцией от учителя v3, затем делается K1 (5-фолдовое дообучение на val по пользователям).

## Члены и звенья

| звено | роль в итоговом файле | папка | sha предиктов (val / test) |
|---|---|---|---|
| PRE e12 EMA (сид 53) | база для K1s7 и train512 | `pre/` | zero-shot `epoch12_ema_val` 3638c6d2… / `epoch12_ema_test` c908f206… |
| **g146_k1s7** = `t56arch_x01x02x03_k1s7` | вес 0.20 в холодной ветке MF75 (cand7 → №8 → S989 → Efresh_S989) | `k1/` | `_lastval` 95f8b98f59ce… / `_test` 8f7395cf676c… |
| **g146 e12ema train512** | train-скоры для внешнего канала (вес 0.4) учителя `teacher-plds-g146-w40` → ученик hivaze `student-ds-plds-g146-s981` (1/9 смеси M в Efresh) | `train512/` | train: `g146_e12ema_train512.parquet` 7ff568e9… |
| штатная TAB-таблица | 26 корпусных признаков PRE и Z-колонки K1 | `stock_table_builder/` (неполный, см. ниже) | — |


## Откуда файлы

| здесь | источник (только чтение) | изменения |
|---|---|---|
| `pre/full_pre_arch.py`, `arch_g146.py`, `ARCH.json`, `full_pre_t56v3.py`, `PROPOSED_512x12.json`, `ENCODING`, `verify_inputs.py`, `tabpre_runtime.py` | `D:/avito/t56arch/code/` | нет |
| `pre/native/*.py`, `recipe.json`, `TEACHER_RELEASES.json`, `step_counts.json`, `RESUME_COMPAT.json`, `requirements.txt`, `vendor/src/*` | `D:/avito/t56arch/code/native/` (байтовая копия кода контроля T56+v3) | нет; тесты, `PROTOCOL.json`, `REPORT.md` и прочие отчёты не взяты |
| `pre/src/data.py` | `D:/avito/t56arch/code/src/data.py` (официальный, sha 21f42e17…) | нет |
| `pre/src/stats.py`, `pre/src/__init__.py` | `stats.py` — копия `pkg4070_d29_ft/native/src/stats.py` (= `avito-code/src/stats.py`, sha 02dd5b07…); `__init__.py` пустой | добавлены для сборки v1-кэша (`data.py` импортирует `src.stats`) |
| `pre/metadata/*.json` | `D:/avito/t56arch/code/metadata/` | нет |
| `k1/k1_g146.py` | `D:/avito/t56arch/k1_g146/k1_g146.py` | пути → `AVITO_*`; `gleb/` → `k1_engine/`; из строки `member` в RESULT.json убрано имя |
| `k1/k1_engine/pkg4070_k1/run.py`, `k1/k1_engine/pkg4070_d29_ft/{run.py,pack_inputs.py,k1s3.json,native/…}` | `D:/avito/t56arch/k1_g146/gleb/…` (движок K1) | в `pkg4070_d29_ft/run.py` список кандидатов data-root: `C:/avito/…`, `D:/avito/…` → `AVITO_DATA`; `SHA256SUMS` → `SHA256SUMS.orig` (исходные суммы, `run.py` теперь отличается) |
| `train512/g146_train_oof.py` | `D:/avito/t56arch/g146_train_oof/g146_train_oof.py` | пути → `AVITO_*`, код берётся из `../pre`, рантайм из `./native_gleb_v3` |
| `train512/native_gleb_v3/` | `D:/avito/t56arch/code/native_gleb_v3/` | нет (экспорт шёл на этом рантайме; `model.py` совпадает с `pre/native`, а `runtime/snapshot/long_runtime/nn_hist` отличаются) |
| `stock_table_builder/*` | `D:/avito/t56arch/code/historical/table_builder/` | `/workspace/...` → `AVITO_DATA` / `AVITO_FEATS` / `AVITO_WORK`; `sys.path` указывает на `../pre` |

## Переменные и раскладка входов

Используются переменные `$DATA` = `AVITO_DATA` и `$FEATS` = `AVITO_FEATS`, как у сокомандника.

- `AVITO_DATA` — распакованный competition.zip: `{train,val,test}/impressions/part-*.parquet`, `{split}/item_embeddings/{data.meta,data.memmap}`.
- `AVITO_CACHE` — `train/v0/` (v0-кэш train, 512 файлов + `V0_MANIFEST.json`).
- `AVITO_FEATS`:
  - `t56_stock/` — распакованные `gleb-T56-stock-table-0{1,2,3}-of-03.zip` (`table/`, `candidates/`). В исходном прогоне это `--share-root`.
  - `teacher_v3/` — распакованный `teacher_v3.zip` (`MANIFEST.json` sha 5c752e18…, `train/*.zstd.npz` × 512).
  - `valtest_v1/` — набор `gleb-n42-valtest-v1-407ada5d0b2f` (`n42_cache_manifest.json`, `cache/{val,test}/v1/*.parquet`).
  - `a2norm126/P0F_s42.pt` (sha c18797be…).
  - `release/split_manifest_val_a2.parquet` (sha ee60de35…) и `release/lastval_mask.parquet` (sha 9ad0c5ee…). Те же два файла нужно положить в `pre/release/`: PRE ищет их рядом с кодом (`full_pre_t56v3.py`: `A2SPLIT = ROOT/"release"`, `verify_inputs.py:51-52`).
  - `probe21/{lastval.parquet,test.parquet}` — эталонный порядок ключей для выходов K1.
- `AVITO_RUNS` — выходы (`g146_pre/`, `g146_k1s7/`, `g146_train512/`).
- `AVITO_WORK` — временные файлы (`k1_g146_inputs/` с junction-ссылками, рабочие каталоги K1).

## Команды по порядку

```bash
export AVITO_DATA=$DATA AVITO_FEATS=$FEATS AVITO_CACHE=$PWD/cache AVITO_RUNS=$PWD/runs AVITO_WORK=$PWD/work   # абсолютные: шаг 1 идёт из pre/

# 1. v0-кэш train (CPU, однопоточно; см. D:/avito/t56v3/code/README.md «Пересборка v0»)
cd pre && python -B -c "from src.data import build_split; p=build_split('train', cfg={'data_dir': r'$AVITO_DATA', 'cache_dir': r'$AVITO_CACHE'}, version='v0'); assert len(p)==512" && cd ..

# 2. Готовые входы (команд сборки нет, см. «Чего не хватает»): $FEATS/{t56_stock,teacher_v3,valtest_v1,a2norm126,release,probe21}, pre/release/

# 3. Проверка входов (CPU)
python -B pre/verify_inputs.py --data-root $AVITO_DATA --cache-root $AVITO_CACHE --share-root $FEATS/t56_stock --teacher-root $FEATS/teacher_v3 --output $AVITO_WORK/INPUT_VERIFICATION.json

# 4. PRE: 512 train-шардов × 12 эпох, KD от учителя v3, сид 53 (RTX 3090: 78 080 с ≈ 21,7 ч, bf16)
python -B -u pre/full_pre_arch.py --data-root $AVITO_DATA --cache-root $AVITO_CACHE --share-root $FEATS/t56_stock --teacher-root $FEATS/teacher_v3 --v1-cache-root $FEATS/valtest_v1/cache --a2norm-root $FEATS/a2norm126 --x01 --x02 --x03 --train --output $AVITO_RUNS/g146_pre/out --checkpoints $AVITO_RUNS/g146_pre/ckpt --limit-hours 30 --reserve-hours 2
#    -> ckpt/snapshots/epoch12_ema.pt (исх. sha 9d911af0…), out/pred/epoch12_ema_{val,test}.parquet

# 5. K1s7: 5 фолдов по пользователям на val, Adam 1e-4 × 3 эпохи, лучшая эпоха по внутреннему ES; test = среднее 5 моделей (3090: ~5,5 мин)
python -B -u k1/k1_g146.py --run --ckpt $AVITO_RUNS/g146_pre/ckpt/snapshots/epoch12_ema.pt --zero-val $AVITO_RUNS/g146_pre/out/pred/epoch12_ema_val.parquet --zero-test $AVITO_RUNS/g146_pre/out/pred/epoch12_ema_test.parquet --work $AVITO_WORK/g146_k1s7 --out $AVITO_RUNS/g146_k1s7 --ft-seed 7
#    -> t56arch_x01x02x03_k1s7_{lastval,test}.parquet (исх. 95f8b98f… / 8f7395cf…)

# 6. train-скоры для учителя g146-KD (3090: 2 091 с, bf16, batch 128; точные флаги исходного запуска не сохранились)
python -B -u train512/g146_train_oof.py --step-b --batch 128
#    -> $AVITO_RUNS/g146_train512/g146_e12ema_train512.parquet (исх. 7ff568e9…)
```

Код рассчитан на Windows (`k1_g146.py` создаёт junction через `_winapi`) и на одну видеокарту с bf16 (`k1_g146.py` требует `torch.cuda.is_bf16_supported()`).

## Важно про данные

- **PRE** видит только train. 26 корпусных признаков штатной таблицы на train построены методом crossfit: дни-источники `d' ≤ d−4` или `d' ≥ d+4`, то есть train-лента видит и более поздние train-дни. Для val/test корпус строится по всему train. 48 внутриленточных и 30 period-колонок на PRE равны нулю.
- **K1s7 использует трансдуктивные колонки val+test.** 30 period-колонок (`cand_vt`, `ih_vt_*`, `ch_vt_*`, `pop_win3h_rate` в окне ±3 ч, `pop_day_rate`, `covis_vt_*` и др.) посчитаны по всему периоду val+test без вклада своего пользователя. Меток в них нет, но будущие ленты в них входят. Веса этих колонок стартуют с нуля и обучаются в FT.
- **train512** — скоры на тех же 512 train-шардах, на которых модель обучалась. В имени скрипта написано «OOF», но предсказания не out-of-fold.

## Не очищено (оставлено как есть)

- `pre/native/*` и `train512/native_gleb_v3/*` (рантайм дистилляции): внутренний контракт `GPUHUB_DATA_*`, `GPUHUB_OUT`, `GPUHUB_CKPT`, `T3_*`, `TAB38_*`. Переменные выставляет `full_pre_t56v3.configure` из аргументов командной строки, `train512/g146_train_oof.py` — из `AVITO_*`. Переименование затронуло бы подписи возобновления и сверки SHA.
- Имена наборов `gleb-distill-teacher-v3`, `gleb-n42-valtest-v1…`, `s26_full_*` — это ключи в коде и сверках, а не учётные записи.
- `stock_table_builder/` — сборщик неполный: нет построения `pairs/`, `selection.json`, `candidates|sparse|dense/COMPLETE.json` и компиляции `aggregate.so` из `aggregate.cc`. Что именно этим кодом собрана использованная таблица, не подтверждено. Оставлен как справка о методе crossfit.
- В `k1_engine/pkg4070_d29_ft/native/src/` лежит полный `src` движка (`train_lgb.py`, `export.py`, `recipe.py`): `run.py` импортирует пакет целиком.

## Чего не хватает

1. Сборки штатной TAB-таблицы (`gleb-T56-stock-table`), кэша `gleb-n42-valtest-v1`, `a2norm126/P0F_s42.pt`, масок `a2split`/`lastval`, `probe21` — есть только готовые файлы с SHA, кода и команд нет.
2. Учителя v3: метки на train (`teacher_v3.zip` sha f777e4fe…). Код D23/D29/v1/DIN и способ получения train-меток (OOF или in-sample) не найдены. Состав учителя — `AVITO_HANDOFF.md:197`.
3. Генератора `V0_MANIFEST.json` для v0-кэша (его читает `train512`).
4. Точной командной строки экспорта train512.
