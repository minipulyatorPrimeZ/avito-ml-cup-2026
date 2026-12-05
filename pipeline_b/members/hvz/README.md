# Семейство hvz — сети на открытом решении hivaze (конвейер B)

Основная сила смеси конвейера B: 22 листа дерева `Efresh_S989` (`631008fb`) — ученики и базы hivaze с нашими патчами (13 в №8, 1 в S989, 8 из 9 членов M маршрута холодных).
Где каждый член стоит в смеси — `../README.md` (дерево происхождения); точные команды каждого задания — `../../RUN_CATALOG_B.md`, раздел «hvz».

## Что лежит в папке

| путь | что | откуда (архив `avito_handoff.zip`) |
|---|---|---|
| `scripts/fedos_train.py` | цикл обучения одного члена hivaze с возобновлением (state.pt каждые 20 мин) | `code/fedos/packages/g147_colab_hivaze/dev/` |
| `scripts/fedos_export.py` | выгрузка parquet `feed_id, item_id, score` (+ смесь `0.5·z(ft) + 0.5·z(trainonly)`) | там же |
| `scripts/fedos_extras.py` | 31 доп. признак дообучения (val/test) без энкодера | там же |
| `scripts/fedos_finetune.py` | дообучение на val: 5 фолдов по пользователям × 3 сида (их `07_finetune`), режим outer-FT | там же |
| `scripts/fedos_make_recipes.py` | рецепты вида hl (`teacher_hard_label_noenc.toml`, `model_full_noenc.toml`) из их рецептов | там же |
| `scripts/hvz_train.py` | обёртка `fedos_train.py`: val в логе = EVAL 10 791 лента, torch threads 1 | `code/fedos/packages/g153_colab_worker/worker/hvz/` |
| `scripts/hvz_train_fmask.py`, `scripts/hvz_fmask.py`, `scripts/hvz_recipes_nof.py` | вид nof13 («слепая к проду» база: без входов из f1–f3) | там же |
| `scripts/hvz_ft_resumable.py` | FT со снимком каждой из 15 моделей фолдов (возобновление) | там же |
| `scripts/hvz_teacher_mix.py` | учитель с внешним z-каналом: `T' = центр((1−w)·T + w·s·z(E))` | там же |
| `scripts/hvz_encoder.py` | их траекторный энкодер по шагам (корпус, 10 моделей, входы `pre2_*` / `pre_*`) | там же |
| `scripts/hvz_export_report.py` | `val_ndcg_all` (14 423 ленты) и `val_ndcg_eval` (10 791) в отчёт выгрузки | там же |
| `scripts/hvz_paths.py` | **новый файл**: `paths.toml` для `AVITO_PATHS` и проверка раскладки данных (функции дословно из `g147_colab_hivaze/dev/nb_helpers.py`) | — |
| `scripts/eval_feeds_10791.txt` | список `feed_id` EVAL (LASTVAL), sha256 `6a7f977b…`; нужен outer-FT (исключение EVAL) и отчётам | `worker/hvz/` |
| `patches/*.patch` + `SHA256SUMS.txt` | 23 патча поверх hivaze; sha256 совпадают с `overlay_patches` в заданиях | 21 — `g153_colab_worker/patches/`, 2 (`w19_*`, `w23_*`) — `code/mark/patches/` |
| `recipes_hivaze46/*.toml` | эталон рецептов hl (паритет с прогоном hivaze46 Глеба) для построчной сверки | `worker/hvz/gleb_hivaze46/recipes/` |
| `jobs_b.json` | 60 заданий дерева (без смоук-заданий): параметры, патчи по порядку, зависимости, железо, время, EVAL, sha256 выгрузок, команды | собрано из `code/colab_queue_done/*.json` |

Внешний код: hivaze, `https://github.com/hivaze/avito-personal-ranking-2026`, коммит `aeb69b77d3c23fc5ce05d126a0899a65fe4e7027`, лицензия MIT. В пакет не копируется. Снимок без `uv.lock` лежит в архиве: `code/gleb/packages/tesla_w128_lag/hivaze/`.

## Переменные окружения

| переменная | что |
|---|---|
| `AVITO_DATA` | распакованный `competition.zip` (`train/ val/ test/` с `impressions/` и `item_embeddings/`) |
| `AVITO_HIVAZE` (`$HV`) | чистый клон hivaze на `aeb69b77`, окружение `uv sync --frozen --no-default-groups` (Python 3.12, torch 2.11) |
| `AVITO_WORK` (`$W`) | рабочий корень hivaze (`root` их `paths.toml`): `artifacts/data/flat`, `artifacts/feature_cache`, `artifacts/exploration`, рецепты `fedos/recipes`, overlay-клоны `overlay/OV*` |
| `AVITO_RUNS` (`$R`) | выходы заданий: `$R/<задание>/members/<член>/{checkpoints,predictions,state.pt,done.json}`, `$R/<задание>/out/*.parquet` |
| `AVITO_PATHS` | переменная самого hivaze: путь к их `paths.toml` (своя копия на каждое задание с overlay или учителем) |
| `$B`, `$PY` | `$B` = эта папка `scripts/`; `$PY` = `$HV/.venv/bin/python` |

У hivaze данные соревнования ожидаются в `$W/artifacts/data/competition` — проще всего ссылкой на `$AVITO_DATA`.

## Подготовка (один раз, CPU + диск)

```bash
python $B/hvz_paths.py check --data $AVITO_DATA
mkdir -p $W/artifacts/data && ln -s $AVITO_DATA $W/artifacts/data/competition
python $B/hvz_paths.py paths --hivaze $HV --work $W --out $W/fedos/paths.toml
export AVITO_PATHS=$W/fedos/paths.toml OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 POLARS_MAX_THREADS=8
cd $HV
$PY scripts/01_flatten.py --threads 8          # размеры: train 3 151 208 лент / 246 745 836 строк, val 14 423 / 1 389 971, test 28 595 / 2 904 806
# exploration — замороженные файлы прогона hivaze46 (артефакты, не в git):
#   train_prandom.npz (sha256 bafb5b6b…) -> $W/artifacts/exploration/train_prandom.npz
#   position_proxy.txt (sha256 ae952072…) -> $W/artifacts/exploration/04b_posproxy.txt
#   в архиве: artifacts/hivaze_exploration/
$PY scripts/02_build_features.py counts covisitation context exposure --threads 8
$PY $B/fedos_extras.py --threads 8
PYTHONPATH=$B $PY $B/fedos_make_recipes.py --repo $HV --out $W/fedos/recipes
PYTHONPATH=$B $PY $B/hvz_recipes_nof.py   --repo $HV --out $W/fedos/recipes
diff <(grep -v '^model = ' $W/fedos/recipes/teacher_hard_label_noenc.toml) <(grep -v '^model = ' ../recipes_hivaze46/teacher_hard_label_noenc.toml)
```

Проверка holdout (воркер не начинал обучение без неё): 98 370 шагов у `teacher_hard_label_noenc.toml`, sha256 списка holdout (`feed_id` Int32) = `ba884db301cf6716…`. Вызов — `HOLDOUT_CHECK` в `code/fedos/packages/g153_colab_worker/worker/jobs.py` архива: `TrainingRecipe.read` → `read_exploration_probability` → `draw_holdout`.

## Overlay-клоны (наборы патчей)

Каждое задание с патчами работало в отдельной копии hivaze: исходный клон не меняется.

```bash
OV=$W/overlay/OV4          # имя набора — из RUN_CATALOG_B.md / jobs_b.json (overlay_set)
rsync -a --exclude .venv $HV/ $OV/
for p in <патчи набора по порядку>; do git -C $OV apply --check ../patches/$p && git -C $OV apply ../patches/$p; done
python $B/hvz_paths.py paths --hivaze $OV --work $W --out $OV/.g153_paths.toml
# далее: cd $OV; AVITO_PATHS=$OV/.g153_paths.toml; PYTHONPATH=$OV:$B (модули overlay раньше установленного пакета)
```

Воркер дополнительно проверял, что `avito_ranker` импортируется именно из overlay (`verify_overlay_imports` в `jobs.py`).

## Порядок заданий

1. Энкодер `enc-full-asm` (10 моделей; 7 шардов на картах ≥ 90 ГиБ + сборка) → входы `pre2_*` (train/val/test) и `pre_*` (val/test).
2. Базы w128 (`teacher_hard_label*`, holdout 30 000 лент): hl s955–s958, full s970–s973, pl_full s970/s971, DualStream s970–s973, v2-OvN s990, v2-SoftClone s991/s992, nof13 s955, а также базы-члены H3 (s992 twin-world, s998 PF+DN, w192 et510 s991).
3. Дампы train-скоров баз (`05_build_teacher.py dump`): hl4, full4, plfull-2, dualstream-4, v2-ovn-softclone-2.
4. Учителя (`05_build_teacher.py average`, центрированное среднее): mean8 = full4 + hl4; plds = plfull-2 + dualstream-4 (6 моделей); plds8 = plfull-2 + dualstream-4 + v2-ovn-softclone-2 (8 моделей); plds-g146-w40 = plds + внешний канал g146 (вес 0.4, см. `../g146_t56arch/`).
5. Ученики w192 (99 840 шагов, holdout 0, KD 0.5 к учителю): student-full s981 (mean8), plds s980/s981, ds4 s980, v2sc-plds8 s981, me16dedup s989 и ученики-члены H3.
6. outer-FT (`finetune.toml`, все 42 доп. входа, AdamW 5e-5, EMA 0.99, 5 фолдов по пользователям × 3 сида × 4 эпохи) только на лентах val вне EVAL: для v2sc-plds8 s981 — 3 615 лент, исключены 10 318 пользователей EVAL. Выгрузка: `__trainonly__`, `__outerft__` и `_outerft_mix__final__` (= `0.5·z(outerft) + 0.5·z(trainonly)`).

Шаблоны команд по типам заданий (как их выполнял воркер `jobs.py`) и подстановка для каждого из 60 заданий — `../../RUN_CATALOG_B.md`.

## Железо и время (по job-JSON)

- Базы и ученики: Colab, RTX PRO 6000 Blackwell 96 ГБ или A100 80 ГБ. База w128 — 65–160 мин, ученик w192 — 79–175 мин, outer-FT — 2–7 мин, энкодер — 7 шардов по 46–94 мин.
- Пик памяти ученика полного вида ≈ 52.5 ГиБ (у v2sc-plds8 s981), то есть нужна карта ≥ 55 ГиБ. Шардам энкодера нужны карты ≥ 90 ГиБ.

## Воспроизводимость — честно

- Побитно обучение не повторяется (GPU, bf16/TF32): новый член совпадёт с нашим по NDCG и Spearman в пределах сидового шума, не по sha. Эталонные sha256 выгрузок — в `jobs_b.json` (`outputs_sha256`).
- Код — состояние архива на 04.12; задания шли 21–24.11. `hvz_train.py` в архиве (sha256 `fa91725a…` после LF) не совпадает с записью `VENDORED_FROM_G152.sha256` (`0c9b4af4…`): файл правили после вендоринга. Какая версия была у каждого задания, по архиву не установить. Патчи сверены точно: sha256 = `overlay_patches` заданий.
- Время в таблицах — `used_minutes` всего задания на Colab (подготовка данных + обучение + выгрузка), не чистое обучение. Чистое — `result.summary.train_minutes` в `jobs_b.json`.

## Изменения при очистке

- Все текстовые файлы приведены к LF (в архиве — CRLF после checkout на Windows). После этого sha256 `eval_feeds_10791.txt` (`6a7f977b…`), рецептов hivaze46 и двух патчей из `code/mark/patches/` совпали с эталонами из заданий.
- `fedos_finetune.py`: `default_eval_feeds_path()` сначала ищет `eval_feeds_10791.txt` рядом со скриптом (раньше — только по путям пакетов воркера).
- `hvz_paths.py` — новый: три функции из `nb_helpers.py` дословно плюс CLI. Остальное `nb_helpers.py` (журнал Colab, баннеры ноутбука) не перенесено.
- Не перенесено (обвязка Colab/очереди/GitHub): `worker/jobs.py`, `worker_main.py`, `cq.py`, `gh.py`, `ckpt_release.py`, `supervisor.py`, `encplan.py`, `queue.py`, `launch.py`, `colab_api.py`, `status.py`, `lint_queue.py`, `g154_speedup/`, `exact947`, псевдоленты (`hvz_pseudo.py`, `hvz_train_pk.py`) — членам `631008fb` они не нужны. Логика шагов из `jobs.py` переписана в команды `RUN_CATALOG_B.md`.

## Не очищено (оставлено как есть)

- `fedos_train.py`, `fedos_finetune.py`, `hvz_ft_resumable.py`: аргумент `--drive-dir` — это просто папка, в которую зеркалится состояние (на Colab — Google Drive). Работает с любой локальной папкой; имя и комментарии про Colab/Drive не переименовывали, чтобы не трогать код обучения.
- `hvz_encoder.py` — как есть: память и раскладка корпуса в ОЗУ хоста настраиваются флагами (`--host-corpus/--host-content/--host-id-adam`).

## Чего нет

- Весов моделей, дампов учителей (по ≈ 1 ГБ), входов энкодера (40 массивов ≈ 6.3 ГБ) — только в приватных релизах команды. Предикты членов для пересборки смеси — в `../../build/` (уровень 1).
- Контрольные сиды 975/977 (K-линия KMc, обучение на 2×4090) — не члены `631008fb`, здесь не описаны.
