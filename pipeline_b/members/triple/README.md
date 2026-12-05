# Семейство «тройка» (R4 + TAB23 + ½TAB29), конвейер B

```
тройка = rec(TAB23, rec(TAB53n, TAB29)) + 0.8·g_Z + 0.1·z(R4_raw)
rec(a, b) = z((z(a) + z(b)) / 2),  z — по ленте, float64, ddof=1, знаменатель ≥ 1e-9
nog = тройка − 0.8·g_Z   (входит в №6/№7/№8 как c6_nog_vz = feed_z(0.5·z(nog) + 0.5·c6_h))
```

| Член | Что это | Корзина |
|---|---|---|
| TAB53n | NN-ученик D v3 (T3 d128×4, H256), seed 53, KD к учителю v3, корпусная таблица TAB на PRE, кодировка TAB53n | z-среднее: zero-shot EMA e12 + K1s7 |
| TAB23 | то же, seed 23 | zero-shot EMA e12 + K1s7 + K1s3 |
| TAB29 | то же, seed 29 | zero-shot EMA e12 + K1s7 |
| R4 | LightGBM LambdaRank: 398 признаков P5 + 4 строго прошлых приора + 114 графовых, 5 сидов, только train + ES на LASTVAL ES | среднее сырых скоров 5 моделей (float64 → float32) |
| g_Z | канал g, сырой, вес 0.8 | см. `../g_channel/` |

D23, D29 и P5 в тройке сокращаются (формула `replay()` в `assemble_triple.py`); они нужны только для побитной сверки с колонками P43/P43B.
Учитель v3 нужен косвенно: TAB-ученики обучены на его метках.

## Файлы и откуда взяты

| Файл | Источник | Изменения при очистке |
|---|---|---|
| `assemble_triple.py` | `D:/avito/probe21/unz/replay.py` (SHA 339c062f…, релиз probe21 от 20.11) | CLI на две таблицы, добавлены `triple_closed()`, `basket()`, запись `triple_{val,test}.parquet`; функция `replay()` без изменений |
| `tab_pre/native/*` | `D:/avito/t56v3/code/native_gleb_v3/` — пакет D-ученика v3 + патч учителя v3 Глеба; model.py 1f3b75dd267d, runtime.py 434aef10a311, snapshot.py 67a3540b246b, activation_runtime.py 6b4167140726 совпадают с эталоном TAB53n (`D:/avito/v4label/handoff/reference/native/`) | без изменений (см. «Не очищено») |
| `tab_pre/tabpre_runtime.py` | `D:/avito/t56v3/code/tabpre_runtime.original.txt`, SHA 778ef31b5d38 — тот самый рантайм TAB23/TAB29/TAB53n | пути `/workspace/...` заменены на `AVITO_TAB_TABLE`, `AVITO_CACHE`, `AVITO_FEATS`; кодировка может задаваться `AVITO_TAB_ENCODING` |
| `tab_pre/run_tab_pre.py` | адаптация `D:/avito/t56v3/code/full_pre.py` (SHA 13f863302715, раннер Глеба для T56) | убрана маска T56 (26 колонок), сид и кодировка — аргументы, пути — `AVITO_*`; **оригинальный запускатель TAB (worker.py ctrl53 → prepare_execution.py → install.py на арендованном сервере) не найден как файл**, раннер повторяет его контракт: `run_distill --teacher v3 --seed S --shard-order seed --epochs 12`, KD по умолчанию (tau 2, alpha 0.5, kl) |
| `tab_pre/verify_inputs.py` | `D:/avito/t56v3/code/verify_inputs.py` | каталог релизных масок — `AVITO_RELEASE` |
| `tab_pre/src/data.py` | `D:/avito/t56v3/code/src/data.py`, SHA 21f42e17dc56 (= официальный `avito-code/src/data.py`) | без изменений |
| `tab_pre/metadata/*.json` | `D:/avito/t56v3/code/metadata/` — пины штатной таблицы (MANIFEST 9672f58d43a9, нормировка 56ea60dc4c07, source_days ec591e0f…, COMPLETE cd52b75b…, V0_SHA256) | без изменений |
| `tab_pre/ENCODING` | новый, `TAB53n` (подтверждено для TAB23/TAB29/TAB53n по `data_fingerprint …:TAB53n` манифестов) | — |
| `k1/pkg4070_d29_ft/*` | `avito-ml-26-history/gleb/packages/pkg4070_d29_ft/` | `choose_data_root`: убраны пути `C:/avito`, `D:/avito`, `GPUHUB_DATA_*`, добавлен `AVITO_DATA`; строка run.py в `SHA256SUMS` пересчитана |
| `k1/pkg4070_k1/run.py` | `…/gleb/packages/pkg4070_k1/run.py` | без изменений |
| `k1/pkg4070_tab42/run.py` | `…/gleb/packages/pkg4070_tab42/run.py` | только докстринг (слово «hub») |
| `k1/build_inputs.py` | `…/avito-code/gleb-local/queue_4070/build_inputs.py` | только докстринг (упоминание релизов) |

## Команды (по порядку)

`$DATA` = `AVITO_DATA` (распакованный competition.zip), `$CACHE` = `AVITO_CACHE`, `$FEATS` = `AVITO_FEATS`, `$RUNS` = `AVITO_RUNS`, `$WORK` = `AVITO_WORK`. По умолчанию — относительные `data`, `cache`, `feats`, `runs`, `work`.

1. **Кэш avito-code.** train v0 (512 файлов, без `n_files`), val/test v1 (все 64 файла) в `$CACHE/{train/v0,val/v1,test/v1}`:
   `python -B -c "from src.data import build_split; build_split('train', cfg={'data_dir':'$DATA','cache_dir':'$CACHE'}, version='v0')"` (из `tab_pre/`, см. `D:/avito/t56v3/code/README.md`).
   v1 для val/test в оригинале — набор `gleb-n42-valtest-v1-407ada5d0b2f`; его точная команда сборки не найдена (avito-code: `src/data.py` + `src/stats.py --version v1`).
2. **Таблица TAB** (кросс-фит по UTC-дням, ±3 дня исключены, α=20, вычет будущих вкладов того же пользователя) → `$FEATS/tab/{table,candidates}`. Сборщик — `historical/table_builder` из пакета T56 Глеба; в конвейере B он лежит в `../g146_t56arch/stock_table_builder/` (источник `D:/avito/t56v3/code/historical/table_builder/`). Побайтное совпадение со сборщиком, исполненным 18.11, не доказано (совпадают поздние правки).
3. **Метки учителя v3** → `$FEATS/teacher_v3/{MANIFEST.json,train/*.npz}` (MANIFEST 5c752e18…, архив f777e4fe…). Код сборщика меток сюда не перенесён (см. «Чего не хватает»).
4. **Нормировка 104 признаков** `$FEATS/a2norm126/P0F_s42.pt` (SHA c18797be…) и релизные маски `$FEATS/release/{split_manifest_val_a2.parquet (ee60de35…), lastval_mask.parquet (9ad0c5ee…)}`.
5. **PRE трёх учеников** (CUDA, BF16, 512 × 12 эпох, 299 016 шагов, EMA e4/e8/e12 и zero-shot val/test):
   ```
   python tab_pre/verify_inputs.py --data-root $DATA --cache-root $CACHE --share-root $FEATS/tab --teacher-root $FEATS/teacher_v3 --output $RUNS/tab_inputs.json
   python tab_pre/run_tab_pre.py --seed 53            # CPU-проба первого шарда train/val/test
   python tab_pre/run_tab_pre.py --seed 53 --train    # TAB53n -> $RUNS/tab_pre_s53/{out,ckpt}
   python tab_pre/run_tab_pre.py --seed 23 --train    # TAB23
   python tab_pre/run_tab_pre.py --seed 29 --train    # TAB29
   ```
   Для пересобранной таблицы, байты которой отличаются от пинов, добавить `--skip-pins`.
6. **K1** (5 релизных фолдов по user, Adam 1e-4, 3 эпохи, patience 3, batch 128, BF16 обучение / FP32 прогноз, 30 period-колонок обнуляются): вход — каталог/ZIP с `MANIFEST.json`, сжатым чекпойнтом EMA e12 (`build_inputs.compact_checkpoint`, ema_key `state_dict` для нативного снапшота), `cache/{val,test}/v1`, релизными масками.
   ```
   python k1/pkg4070_d29_ft/run.py --input <пакет D29> --data-root $DATA --out $RUNS/k1_d29        # контроль D29 K1s3: 0.390106 ±0.0003
   python k1/pkg4070_tab42/run.py --input <пакет TAB53n> --data-root $DATA --out $RUNS/k1_tab53n   # паритет K1s7 fold0, затем K1s3 (5 фолдов)
   python k1/pkg4070_k1/run.py --input <пакет с когортами> --data-root $DATA --out $RUNS/k1_<имя>
   ```
   Выход: `val_pred.parquet` (OOF), `test_pred.parquet` (среднее 5 фолдов). **Это реимплементация для RTX 4070; паритет фолда 0 TAB53n K1s7 с исходным K1 не пройден (−0.00064 при допуске ±0.0003).** Исходный K1 TAB-учеников (`ft_worker.py` + `tabpre_runtime.install_ft`, сиды порядка батчей 700–704 / 300–304) как файл не найден.
7. **R4** — кода в пакете нет (см. ниже).
8. **Канал g** — `../g_channel/`.
9. **Сборка тройки.** Корзины: `basket(z, zero, k1s7[, k1s3])`; таблица `lastval.parquet`/`test.parquet` с колонками D23, D29, TAB53n, TAB23, TAB29, g_Z, P5_Z, R4_raw (как в релизе probe21: lastval SHA 1c3ef12c…, test 1174cd85…):
   ```
   python assemble_triple.py --folder $RUNS/triple_inputs --check
   python assemble_triple.py --folder $RUNS/triple_inputs --out $RUNS/triple
   ```
   Экспорт предсказаний — `to_unique_ranks(tiebreak=f1)` из `avito-code/src/export.py` (общий для конвейера).

## R4 (кода нет)

- Рецепт: LightGBM 4.7.0 CPU, `objective=lambdarank`, num_leaves 63, learning_rate 0.04, min_data_in_leaf 500, feature_fraction 0.7, max_bin 127, lambdarank_truncation_level 300, label_gain [0,1], deterministic; ES по NDCG на LASTVAL ES (3 607 лент) на 1-м дереве и каждые 10, терпение 100, максимум 500. Сиды/деревья: 71616/390, 42/500, 7/460, 3/390, 11/360. Train: 171 114 лент (22 839 578 кандидатов) домена «случайных» лент без hold 42 809. Адаптации на val нет.
- Признаки: 398 признаков P5 (**включая 9 будущих `corpus_next_*`**), 4 приора (past_ad_ctr, past_cat_ctr, past_user_cat_ctr по Beta(0.2; 19.8) из строго ранних меток train; past_ad_impressions), 114 графовых cf_graph ({covisit, rp04, rp07} × {all, recent10, deep, deep10} × {sum, max, count} + actor_degree, weighted_degree и их rank/z; истории train ∪ val ∪ test, фолд актора исключён).
- Код существовал только на арендованном сервере; тексты частично есть в журналах исполнителя: `avito-ml-26-history/avito-code/gleb-local/work/codex/gbdt_r4_confirm.log` (r2_fit.py ≈1975–2290, r2_priors.py/base.py ≈2884–3420, common.py графа 3451–3540, fit_r4.py 4087–4250, r4_inputs.py 4326–4440, measure.py 4832–5130), `vast_full34.log` (run_r4.py ≈60495–60575), `dir43_r4.log` (infer.py 7968–8140). Полного кода графа (graph.py, publish.py), `priors.so` и построителя 398 признаков нет — перенос невозможен без домыслов.

## Не очищено

- `tab_pre/native/*`: пакет читает входы через `GPUHUB_DATA_<ИМЯ>`, `GPUHUB_OUT`, `GPUHUB_CKPT` (имена входят в подпись возобновления). Оставлено как есть; `run_tab_pre.py` выставляет эти переменные из `AVITO_*`.
- `k1/*`: пакеты закреплены SHA (`SHA256SUMS`, включая входной ZIP `gleb-pkg4070-d29-ft.zip` и `MANIFEST.json`); пересобранный вход требует правки этих строк или передачи распакованного каталога через `--input`. `pkg4070_tab42` проверяет SHA исходного чекпойнта TAB53n (`fffccc6c…`) и наличие `vast_fold0.parquet` (эталон фолда 0) — без исходных артефактов он не запустится.
- `k1/build_inputs.py`: профили только D29/D23 и TAB53n e4/e8; базовый каталог `pkg_4070/smoke/inputs` первого пакета 4070 не входит в конвейер.

## Чего не хватает

- Запускатель TAB PRE и штатный K1 исходного сервера (worker.py, prepare_execution.py, install.py, ft_worker.py, handoff_k1.py) — только тексты в журналах `avito-ml-26-history/avito-code/gleb-local/work/codex/{tabpre_full,vast_tab53,vast_tab37,vast_plan29}.log`.
- Сборщики меток учителей: v1 (`teacher.py`, `inference.py` в `…/codex/vast_distill.log` 7512–7655), v3 (`blend.py`, `infer_train.py` в `…/codex/vast_teacher_v3.log` 6341–6358, 8710–8870); архив релиза кода учителя v3 (17 658 Б, SHA f424be51…) на этом ПК не найден.
- Пакет D-ученика, на котором обучены D23/D29 (`/workspace/distill/train.py`, порядок файлов 23000+epoch), — отличается от `tab_pre/native` (v3); D23/D29 для тройки не нужны.
- Чекпойнты, предсказания, SHA OOF K1 всех трёх TAB, SHA test zero-shot TAB53n/TAB23.
- Код R4 (см. выше) и сборщик набора v1 val/test.
