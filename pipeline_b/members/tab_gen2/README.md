# tab_gen2 — табличные сети TAB-Gen2 (только train, без KD)

Модель `TABv2Ranker`, пресет `v100_full`. Вход — 65 FP32-признаков через PeriodicPLR: 31 heavy-tail-базис по f1–f5, признаки эмбеддингов и истории, соседей по ленте и 16 корпусных счётчиков `ch_tr_*`/`ih_tr_*`. Сверху Modern-T56-MatchBlock (top-16, MLP(k_c−k_h)) и SetBlocks. Обучение идёт сразу с сырых шардов, кэшей признаков нет. Обе модели train-only: val в обучении не участвует.

## Члены

| член | роль в итоговом файле | папка | sha val / test |
|---|---|---|---|
| **tab_gen2_hist_v100_s42** (trainonly) | вес 0.05 в холодной ветке MF75 (cand7 → №8 → S989 → Efresh_S989) | `hist_v100/` | a5fba2fd6ae8… / 22a62e15d116… |
| **tab_gen2_v4_s42** (trainonly) | 1 из 9 моделей смеси M в маршруте Efresh (0.4·M в лентах со свежими холодными) | `v4/` | 3d13c01bf303… / e1072a3ed90b… |

## Откуда файлы

| здесь | источник (только чтение) | изменения |
|---|---|---|
| `hist_v100/{train_gpu_handoff.py, corpus_history_table.py, tab_v2_matchblock.py, unified_hstu_tab.py, safety_guards.py, gated_softclone_loss.py, teacher_kd_loader.py, __init__.py, eval_feeds_10791.txt}` | `avito-ml-26-history/mark/packages/tab_gen2_xkd_v100/` (коммит a6e82001c, 23.11 06:33 МСК; прогон стартовал в 06:46 с проверкой «12/12 SHA-256 OK») | `tab_v2_matchblock.py`: одно слово в docstring; `safety_guards.py`: запасной путь пакетов `~/.cache/fedos-py` → `./.pyoverlay` (рядом с кодом) |
| `v4/{те же 9 файлов}` | `avito-ml-26-history/mark/packages/tab_gen2_v4_v100/` (коммит 1ef28483d, 23.11 15:51 МСК) | те же две правки |
| `v4/run_tab_gen2_v4_blackwell.py` | архив `x_handoff/avito_handoff/code/fedos/packages/g153_colab_worker/scripts/run_tab_gen2_v4_blackwell.py` (обёртка Colab-задания `tab-gen2-v4-blackwell-s42`) | переменные `G153_*` → `AVITO_*` (см. ниже); тренер по умолчанию берётся из этой папки; убраны фильтр `GH_TOKEN` и дедлайн `G153_DEADLINE` (чанк всегда ≤ 200 мин) |
| `*/SHA256SUMS.orig.txt` | исходные `SHA256SUMS.txt` пакетов | без изменений (в них есть README и тесты, которые сюда не взяты) |
| `*/SHA256SUMS.txt` | пересчитаны по файлам этой папки | отличаются от исходных только для `safety_guards.py` и `tab_v2_matchblock.py`; обёртка v4 сверяет именно этот файл |

Сопоставление переменных обёртки v4: `G153_WORK` → `AVITO_WORK` (рабочий каталог `tab_gen2_v4_work`); `G153_OUT_DIR` → `AVITO_RUNS/tab_gen2_v4`; `G153_WORK/artifacts/data/competition` → `AVITO_DATA`; `G153_WORK/artifacts/data/flat` → `AVITO_FEATS/flat`; `G153_JOB_DIR` → чекпойнты в `<work>/checkpoints`; `G153_JOB_ID` → `tab_gen2_v4_s<seed>`. Аргументы командной строки не менялись.

## Команды

`$DATA` = распакованный competition.zip (`{train,val,test}/impressions/*.parquet` + `item_embeddings/`). Запуск из папки члена. Оба тренера принимают `--data-root/--work-dir/--ckpt-dir`, переменные `GPUHUB_*` им не нужны.

```bash
# остановка по бюджету чанка 195 мин с экспортом: обучено 99/512 шардов (605 136 лент), 11 160 с
cd hist_v100
python -B -u train_gpu_handoff.py --stage train --model tab_v2 --preset v100_full --dtype auto \
  --loss ovn --batch-feeds 16 --grad-accum 1 --epochs 1 \
  --lr 1.5e-3 --weight-decay 3e-4 --warmup-steps 500 --ema-decay 0.9995 \
  --seed 42 --member tab_gen2_hist_v100_s42 --teacher-weight 0.0 \
  --data-root $DATA --work-dir $AVITO_RUNS/tab_gen2_hist_v100_s42 --ckpt-dir $AVITO_WORK/tab_gen2_hist_ckpt \
  --eval-exclude-feeds eval_feeds_10791.txt \
  --corpus-history-cache-dir $AVITO_WORK/corpus_history \
  --max-chunk-minutes 195 --export-on-budget-stop --export-reserve-minutes 18 \
  --max-ckpt-mb 450 --max-rss-gib 21 --vram-fraction 0.72 --num-threads 6
# tab_gen2_v4_s42 — точные аргументы Colab-задания (RTX PRO 6000 Blackwell, bf16, полная эпоха 3 151 208 лент, 121,8 мин)
cd v4
python -B -u run_tab_gen2_v4_blackwell.py --seed 42 --member tab_gen2_v4_s42 --dtype bf16 --batch-feeds 64 \
  --lr 0.003 --max-rss-gib 140 --num-threads 16 --teacher-weight 0 --corpus-partitions 128 \
  --competition-root $DATA --flat-dir $FEATS/flat
# то же без обёртки (так обёртка вызывает тренер; --loss не задан в задании -> дефолт обёртки softclone_c93):
python -B -u train_gpu_handoff.py --stage train --model tab_v2 --preset v100_full --device cuda:0 --dtype bf16 \
  --loss softclone_c93 --batch-feeds 64 --grad-accum 1 --epochs 1 --lr 0.003 --weight-decay 0.0003 \
  --warmup-steps 500 --ema-decay 0.9995 --seed 42 --member tab_gen2_v4_s42 --teacher-weight 0 \
  --data-root $DATA --work-dir $AVITO_WORK/tab_gen2_v4_work/handoff_work --ckpt-dir $AVITO_WORK/tab_gen2_v4_work/checkpoints \
  --eval-exclude-feeds eval_feeds_10791.txt --corpus-history-cache-dir $AVITO_WORK/tab_gen2_v4_corpus \
  --corpus-history-partitions 128 --max-rss-gib 140 --num-threads 16 --max-chunk-minutes 200 \
  --chunk-stop-exit-code 76 --max-ckpt-mb 450 --plr-fit-feeds 2048 --save-every-steps 500
```

Обёртке v4 обязательно нужен `--flat-dir`: каталог `flat/{train,val,test}` в формате данных hivaze (`feeds.parquet`, `cand_*.npy`, `hist_*.npy`). Он используется для сверки порядка ключей выходов. Если в `$DATA` нет 512 исходных train-шардов, обёртка пересобирает шарды из `flat`.

## Данные и утечки

- Корпус в hist_v100 строится так: train-лента дня d видит только дни s < d, с вычетом вклада своего пользователя. Val/test видят все дни train. Из val/test для корпуса читается только `user_id`. В v4 корпус каузальный, `log1p(past_count)`.
- Метки val/test не используются. `eval_feeds_10791.txt` (sha 6a7f977b…) — файрвол: тренер проверяет, что EVAL-лент нет в обучении. Будущих колонок нет.

## Не очищено (оставлено как есть)

- `train_gpu_handoff.py` и `safety_guards.py` в обеих папках: значения по умолчанию из `GPUHUB_*`/`HUB_*` (наследие Tesla-моста), сторож памяти cgroup, проверки под V100 (`sm_70`). Это 125–145 КБ кода, правка рискованна. При явных `--data-root/--work-dir/--ckpt-dir` переменные не нужны.
- В комментарии `hist_v100/train_gpu_handoff.py:123` осталась ссылка на исходный файл кривой пропенсити (`…/g139_histfix/pkg/debias_n128.py`). Это ссылка на источник, путь не исполняется.
- В обёртке v4 остались автоустановка `torch/numpy/polars/pyarrow` через pip/uv (отключается `--skip-pip`), размещение кэша корпуса в `/dev/shm` при ≥ 85 ГиБ свободных и пересборка шардов из `flat`.

## Чего не хватает

1.
2. `report.json` прогона v4. Из него неизвестно, пересобирались ли train-шарды из `flat` (поле `data_source`), и фактическое значение `--loss`.
3. Тестов пакетов (`tests/`) и README Марка: они не нужны для обучения и лежат в исходном репозитории.
