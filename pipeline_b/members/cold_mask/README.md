# cold_mask — холодная маска (cand_tr == 0) и fresh-флаг

Здесь нет моделей: путь от сырых данных к колонкам `cold`, `cold_frac`, `day` и к fresh-маршруту.

## Где это в итоговом файле

- **cand7 / №8 / S989:** гейт холодной ветки `w_f = min(cold_frac_f / 0.5, 1)`, где `cold = cand_tr == 0` (только train). Контроль: на VAL холодных 480 462 из 1 389 971 кандидатов (34,57%), на TEST 1 341 493 из 2 904 806 (46,18%).
- **Efresh_S989 (631008fb):** лента идёт в маршрут `0.6·WZP(S989) + 0.4·M`, если доля «свежих холодных» кандидатов ≥ 0.5. Свежий холодный — `cold` и item ни разу не был кандидатом в val/test в строго более ранний день.


## Откуда файлы

| здесь | источник (только чтение) | изменения |
|---|---|---|
| `src/stats.py` | архив `x_handoff/avito_handoff/code/avito-code/src/stats.py` (без учёта CRLF совпадает с `avito-ml-26-history/avito-code/src/stats.py`, sha 02dd5b07…) | нет |
| `src/data.py` | `…/code/avito-code/src/data.py` (без учёта CRLF — официальный, sha 21f42e17…) | `load_cfg()`: `data_dir`/`cache_dir` берутся из `AVITO_DATA`/`AVITO_CACHE`, `config.json` стал необязательным; добавлен `import os` |
| `src/__init__.py` | `…/code/avito-code/src/__init__.py` | нет |
| `build_base.py` | `…/code/bank/build_base.py` | `C:\avito\competition` → `AVITO_DATA`; `C:\avito\cache\stats\item_cand.parquet` → `AVITO_CACHE/stats/item_cand.parquet`; `C:\avito\tmp\g148\split_manifest_val_a2.parquet` → `AVITO_FEATS/release/…`; `C:\avito\tmp\g148\probe21\lastval.parquet` → `AVITO_FEATS/probe21/lastval.parquet` |
| `e_fresh_build.py` | `…/code/fedos/packages/g153_colab_worker/scripts/e_fresh_build.py` | `sys.path` указывает на папку скрипта вместо `code/bank` |
| `bank_lib.py`, `e_cold_build_lib.py` | `…/code/bank/bank_lib.py`, `…/scripts/e_cold_build_lib.py` | `free_gib(path='C:\\')` → `'.'` |

## Команды по порядку

```bash
export AVITO_DATA=$DATA AVITO_CACHE=$PWD/cache AVITO_FEATS=$FEATS

# 1. item_cand.parquet: cand_tr / pos_tr / ctr_tr / mean_pos_tr по всем 512 train-шардам для item из кандидатов val ∪ test (CPU)
python -m src.stats --only item_cand            # из папки cold_mask/; -> $AVITO_CACHE/stats/item_cand.parquet (+ user_cand.parquet, meta.json)

# 2. base_{val,test}.parquet: cold = fill_null(cand_tr, 0) == 0, cold_frac по ленте, day (val: date_msk из манифеста; test: дата по UTC+3)
python build_base.py                            # -> artifacts/bank_work/base_{val,test}.parquet

# 3. fresh и Efresh: first_day(item) = min день кандидата в val ∪ test; fresh = cold & (first_day >= day); маршрут при доле fresh >= 0.5
python e_fresh_build.py                         # -> artifacts/subs/FD_Efresh_cold50_m40_S989_<sha8>.parquet (исх. 631008fb…)
```

Для шага 3 нужны готовые файлы в `artifacts/subs/`: `FD_me16dedup_S989_wzrp_sym_tr_a16_4aeadd35.parquet`, `FD_cand8_p2b_cap50_mf75_s981out_20_40_2831d51d.parquet`, `FD_H3_D7w100_e7f394c0.parquet` (смесь M), а для сверки шага 0 — `FD_E_cold50_m40_12f77d58.parquet` и `FD_E_cold50_m40_S989_d14143c4.parquet`. Все они есть в архиве `x_handoff/avito_handoff/artifacts/subs/`. Там же, в `artifacts/bank_work/`, лежат готовые `base_{val,test}.parquet`. Fresh-флаг задают строки 18–27 исходного `e_fresh_build.py` (в копии 19–28). Сборка S989, №8 и M из сохранённых скоров описана в [README конвейера B](../../README.md).

## Данные и утечки

- `cand_tr` — только train (кандидаты и метки train). Из val/test берётся лишь список item-кандидатов: таблица строится для множества B = item из кандидатов val ∪ test, item без показов в train получает null → 0 → холодный.
- `fresh` использует только кандидатов и дни val/test, причём строго более ранние дни. Меток нет.
- В `item_cand.parquet` есть и `cand_v`, `cand_t`, `cand_vt` — показы по всему val+test. Для маски они не используются.

## Не очищено

- `build_base.py`, `e_fresh_build.py`, `bank_lib.py` пишут и читают относительные `artifacts/bank_work`, `artifacts/subs`, `out/`, `code/bank` (как в архиве). Абсолютных путей нет, на `AVITO_*` не переводились, чтобы не расходиться со `build/`.
- `src/data.py` содержит и сборку признаков v0/v1 целиком: `stats.py` импортирует из него `load_cfg`, `part_files`.

## Чего не хватает

1. SHA и дата сборки исходного `item_cand.parquet` (`C:\avito\cache\stats\`) нигде не записаны. Сверять по контрольным долям холодных (34,57% / 46,18%) или по `base_*.parquet` из архива.
2. Происхождение `split_manifest_val_a2.parquet` (колонка `date_msk`) и `probe21/lastval.parquet` (`LASTVAL`, `_es`): готовые файлы команды, кода сборки нет. Для `cold`/`cold_frac` они не нужны, для `day` на val и для разметки EVAL/ES нужны. Совпадает ли этот манифест с файлом K1 (sha ee60de35…), не проверено.
