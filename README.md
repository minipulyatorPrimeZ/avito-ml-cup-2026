# Avito ML Cup 2026 — Решение команды GAZAVA

Решение команды **`GAZAVA`** (Глеб и Максим) для соревнования **Avito ML Cup 2026** (целевая метрика — `vm.ndcg30`, NDCG@30 по лентам).

Решение объединяет две независимые модельные линии разработки в единую систему через формулу раздельной внутриленточной нормировки `P2a_sep`:
- **Half A (нейросетевой ранкер):** ансамбль трансформеров `arch=hz` и рекуррентных энкодеров `BiGRU` ([`final/gazava_final/nn_rank_w5_final.py`](final/gazava_final/nn_rank_w5_final.py), исходная версия — `nn_rank.py`) с внутрикатегорийным контекстом (`--cat-ctx`, `--cat-local`), отдельной головой псевдо-лент истории (`--pseudo-head --aux-hist --hist-k 3`), TabR-поиском ближайших соперников (`--rival-ret 8`), широкими сетями (`d=384`), `warm-start` до 11–12 эпох и `0-KD` декорреляцией.
- **Half B (бустинг, стек и холодный маршрут):** ансамбль `Efresh_S989` ([`pipeline_b/README.md`](pipeline_b/README.md)) с выделенным маршрутом для свежих холодных лент и калиброванной поправкой канала `g_dose = 0.89`.

> **Подробное техническое описание финального решения, разбор подтверждённых прорывов и отрицательных экспериментов, а также полная инструкция воспроизведения:** [`final/SOLUTION_GAZAVA.md`](final/SOLUTION_GAZAVA.md).

---

## Финальная прогрессия на Public Leaderboard (`vm.ndcg30`)

| Этап | Состав | `w_A` / `beta` / `g_dose` | Public `vm.ndcg30` | Манифест / скрипт |
|---|---|---:|---:|---|
| Объединение 04.12 | `0.5·WZP(Efresh_S989) + 0.5·WZP(eq_kd7)` | `0.50 / — / 0.00` | `0.400750` | [`final/build_final.py`](final/build_final.py) |
| `M_QWIN` (06.12) | `Efresh_S989` + `eq_kd7` + `0.89·g·sel` | `0.50 / — / 0.89` | `0.401191` | Базовый эталон `self-check` |
| Слот 1 (`S1`) | Первая проба нового поколения моделей | `0.50 / — / 0.89` | `0.401651` | — |
| Слот 2 (`S2`) | `TIERED9_lastBG` (7 SA + 2 BiGRU `last.pt`, без `kd7`) | `0.65 / 0.20 / 0.89` | `0.402707` | [`manifest_s2_tiered9_w65.json`](final/gazava_final/manifests/manifest_s2_tiered9_w65.json) |
| Слот 3 (`S3`) | `14M_GEN2` (+4× WS 11 эп. + `s170 d=384`, `0% TTH`) | `0.65 / 0.20 / 0.89` | **`0.402780`** | [`manifest_s3_14m_gen2_w65.json`](final/gazava_final/manifests/manifest_s3_14m_gen2_w65.json) |
| Слот 4 (`S4v2`) | `12EP_S203W_S181` (16 моделей, тест `TTH 20.1%`) | `0.65 / 0.22 / 0.89` | `0.402758` | [`manifest_s4v2_12ep_w65.json`](final/gazava_final/manifests/manifest_s4v2_12ep_w65.json) |
| Слот 5 (`S5v2`) | `W7F_S198WF` (13 чистых моделей, `0% TTH`, `s198wf d=384` + `0-KD s201w`) | `0.73 / 0.20 / 0.89` | `0.402192` | [`manifest_s5v2_w7f_s198wf_w73.json`](final/gazava_final/manifests/manifest_s5v2_w7f_s198wf_w73.json) |

> **Лучший результат команды `GAZAVA` на Public Leaderboard:** **`0.402780`** (Слот 3, `14M_GEN2`, `w_A=0.65, β=0.20, g=0.89, 0% TTH`; `+1.589 e-3` к `M_QWIN 0.401191` и `+2.030 e-3` к базовому объединению `0.400750`). Второй результат — Слот 4 (`S4v2`, `0.402758`, `w_A=0.65`). Подробный разбор сдвига `w_A=0.73` в Слоте 5 (влияние `val`-дообученных членов `K1` в `Efresh_S989` на `test`) приведён в [`final/SOLUTION_GAZAVA.md`](final/SOLUTION_GAZAVA.md).

### Воспроизводимый финал (`final/gazava_final/`)

| Файл | Назначение |
|---|---|
| [`final/SOLUTION_GAZAVA.md`](final/SOLUTION_GAZAVA.md) | Полный технический отчёт решения команды `GAZAVA` и пошаговая инструкция запуска |
| [`final/gazava_final/nn_rank_w5_final.py`](final/gazava_final/nn_rank_w5_final.py) | Финальный код обучения и инференса Half A (`--cat-ctx`, `--cat-local`, `--pseudo-head`, `--rival-ret`, `--ret-quota`, `--hist-bigru`, `--init-from`) |
| [`final/gazava_final/exact_predict_gpu.py`](final/gazava_final/exact_predict_gpu.py) | Сертифицированный строгий FP32 GPU-инференс для валидационных окон `day` и `v96` |
| [`final/gazava_final/build_slot_mix_v3.py`](final/gazava_final/build_slot_mix_v3.py) | Манифестный сборщик смеси `P2a_sep` + `M_QWIN (0.89)` с self-check и развязкой float32-ничьих |
| [`final/gazava_final/check_final.py`](final/gazava_final/check_final.py) | Финальная проверка схемы, ключей, конечности, ничьих и сравнение с эталоном |
| [`final/gazava_final/manifests/`](final/gazava_final/manifests/) | JSON-манифесты сборок `S2`, `S3`, `S4v2` и запасной финальной сборки `S5` |

---

## История первого объединения (04.12.2026) и базовые артефакты

4 декабря 2026 года команда объединила предсказания `eq_kd7` (равный z-бленд 7 учеников нейросетевой линии) и `Efresh_S989` (смесь [конвейера B](pipeline_b/README.md) с отдельным маршрутом для свежих холодных лент) с равными весами после нормировки WZP внутри каждой ленты. **Отправленный файл смеси 50/50 (`submission_mix_theirs_kd7_w50.parquet`) получил `0.40075` на ODS AI (Public)** и использовал уникальные ранги внутри ленты. Ниже перечислены базовые артефакты и инструменты пересборки первого этапа:

| Артефакт | Состав |
|---|---|
| `eq_kd7` | Равная смесь семи учеников базовой нейросетевой линии |
| `Efresh_S989` | Смесь конвейера B с отдельным маршрутом для свежих холодных лент |
| `mix_ab_w50` | `50% WZP(Efresh_S989) + 50% WZP(eq_kd7)` |
| `mix_ab_w70` | `70% WZP(Efresh_S989) + 30% WZP(eq_kd7)` |

- [Метрики на локальной выборке val](LOCAL_VALIDATION.md), [история гипотез](HYPOTHESIS_HISTORY.md), [хроника экспериментов](CHRONICLE.md) и [каталог запусков](RUN_CATALOG.md).
- [Сборка базовой смеси 04.12](final/build_final.py) и [проверка пересборки](final/check_rebuild.py). Проверка сверяет значения, а при совпадающем окружении сверяет и байты Parquet. Предсказания хранятся вне Git, контрольные суммы записаны в [манифесте](pipeline_b/manifest.json).
- [Конвейер B](pipeline_b/README.md), [каталог запусков B](pipeline_b/RUN_CATALOG_B.md) и [история гипотез B](pipeline_b/HYPOTHESIS_HISTORY_B.md).

---

## Быстрый старт и базовые скрипты репозитория

```powershell
python3.10 -m pip install numpy pyarrow lightgbm catboost pandas polars scipy
.\run_v5.bat > run_v5_console.log 2>&1
Get-Content run_v5_console.log -Wait -Tail 20     # в другом окне: следить за ходом
```

| Скрипт | Что делает |
|---|---|
| `02_features.py` | основные признаки (~80) |
| `02b_extra.py` | доп. признаки (~55): статистики train с поправкой на позицию, история по источнику, PCA |
| `03_train.py` | `train` (на train), `additive` (поправка `r(x)+b(pos)`), `cv` (фолды на val; `--with-train` — смешанный; `--algo catboost`) |
| `04_blend.py` | бленд запусков с подбором весов по val |
| `05_distill.py` | дистилляция боевого ранкера: предсказание позиции как признак |
| `07_analyze.py` | NDCG по сегментам (длина ленты, история, день, есть ли в train) |
| `nn_rank.py` | базовая нейросеть (см. [`README_NN.md`](README_NN.md); финальная версия 08.12 — в [`final/gazava_final/nn_rank_w5_final.py`](final/gazava_final/nn_rank_w5_final.py)) |
| `PROTOCOL.md` | правила, чтобы модели всей команды можно было смешивать |
| `check_secrets.py` | санитарная проверка перед коммитом (отсутствие ключей, IP, почт и секретов) |
