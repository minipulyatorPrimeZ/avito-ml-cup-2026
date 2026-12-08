# Конвейер B — линия табличных моделей, стека и холодного маршрута

Данный конвейер команды `GAZAVA` отвечает за вторую модельно-независимую половину финального решения (`Efresh_S989`, `H3` и калиброванный канал `g`). В совместных сборках с нейросетевой половиной A (`final/gazava_final/`) эта линия используется во всех финальных сабмитах команды на ODS AI (см. [основной README](../README.md) и [технический отчёт](../final/SOLUTION_GAZAVA.md)).

| Локальный артефакт | Состав |
|---|---|
| `eq_kd7` | Равная z-смесь семи учеников конвейера A |
| `Efresh_S989` (`631008fb`) | S989 и маршрут H3 на свежих холодных лентах |
| `M_REPRO` (`a800449e`) | Локальный float32-экспорт смеси 50/50 |
| `H30` (`4eeee709`) | Локальный float32-экспорт смеси 70% B и 30% A |

## Уровень 1. Пересборка из предсказаний

Из корня пакета запустите PowerShell с Python 3.13. Сами рабочие окружения и все результаты размещайте на внешнем диске. Команды ниже предполагают два подготовленных интерпретатора `$pyB` и `$pyFinal`.

| Интерпретатор | Зависимости для побитной проверки |
|---|---|
| `$pyB` | NumPy 2.2.6, SciPy 1.16.3, PyArrow 22.0.0, Polars 2.1.0, psutil |
| `$pyFinal` | NumPy 2.2.6, SciPy 1.16.3, PyArrow 25.0.1, Polars 1.40.1, psutil |

```powershell
$py = "$env:USERPROFILE/.avito-venv/Scripts/python.exe"
$env:POLARS_MAX_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
# Необязательно: AVITO_DATA указывает на competition и включает проверку sample_submission.
& $py -B -I final/check_rebuild.py --python-b $pyB --python-final $pyFinal --strict --out ./rebuild
```

[Проверка](../final/check_rebuild.py) сначала сверяет SHA-256 11 входов из [манифеста](manifest.json), затем в отдельных процессах собирает Efresh_S989 и E_S989, eq_kd7 и обе смеси. `--strict` требует совпадения байтов всех пяти файлов. В `rebuild/check_rebuild.json` сохраняются SHA файла и SHA значений. Отдельные скрипты описывают аргументы через `--help`. Вне пакета задайте `AVITO_ART_B` (входы и эталоны), `AVITO_RUNS` (семь подкаталогов eq_kd7) и путь вывода.

WZP внутри ленты соответствует `experiments/ops/merge_0412/scripts/qlib.py`: половина обрезанного z-score (ddof=1, ±3), половина нормального квантиля порядкового ранга. При равных score порядок задаёт item_id. Финальные смеси считают в float64 и записывают float32 с разрешением ничьих на 1 ULP. Для Efresh действует исходная арифметика холодного маршрута. Все файлы имеют ключи `feed_id, item_id` и score.

## Уровень 2. Происхождение членов

- [Дерево](members/README.md) от Efresh_S989 до №8, S989, H3, канала g и холодного маршрута.
- [Каталог запусков](RUN_CATALOG_B.md) и [история гипотез](HYPOTHESIS_HISTORY_B.md).
- [Сборка TEST-экспортов №8, S989 и H3](build/build_member_blends.py) из сохранённых скоров. Для побитной записи нужен `$pyB`. Из корня пакета выполните `& $pyB -B -I pipeline_b/build/build_member_blends.py --out ./rebuild/member_blends`.
- Сверка реплея тройки из сохранённых выходов probe21: `& $py -B -I pipeline_b/members/triple/assemble_triple.py --folder ./artifacts_outside_git/probe21 --check`. Для этого шага нужен pandas.
- Маски `release/` и таблицы `probe21/` лежат в `artifacts_outside_git/`. Для исторических команд g146 и g разместите копии масок там, где их ожидает соответствующий раннер. Модели и сырые данные для обучения задаются по README семейств.

## Файлы вне git

`artifacts_outside_git/SHA256SUMS.txt` содержит пути относительно `artifacts_outside_git/`. У каждого parquet есть отдельный `.sha256`. Предсказания, маски и сохранённые скоры держатся в этой папке вне git. Версии сериализации, роль каждого входа и ожидаемые SHA выходов зафиксированы в `manifest.json`.
