# Конвейер B: как обучен каждый член итогового файла (уровень 2)

Итоговый файл конвейера B — **Efresh_S989**, sha256 `631008fbeaba2ab7ef3a47a817754df644825be0d2e2b0822fb358c87c0a2f79`.
Пересборка этого файла из предиктов членов (уровень 1) — `../build/`. Здесь — уровень 2: откуда взялся каждый предикт, вплоть до сырых данных.
Каталог известных команд обучения — `../RUN_CATALOG_B.md`; история гипотез — `../HYPOTHESIS_HISTORY_B.md`.

Обозначения: `z` — z-оценка внутри ленты (float64, ddof=1, std ≥ 1e-9); `basket(a,…) = z(mean z(·))`; `mix(m) = z(0.5·z(m_trainonly) + 0.5·z(m_outerft))`; `rec(a,b) = z((z(a)+z(b))/2)`;
`WZP(v) = 0.5·clip(z,−3,3) + 0.5·Φ⁻¹((r+0.5)/n)`, r — ординальный ранг с 0; `WZRP(v) = z(0.5·z(clip(z(v),−3,3)) + 0.5·z(Φ⁻¹(clip((r̄−0.5)/n, 1e-6, 1−1e-6))))`, r̄ — средний ранг с 1 (функция `hybrid_wzrp`).
EVAL — 10 791 последняя лента пользователя в val (LASTVAL без ES), ES — 3 607 лент (по ним подбирались веса). Источники кода смесей — пути внутри архива `avito_handoff.zip`.

## 1. Дерево

```
Efresh_S989 631008fb
│  ленты, где доля «свежих холодных» кандидатов ≥ 0.5: 0.6·WZP(S989) + 0.4·M;  остальные: WZP(S989)
│  свежий холодный = cand_tr == 0 (не показан в train) и не встречался в val/test в строго более ранний день
│  код: code/fedos/packages/g153_colab_worker/scripts/e_fresh_build.py (уровень 1 — ../build/)
├── S989 4aeadd35 = 0.84·WZRP(№8) + 0.16·WZRP(s989_tr)
│   │  вес 0.16 — лучший из 48 конфигов по EVAL (пик по ES — 0.12); EVAL к №8 +0.170e-3 [−0.022; +0.358]
│   │  код: code/bank/eval_me16dedup_s989.py (hybrid_wzrp, сетка WZRP_GRID; №8 там же пересобирается побитно)
│   ├── №8 2831d51d (EVAL 0.405377)
│   │   │  №8 = z((1−w_f)·c6_nog + w_f·MF75) + 0.8·g_Z,  w_f = min(доля холодных в ленте / 0.5, 1)
│   │   │  c6_nog = z(0.5·z(nog) + 0.5·z(0.8·c6_h + 0.2·z(s981v2_out)))
│   │   │  MF75   = z(0.75·z(0.6·core4 + 0.4·z(s981v2_out)) + 0.20·z(g146_k1s7) + 0.05·z(tab_gen2_hist))
│   │   │  экспорт: уникальные ранги, тай-брейк f1 по убыванию, затем item_id
│   │   ├── nog = тройка − 0.8·g_Z;  тройка = rec(TAB23, rec(TAB53n, TAB29)) + 0.8·g_Z + 0.1·z(R4)   → семейства triple/, g_channel/
│   │   ├── c6_h = z(0.5·L6 + 0.5·R6)                                                           → семейство hvz/
│   │   │     L6 = basket[mix(ds70), mix(ds71), mix(ds72), mix(ds73), s973_out, nof13, mix(v2 s990)]
│   │   │     R6 = basket[s981_out (student-full s981), mix(pl80), mix(pl81), mix(ds4s)]
│   │   ├── core4 = basket[mix(pl81), mix(pl80), mix(ds4s), mix(s991 sc)]                         → hvz/
│   │   ├── s981v2_out = outer-FT ученика v2sc-plds8 s981 (вливание №8, веса 0.2/0.4 — сетка ES)   → hvz/
│   │   ├── g146_k1s7, g146 e12ema (учитель g146-KD)                                            → g146_t56arch/
│   │   ├── tab_gen2_hist_v100_s42                                                              → tab_gen2/
│   │   └── доля холодных: item_cand.parquet (cand_tr)                                          → cold_mask/
│   └── s989_tr = trainonly ученика v2sc-plds8-me16dedup s989                                    → hvz/
└── M = H3_D7w100 e7f394c0 = среднее WZP 9 train-only моделей (равные веса, без val-слоя; M соло EVAL 0.39975, ES 0.40575)
      код: code/bank/h3_build.py (H3D=1), состав и sha — code/bank/h3_build_D.json
      et510 s991 · popmask48 s985 · popmask48 f1d30 s986 · DeltaNet-TWIN v2 s996 · PairFormer v3 s997 ·
      PF+DN v3 s998 · DeltaNet twin-world s992 · g146-KD s981                                    → hvz/
      TAB gen2 v4 s42                                                                           → tab_gen2/
```

Веса и пороги смесей: №7/№8 — `0.75/0.20/0.05`, `cap50`, `0.2/0.4` — сетка на ES; S989 `a = 0.16` — по EVAL (риск оптимизма отбора отмечен в журнале); маршрут `W = 0.4, THR = 0.5` — правило записано до чисел (проба E 24.11).

## 2. Листья: что берётся, как обучено

Колонка «val» — использовались ли метки val при обучении члена: `—` — нет (train-only; val только для отчёта в логе); `outer-FT` — дообучение 5 фолдов по пользователям × 3 сида на лентах val **вне** EVAL (3 615 лент; пользователи EVAL исключены целиком), предикт val — OOF; `K1` — дообучение на val-фолдах (подробности в семействе).
Все hvz-члены видят признаки hivaze (счётчики, co-visitation, энкодер), посчитанные по train+val+test без меток — в том числе по более поздним снимкам (оговорка `g148_hvz_blend/README`).

### 2.1 hvz (подробно — `hvz/README.md`, команды — `../RUN_CATALOG_B.md` §2)

| роль | задание (Colab) | берётся | вид / учитель | сид | железо | время задания | EVAL (берётся) | sha8 val / test | val |
|---|---|---|---|---|---|---|---|---|---|
| L6 | `ft-outer-dualstream-s970` (база `base-full-dualstream-s970`) | mix | DualStream w128, база (без KD) | 970 | RTX PRO 6000 | 87.3 + 2.5 мин | 0.39713 | tr 922d67da/35df4ee9; out 93fafdbb/d9e91da8 | outer-FT |
| L6 | `ft-outer-dualstream-s971` | mix | то же | 971 | A100 80GB | 154.9 + 5.4 | 0.39689 | tr 5858b3d6/a3d430d9; out 08467b3f/2cea1587 | outer-FT |
| L6 | `ft-outer-dualstream-s972` | mix | то же | 972 | RTX PRO 6000 | 87.2 + 2.4 | 0.39632 | tr a7d7838b/a4a5e979; out e86f17d5/43645706 | outer-FT |
| L6 | `ft-outer-dualstream-s973` | mix | то же | 973 | RTX PRO 6000 | 87.6 + 2.4 | 0.39666 | tr 52143f2e/52f6e5a4; out 1d545901/2e26ed7c | outer-FT |
| L6 | `ft-outer-full-s973` (база `base-full-s973`) | outerft | full w128 (их `teacher_hard_label.toml`) | 973 | RTX PRO 6000 | 64.8 + 2.2 | 0.39692 | 4faa2419/3665063b | outer-FT |
| L6 | `base-nof13-s955` | trainonly | hl w128 без входов f1–f3 (28→27 входов) | 955 | RTX PRO 6000 | 64.4 | 0.39300 | c6ac97d4/b2434153 | — |
| L6 | `ft-outer-ds-v2-ovn-s990` | mix | DualStream v2 OvN w128 | 990 | RTX PRO 6000 | 89.8 + 2.4 | 0.39662 | tr bb751d44/2e96e8b5; out 726608b2/4bdaabb7 | outer-FT |
| R6 | `ft-outer-s981` (ученик `student-full-s981`) | outerft | ученик full w192, учитель mean8 (full4 + hl4) | 981 | RTX PRO 6000 / A100 | 79.0 + 6.6 | 0.39755 | 8d3c5e7c/bac550ac | outer-FT |
| R6, core4 | `ft-outer-student-ds-plds-s980` | mix | ученик DualStream w192, учитель plds (plfull-2 + dualstream-4) | 980 | RTX PRO 6000 | 105.1 + 2.6 | 0.39918 | tr d9698733/1ae0f88d; out bfc02f50/47ec20ad | outer-FT |
| R6, core4 | `ft-outer-student-ds-plds-s981` | mix | то же | 981 | RTX PRO 6000 | 104.9 + 2.6 | 0.40011 | tr 8e4067b9/c310cdd2; out c78cd779/896a68ae | outer-FT |
| R6, core4 | `ft-outer-student-ds-ds4-s980` | mix | ученик DualStream w192, учитель dualstream-4 | 980 | A100 80GB | 167.5 + 5.3 | 0.39965 | tr 740445f9/76ddb54c; out 0bc24792/6c9719c7 | outer-FT |
| core4 | `ft-outer-ds-v2-ovn-softclone-s991` | mix | база DualStream v2 OvN + SoftClone 0.25 w128 | 991 | A100 80GB | 160.5 + 5.4 | 0.39779 | tr a9f4dddf/8f6cb320; out 2b0c4bb3/ffaaf241 | outer-FT |
| №8: s981v2_out | `ft-outer-student-ds-v2sc-plds8-s981` | outerft | ученик DualStream w192 v2 OvN + SoftClone, учитель plds8 (8 моделей) | 981 | RTX PRO 6000 | 109.2 + 2.9 | 0.40063 | d75303cf/5c1e0a7f | outer-FT |
| S989 | `student-ds-v2sc-plds8-me16dedup-s989` | trainonly | то же + Multi-Event Retrieval(16) + dedup_dense_full | 989 | RTX PRO 6000 | 109.7 | 0.39900 | b5d7d931/9a40c448 | — |
| M | `base-w192-sc025-et510-s991` | trainonly | база w192 HeavyTail + SoftClone 0.25, корпус et510 | 991 | RTX PRO 6000 | 121.5 | 0.39451 | 3e8d8a66/0faf3910 | — |
| M | `student-ds-v2sc-plds8-popmask48-s985` | trainonly | ученик v2sc-plds8 + popmask48 | 985 | RTX PRO 6000 | 107.6 | 0.39912 | b032b6c1/a3efc2f3 | — |
| M | `student-ds-v2sc-plds8-popmask48-f1d30-s986` | trainonly | то же, вариант f1d30 | 986 | RTX PRO 6000 | 108.4 | 0.39801 | 94371b24/66cd1118 | — |
| M | `student-ds-v2sc-plds8-deltanet-twin-v2-s996` | trainonly | ученик v2sc-plds8 + DeltaNet-TWIN v2 | 996 | RTX PRO 6000 | 175.2 | 0.39854 | 1f65b3ea/49446a4f | — |
| M | `student-pairformer-v3-k48-v2-s997` | trainonly | ученик v2sc-plds8 + PairFormer v3 k48 | 997 | RTX PRO 6000 | 132.0 | 0.39798 | 47af8eee/0d81d7a0 | — |
| M | `base-pairformer-v3-deltanet-v3-s998` | trainonly | база PF v3 + DeltaNet v3 | 998 | RTX PRO 6000 | 160.4 | 0.39315 | 5d154f00/4ab00439 | — |
| M | `base-ds-v2sc-deltanet-twin-world-s992` | trainonly | база v2sc + DeltaNet twin-world | 992 | RTX PRO 6000 | 156.9 | 0.39336 | 80ff18ff/c0231be1 | — |
| M | `student-ds-plds-g146-s981` | trainonly | ученик DualStream w192, учитель plds + канал g146 (w 0.4) | 981 | RTX PRO 6000 | 105.3 | 0.39863 | ae3e6c62/01d34142 | — (учитель содержит g146, см. 2.3) |

«Время задания» — `used_minutes` всего задания Colab (база/ученик + FT), чистое обучение — `train_minutes` в `hvz/jobs_b.json`. Даты: энкодер и базы full/hl — 21–22.11, DualStream/plds/ds4 — 22.11, v2sc-plds8 s981 — 23.11, me16dedup и члены M — 23–24.11.

Промежуточные звенья hvz (все — Colab, `hvz/jobs_b.json`):
- энкодер `enc-full-asm` (7 шардов `enc-full-*` + сборка, 21–22.11, RTX PRO 6000): 10 моделей hivaze на корпусе train+val+test историй (all / no_test / 3 окна train-дней × id64 / id128_bias) → 6 входов `pre2_*` и 11 `pre_*`;
- базы-учителя: hl s955–s958 (`teacher_hard_label_noenc`, 28 входов), full s970–s973 (34 входа), pl_full s970/s971 (27 входов), DualStream s970–s973, v2-SoftClone s991/s992 — все w128, 10 эпох (98 370 шагов), holdout 30 000 train-лент выбирает веса, только клики, Muon + AdamW, cooldown 20%;
- дампы train-скоров: `dump-hl4`, `dump-full4`, `dump-plfull-2`, `dump-dualstream-4`, `dump-v2-ovn-softclone-2`; учителя: `teacher-mean8` (full4 + hl4), plds (plfull-2 + dualstream-4, считается внутри задания ученика), plds8 (+ v2-ovn-softclone-2), `teacher-plds-g146-w40` (plds + внешний канал g146 e12ema, вес 0.4, масштаб — std учителя в ленте).

### 2.2 Тройка и канал g

| Член | Вход в №8 | Происхождение |
|---|---|---|
| TAB53n, TAB23, TAB29 | Рекурсивное среднее внутри `nog` | PRE с учителем v3 и EMA e12. Далее K1s7, у TAB23 также K1s3. Исходные корзины и два контрольных сплита — в probe21. [Команды и границы паритета](triple/README.md). |
| R4 | `0.1·z(R4_raw)` в тройке | LightGBM LambdaRank, пять сидов, исходные скоры из probe21. `gleb/hyp/2026-11-20_director43_r4_p43b_eval.md:7–12`. |
| g | Сырой `0.8·g_Z` добавляется в №8; из тройки он вычитается перед тёплой веткой | Две бинарные модели LightGBM на train. Разность логитов full−control обнуляется за пределами покрытия. [Рецепт и восстановленный код](g_channel/README.md). |

### 2.3 g146, tab_gen2 и холодная маска

| Звено | Участие | Эталон val / test |
|---|---|---|
| [g146 K1s7](g146_t56arch/README.md) | 20% холодной ветки MF75; PRE s53, затем K1s7 | `95f8b98f` / `8f7395cf` |
| [g146 train512](g146_t56arch/README.md) | Train-скоры g146 EMA образуют 40%-й внешний канал учителя plds-g146. Его ученик s981 — один из девяти H3. | train `7ff568e9` |
| [tab_gen2_hist_v100 s42](tab_gen2/README.md) | 5% MF75, обучался на 99 из 512 шардов, train-only | `a5fba2fd` / `22a62e15` |
| [tab_gen2_v4 s42](tab_gen2/README.md) | Один из девяти H3, один полный проход train | `3d13c01b` / `e1072a3e` |
| [Холодная маска](cold_mask/README.md) | `cand_tr == 0` для №8; дополнительно первое появление по дням для Efresh | `base_val` `6f6390f8` / `base_test` `a75eddaa` |

## 3. От сырых данных

1. Исходные шарды TRAIN/VAL/TEST и эмбеддинги задаются через `AVITO_DATA`. Из них строятся таблица `item_cand`, релизные маски для контроля, flat-данные и признаки hivaze. Команды привязаны к README семейств. В пакете лежат исходные релизные маски и таблицы probe21 с SHA-256.
2. Обучение PRE и учителей идёт на train. K1 и outer-FT используют VAL по отдельным контрактам. У hvz outer-FT запрещены пользователи EVAL. У K1 соответствующие ограничения и трансдуктивные признаки описаны в README семейств.
3. Сырые предсказания состыковываются по `(feed_id, item_id)`. Скрипт [build_member_blends.py](../build/build_member_blends.py) использует формулы №8 и S989 из `code/bank/eval_me16dedup_s989.py` и порядок H3 из `code/bank/h3_build_D.json` архива handoff. Для S989 берётся скор №8 **до** экспорта рангами. Предсказания VAL и TEST хранятся по своим ключам.
4. Финальная сборка использует готовые S989 и H3. Правило Efresh: при `fresh50` — `0.6·WZP(S989) + 0.4·H3`, иначе `WZP(S989)`.

## 4. Границы восстановления

- Проверены локальные сборки из сохранённых предсказаний. Для обучения от сырых данных часть исторических зависимостей требуется отдельно: входы учителя v3, полная сборка штатной TAB-таблицы, v1-кэш K1, точная обвязка исторического K1 и исходный пакет R4. У адаптации TAB K1 фолд 0 не прошёл прежний допуск. Подробности и источники приведены в README каждого семейства.
- Канал g восстановлен из журналов и воспроизводится в сборке через исходный `g_Z` из probe21. Контроль нового обучения LightGBM отсутствует.
- Для локального float32-экспорта M_REPRO подтверждается отдельный SHA, указанный в [манифесте](../manifest.json).
