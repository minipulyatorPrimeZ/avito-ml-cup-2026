# Каталог обучений конвейера B — проверенные рецепты и команды

Собрано из заданий очереди конвейера B (`code/colab_queue_done/*.json` архива handoff; очищенная выжимка — [`members/hvz/jobs_b.json`](members/hvz/jobs_b.json)), карточек журнала и кода семейств в [`members/`](members/README.md).
В каталоге — только члены итогового файла Efresh_S989 (`631008fb`) и звенья, без которых их не получить. Дерево происхождения и роли — [`members/README.md`](members/README.md).
`$DATA` (`AVITO_DATA`) — распакованный competition.zip; `$HV` (`AVITO_HIVAZE`) — клон hivaze на `aeb69b77` с uv-окружением, `$PY` — его python; `$W` (`AVITO_WORK`) — рабочий корень hivaze; `$R` (`AVITO_RUNS`) — выходы заданий; `$B` = `pipeline_b/members/hvz/scripts`.
val — EVAL (10 791 последняя лента пользователя в val, без 3 607 лент ES) из отчёта выгрузки задания; «—» — числа нет.
Обучение на GPU побитно не воспроизводится: новый член сравнивать с эталоном по NDCG и Spearman, эталонные sha256 выгрузок — в таблицах и `jobs_b.json`.

## 1. Члены итогового файла (сводка)

### 1.1 hvz (Colab-очередь)

| роль в смеси | запуск (задание) | что берётся | EVAL trainonly | EVAL outerft | EVAL mix | sha8 val / test (берётся) |
|---|---|---|---|---|---|---|
| №8 L: mix(ds70) | `ft-outer-dualstream-s970` | trainonly+outerft | 0.39657 | 0.39787 | 0.39713 | trainonly: 922d67da / 35df4ee9; outerft: 93fafdbb / d9e91da8 |
| №8 L: mix(ds71) | `ft-outer-dualstream-s971` | trainonly+outerft | 0.39696 | 0.39710 | 0.39689 | trainonly: 5858b3d6 / a3d430d9; outerft: 08467b3f / 2cea1587 |
| №8 L: mix(ds72) | `ft-outer-dualstream-s972` | trainonly+outerft | 0.39531 | 0.39671 | 0.39632 | trainonly: a7d7838b / a4a5e979; outerft: e86f17d5 / 43645706 |
| №8 L: mix(ds73) | `ft-outer-dualstream-s973` | trainonly+outerft | 0.39534 | 0.39751 | 0.39666 | trainonly: 52143f2e / 52f6e5a4; outerft: 1d545901 / 2e26ed7c |
| №8 L: s973_out | `ft-outer-full-s973` | outerft | 0.39605 | 0.39692 | 0.39673 | outerft: 4faa2419 / 3665063b |
| №8 L: nof13 | `base-nof13-s955` | trainonly | 0.39300 | — | — | trainonly: c6ac97d4 / b2434153 |
| №8 L: mix(v2 s990) | `ft-outer-ds-v2-ovn-s990` | trainonly+outerft | 0.39581 | 0.39671 | 0.39662 | trainonly: bb751d44 / 2e96e8b5; outerft: 726608b2 / 4bdaabb7 |
| №8 R: s981_out (full s981) | `ft-outer-s981` | outerft | 0.39677 | 0.39755 | 0.39699 | outerft: 8d3c5e7c / bac550ac |
| №8 R+core4: mix(pl80) | `ft-outer-student-ds-plds-s980` | trainonly+outerft | 0.39882 | 0.39882 | 0.39918 | trainonly: d9698733 / 1ae0f88d; outerft: bfc02f50 / 47ec20ad |
| №8 R+core4: mix(pl81) | `ft-outer-student-ds-plds-s981` | trainonly+outerft | 0.40022 | 0.39990 | 0.40011 | trainonly: 8e4067b9 / c310cdd2; outerft: c78cd779 / 896a68ae |
| №8 R+core4: mix(ds4s) | `ft-outer-student-ds-ds4-s980` | trainonly+outerft | 0.39973 | 0.39917 | 0.39965 | trainonly: 740445f9 / 76ddb54c; outerft: 0bc24792 / 6c9719c7 |
| №8 core4: mix(s991 sc) | `ft-outer-ds-v2-ovn-softclone-s991` | trainonly+outerft | 0.39737 | 0.39770 | 0.39779 | trainonly: a9f4dddf / 8f6cb320; outerft: 2b0c4bb3 / ffaaf241 |
| №8 inject: v2sc-plds8 s981 | `ft-outer-student-ds-v2sc-plds8-s981` | outerft | 0.40006 | 0.40063 | 0.40035 | outerft: d75303cf / 5c1e0a7f |
| S989: me16dedup s989 | `student-ds-v2sc-plds8-me16dedup-s989` | trainonly | 0.39900 | — | — | trainonly: b5d7d931 / 9a40c448 |
| H3 M: et510 s991 | `base-w192-sc025-et510-s991` | trainonly | 0.39451 | — | — | trainonly: 3e8d8a66 / 0faf3910 |
| H3 M: popmask48 s985 | `student-ds-v2sc-plds8-popmask48-s985` | trainonly | 0.39912 | — | — | trainonly: b032b6c1 / a3efc2f3 |
| H3 M: popmask48 f1d30 s986 | `student-ds-v2sc-plds8-popmask48-f1d30-s986` | trainonly | 0.39801 | — | — | trainonly: 94371b24 / 66cd1118 |
| H3 M: DeltaNet-TWIN v2 s996 | `student-ds-v2sc-plds8-deltanet-twin-v2-s996` | trainonly | 0.39854 | — | — | trainonly: 1f65b3ea / 49446a4f |
| H3 M: PairFormer v3 k48 s997 | `student-pairformer-v3-k48-v2-s997` | trainonly | 0.39798 | — | — | trainonly: 47af8eee / 0d81d7a0 |
| H3 M: PF+DN v3 s998 | `base-pairformer-v3-deltanet-v3-s998` | trainonly | 0.39315 | — | — | trainonly: 5d154f00 / 4ab00439 |
| H3 M: DeltaNet twin-world s992 | `base-ds-v2sc-deltanet-twin-world-s992` | trainonly | 0.39336 | — | — | trainonly: 80ff18ff / c0231be1 |
| H3 M: g146-KD s981 | `student-ds-plds-g146-s981` | trainonly | 0.39863 | — | — | trainonly: ae3e6c62 / 01d34142 |

`mix` = `z(0.5·z(trainonly) + 0.5·z(outerft))` в ленте; outer-FT — дообучение на лентах val вне EVAL (5 фолдов по пользователям × 3 сида).

### 1.2 Остальные семейства

| Роль | Запуск | Что берётся | EVAL | sha8 val / test |
|---|---|---|---:|---|
| №8 тёплая ветка | TAB53n, TAB23, TAB29 и R4 | Рекурсивная смесь трёх TAB-корзин, 0.1·z(R4) и сырой 0.8·g | 0.395968462 у тройки | probe21 `1c3ef12c` / `1174cd85` |
| №8 MF75 | g146 K1s7 | 20%, предобучение s53 e12 EMA + K1, FT seed 7 | — | `95f8b98f` / `8f7395cf` |
| №8 MF75 | tab_gen2_hist_v100_s42 | 5%, 99/512 train-шардов | — | `a5fba2fd` / `22a62e15` |
| Учитель H3 | g146 e12ema train512 | 40% внешнего канала plds-g146-w40 для ученика s981 | — | train `7ff568e9` |
| H3 M | tab_gen2_v4_s42 | 1/9, train-only | — | `3d13c01b` / `e1072a3e` |
| №8 и Efresh | `cand_tr`, `fresh50` | Счётчики и дни, без модели | — | `6f6390f8` / `a75eddaa` |

## 2. hvz: задания по порядку

Подготовка данных, overlay-клоны и переменные — [`members/hvz/README.md`](members/hvz/README.md). Ниже — каждое задание дерева: энкодер → базы → дампы → учителя → ученики → outer-FT. Смоук-задания очереди (`smoke-*`) опущены: на результат не влияют.

### 2.1 Наборы патчей

Каждое задание с патчами работало в своём overlay-клоне hivaze: `git apply` патчей слева направо поверх `aeb69b77`. Файлы и sha256 — [`members/hvz/patches/`](members/hvz/patches/SHA256SUMS.txt); sha совпадают с `overlay_patches` заданий.

- **OV1** = track2_3_4_unified → track2_dualstream_recipe — задания: base-full-dualstream-s970, base-full-dualstream-s971, base-full-dualstream-s972, base-full-dualstream-s973, dump-dualstream-4, ft-outer-dualstream-s970, ft-outer-dualstream-s971, ft-outer-dualstream-s972, ft-outer-dualstream-s973
- **OV2** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student — задания: ft-outer-student-ds-ds4-s980, ft-outer-student-ds-plds-s980, ft-outer-student-ds-plds-s981, student-ds-ds4-s980, student-ds-plds-g146-s981, student-ds-plds-s980, student-ds-plds-s981
- **OV3** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2 → w12_v2_recipe_enable — задания: base-full-ds-v2-ovn-s990, ft-outer-ds-v2-ovn-s990
- **OV4** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 — задания: base-full-ds-v2-ovn-softclone-s991, base-full-ds-v2-ovn-softclone-s992, dump-v2-ovn-softclone-2, ft-outer-ds-v2-ovn-softclone-s991, ft-outer-student-ds-v2sc-plds8-s981, student-ds-v2sc-plds8-s981
- **OV5** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → deltanet_twin_world_v1 → deltanet_twin_recipe_enable_v1 — задания: base-ds-v2sc-deltanet-twin-world-s992
- **OV6** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → deltanet_twin_world_v2 → deltanet_twin_student_v2_recipe_enable — задания: student-ds-v2sc-plds8-deltanet-twin-v2-s996
- **OV7** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → hybrid_deltanet_v3_pairformer_k48_v1 → hybrid_deltanet_v3_pairformer_k48_recipe_enable_v1 — задания: base-pairformer-v3-deltanet-v3-s998
- **OV8** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → me16_dedup_retrieval_v1 → me16_dedup_recipe_enable_v1 — задания: student-ds-v2sc-plds8-me16dedup-s989
- **OV9** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → pairformer_v3_k48_v2 → pairformer_v3_k48_student_v2_recipe_enable — задания: student-pairformer-v3-k48-v2-s997
- **OV10** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → popmask48_mixedfeed_v1 → popmask48_f1d30_recipe_enable_v1 — задания: student-ds-v2sc-plds8-popmask48-f1d30-s986
- **OV11** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → popmask48_mixedfeed_v1 → popmask48_recipe_enable_v1 — задания: student-ds-v2sc-plds8-popmask48-s985
- **OV12** = track2_3_4_unified → track2_dualstream_recipe → track2_peerslate_and_ds_student → hivaze_v2_precision_and_ovn → fast_peerslate_v2b → w12_v2_recipe_enable → hivaze_v2_softclone_f1 → w19_heavytail_c93_w384_stackC → w23_w192_sc025_corpus_et510_poplight_stackC — задания: base-w192-sc025-et510-s991

### 2.2 Задания

#### `enc-full-asm`
- тип `hvz_encoder_assemble` · железо RTX PRO 6000 Blackwell · 10.3 мин (всё задание) · 2026-11-21…2026-11-22 02:59 UTC · зависит от: enc-full-a128, enc-full-a64.w1x64, enc-full-nt128, enc-full-nt64.w2x64, enc-full-w1x128.w3x64, enc-full-w2x128, enc-full-w3x128
- шарды (выполнялись параллельно на картах ≥ 90 ГиБ): enc-full-w3x128, enc-full-a128, enc-full-nt128, enc-full-w2x128, enc-full-w1x128.w3x64, enc-full-nt64.w2x64, enc-full-a64.w1x64; ниже — то же на одной машине подряд
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY $B/hvz_encoder.py corpus --windows 1 2 3 --out-json $R/enc-full-asm/corpus.json --threads 8
$PY $B/hvz_encoder.py train-score all_id64 --out-json $R/enc-full-asm/all_id64.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score all_id128_bias --out-json $R/enc-full-asm/all_id128_bias.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score no_test_id64 --out-json $R/enc-full-asm/no_test_id64.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score no_test_id128_bias --out-json $R/enc-full-asm/no_test_id128_bias.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window1_id64 --out-json $R/enc-full-asm/window1_id64.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window1_id128_bias --out-json $R/enc-full-asm/window1_id128_bias.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window2_id64 --out-json $R/enc-full-asm/window2_id64.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window2_id128_bias --out-json $R/enc-full-asm/window2_id128_bias.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window3_id64 --out-json $R/enc-full-asm/window3_id64.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py train-score window3_id128_bias --out-json $R/enc-full-asm/window3_id128_bias.json --threads 8 --host-content off --host-id-adam auto
$PY $B/hvz_encoder.py features --out-json $R/enc-full-asm/features.json --threads 8
$PY $B/hvz_encoder.py check --out-json $R/enc-full-asm/check.json --threads 8
```

#### `base-ds-v2sc-deltanet-twin-world-s992`
- тип `hvz_base` · сид 992 · железо RTX PRO 6000 Blackwell · 156.9 мин (всё задание) · …2026-11-24 03:03 UTC · шагов 87500/98370 · патчи OV5 · EVAL: trainonly=0.39336 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV5; export AVITO_PATHS=$W/overlay/OV5/.g153_paths.toml PYTHONPATH=$W/overlay/OV5:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV5/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s992 --seed 992 --out-dir $R/base-ds-v2sc-deltanet-twin-world-s992 --drive-dir $R/base-ds-v2sc-deltanet-twin-world-s992/members/hvz_full_ds_w128_s992 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV5/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-ds-v2sc-deltanet-twin-world-s992/members --members hvz_full_ds_w128_s992 --ft-tag n2cpv3s3noenc --out-dir $R/base-ds-v2sc-deltanet-twin-world-s992/out --tmp-dir $W/tmp_export/base-ds-v2sc-deltanet-twin-world-s992
AVITO_PATHS=$W/overlay/OV5/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-ds-v2sc-deltanet-twin-world-s992/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-ds-v2-ovn-s990`
- тип `hvz_base` · сид 990 · железо RTX PRO 6000 Blackwell · 89.8 мин (всё задание) · 2026-11-22…2026-11-22 16:22 UTC · шагов 97500/98370 · патчи OV3 · EVAL: trainonly=0.39581 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV3; export AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml PYTHONPATH=$W/overlay/OV3:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV3/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s990 --seed 990 --out-dir $R/base-full-ds-v2-ovn-s990 --drive-dir $R/base-full-ds-v2-ovn-s990/members/hvz_full_ds_w128_s990 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-ds-v2-ovn-s990/members --members hvz_full_ds_w128_s990 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-ds-v2-ovn-s990/out --tmp-dir $W/tmp_export/base-full-ds-v2-ovn-s990
AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-ds-v2-ovn-s990/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-ds-v2-ovn-softclone-s991`
- тип `hvz_base` · сид 991 · железо A100 80GB · 160.5 мин (всё задание) · 2026-11-22…2026-11-22 19:03 UTC · шагов 98370/98370 · патчи OV4 · EVAL: trainonly=0.39737 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV4/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s991 --seed 991 --out-dir $R/base-full-ds-v2-ovn-softclone-s991 --drive-dir $R/base-full-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-ds-v2-ovn-softclone-s991/members --members hvz_full_ds_w128_s991 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-ds-v2-ovn-softclone-s991/out --tmp-dir $W/tmp_export/base-full-ds-v2-ovn-softclone-s991
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-ds-v2-ovn-softclone-s991/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-ds-v2-ovn-softclone-s992`
- тип `hvz_base` · сид 992 · железо RTX PRO 6000 Blackwell · 88.9 мин (всё задание) · 2026-11-22…2026-11-22 18:26 UTC · шагов 98370/98370 · патчи OV4 · EVAL: trainonly=0.39478 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV4/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s992 --seed 992 --out-dir $R/base-full-ds-v2-ovn-softclone-s992 --drive-dir $R/base-full-ds-v2-ovn-softclone-s992/members/hvz_full_ds_w128_s992 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-ds-v2-ovn-softclone-s992/members --members hvz_full_ds_w128_s992 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-ds-v2-ovn-softclone-s992/out --tmp-dir $W/tmp_export/base-full-ds-v2-ovn-softclone-s992
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-ds-v2-ovn-softclone-s992/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-dualstream-s970`
- тип `hvz_base` · сид 970 · железо RTX PRO 6000 Blackwell · 87.3 мин (всё задание) · …2026-11-22 10:22 UTC · шагов 97500/98370 · патчи OV1 · EVAL: trainonly=0.39657 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV1/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s970 --seed 970 --out-dir $R/base-full-dualstream-s970 --drive-dir $R/base-full-dualstream-s970/members/hvz_full_ds_w128_s970 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-dualstream-s970/members --members hvz_full_ds_w128_s970 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-dualstream-s970/out --tmp-dir $W/tmp_export/base-full-dualstream-s970
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-dualstream-s970/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-dualstream-s971`
- тип `hvz_base` · сид 971 · железо A100 80GB · 154.9 мин (всё задание) · 2026-11-22…2026-11-22 11:56 UTC · шагов 98370/98370 · патчи OV1 · EVAL: trainonly=0.39696 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV1/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s971 --seed 971 --out-dir $R/base-full-dualstream-s971 --drive-dir $R/base-full-dualstream-s971/members/hvz_full_ds_w128_s971 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-dualstream-s971/members --members hvz_full_ds_w128_s971 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-dualstream-s971/out --tmp-dir $W/tmp_export/base-full-dualstream-s971
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-dualstream-s971/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-dualstream-s972`
- тип `hvz_base` · сид 972 · железо RTX PRO 6000 Blackwell · 87.2 мин (всё задание) · 2026-11-22…2026-11-22 11:49 UTC · шагов 98370/98370 · патчи OV1 · EVAL: trainonly=0.39531 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV1/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s972 --seed 972 --out-dir $R/base-full-dualstream-s972 --drive-dir $R/base-full-dualstream-s972/members/hvz_full_ds_w128_s972 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-dualstream-s972/members --members hvz_full_ds_w128_s972 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-dualstream-s972/out --tmp-dir $W/tmp_export/base-full-dualstream-s972
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-dualstream-s972/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-dualstream-s973`
- тип `hvz_base` · сид 973 · железо RTX PRO 6000 Blackwell · 87.6 мин (всё задание) · …2026-11-22 13:46 UTC · шагов 97500/98370 · патчи OV1 · EVAL: trainonly=0.39534 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV1/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s973 --seed 973 --out-dir $R/base-full-dualstream-s973 --drive-dir $R/base-full-dualstream-s973/members/hvz_full_ds_w128_s973 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-full-dualstream-s973/members --members hvz_full_ds_w128_s973 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-dualstream-s973/out --tmp-dir $W/tmp_export/base-full-dualstream-s973
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-dualstream-s973/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-s970`
- тип `hvz_base` · сид 970 · железо RTX PRO 6000 Blackwell · 70.5 мин (всё задание) · 2026-11-21…2026-11-22 04:31 UTC · шагов 95000/98370 · EVAL: trainonly=0.39493 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label.toml --member hvz_full_w128_s970 --seed 970 --out-dir $R/base-full-s970 --drive-dir $R/base-full-s970/members/hvz_full_w128_s970 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-full-s970/members --members hvz_full_w128_s970 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-s970/out --tmp-dir $W/tmp_export/base-full-s970
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-s970/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-s971`
- тип `hvz_base` · сид 971 · железо RTX PRO 6000 Blackwell · 69.5 мин (всё задание) · 2026-11-21…2026-11-22 04:40 UTC · шагов 98370/98370 · EVAL: trainonly=0.39420 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label.toml --member hvz_full_w128_s971 --seed 971 --out-dir $R/base-full-s971 --drive-dir $R/base-full-s971/members/hvz_full_w128_s971 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-full-s971/members --members hvz_full_w128_s971 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-s971/out --tmp-dir $W/tmp_export/base-full-s971
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-s971/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-s972`
- тип `hvz_base` · сид 972 · железо RTX PRO 6000 Blackwell · 64.8 мин (всё задание) · 2026-11-21…2026-11-22 05:09 UTC · шагов 98370/98370 · EVAL: trainonly=0.39455 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label.toml --member hvz_full_w128_s972 --seed 972 --out-dir $R/base-full-s972 --drive-dir $R/base-full-s972/members/hvz_full_w128_s972 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-full-s972/members --members hvz_full_w128_s972 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-s972/out --tmp-dir $W/tmp_export/base-full-s972
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-s972/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-full-s973`
- тип `hvz_base` · сид 973 · железо RTX PRO 6000 Blackwell · 64.8 мин (всё задание) · 2026-11-21…2026-11-22 05:36 UTC · шагов 97500/98370 · EVAL: trainonly=0.39605 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label.toml --member hvz_full_w128_s973 --seed 973 --out-dir $R/base-full-s973 --drive-dir $R/base-full-s973/members/hvz_full_w128_s973 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-full-s973/members --members hvz_full_w128_s973 --ft-tag n2cpv3s3noenc --out-dir $R/base-full-s973/out --tmp-dir $W/tmp_export/base-full-s973
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-full-s973/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-hl-s955`
- тип `hvz_base` · сид 955 · железо RTX PRO 6000 Blackwell · 64.4 мин (всё задание) · 2026-11-21…2026-11-21 20:56 UTC · шагов 98370/98370 · EVAL: trainonly=0.39339
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/fedos/recipes/teacher_hard_label_noenc.toml --member hvz_noenc_w128_s955 --seed 955 --out-dir $R/base-hl-s955 --drive-dir $R/base-hl-s955/members/hvz_noenc_w128_s955 --ckpt-minutes 20 --progress-every 250
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-hl-s955/members --members hvz_noenc_w128_s955 --ft-tag n2cpv3s3noenc --out-dir $R/base-hl-s955/out --tmp-dir $W/tmp_export/base-hl-s955
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-hl-s955/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-nof13-s955`
- тип `hvz_base` · сид 955 · железо RTX PRO 6000 Blackwell · 64.4 мин (всё задание) · 2026-11-21…2026-11-22 06:35 UTC · шагов 97500/98370 · EVAL: trainonly=0.39300
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train_fmask.py --drop-f 1,2,3 --eval-feeds $B/eval_feeds_10791.txt -- $W/fedos/recipes/teacher_hard_label_nof13_noenc.toml --member hvz_nof13_noenc_w128_s955 --seed 955 --out-dir $R/base-nof13-s955 --drive-dir $R/base-nof13-s955/members/hvz_nof13_noenc_w128_s955 --ckpt-minutes 20 --progress-every 250
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base-nof13-s955/members --members hvz_nof13_noenc_w128_s955 --ft-tag n2cpv3s3noenc --out-dir $R/base-nof13-s955/out --tmp-dir $W/tmp_export/base-nof13-s955
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-nof13-s955/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-pairformer-v3-deltanet-v3-s998`
- тип `hvz_base` · сид 998 · железо RTX PRO 6000 Blackwell · 160.4 мин (всё задание) · …2026-11-24 05:47 UTC · шагов 98370/98370 · патчи OV7 · EVAL: trainonly=0.39315 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV7; export AVITO_PATHS=$W/overlay/OV7/.g153_paths.toml PYTHONPATH=$W/overlay/OV7:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV7/configs/recipes/teacher_hard_label_dualstream.toml --member hvz_full_ds_w128_s998 --seed 998 --out-dir $R/base-pairformer-v3-deltanet-v3-s998 --drive-dir $R/base-pairformer-v3-deltanet-v3-s998/members/hvz_full_ds_w128_s998 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV7/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-pairformer-v3-deltanet-v3-s998/members --members hvz_full_ds_w128_s998 --ft-tag n2cpv3s3noenc --out-dir $R/base-pairformer-v3-deltanet-v3-s998/out --tmp-dir $W/tmp_export/base-pairformer-v3-deltanet-v3-s998
AVITO_PATHS=$W/overlay/OV7/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-pairformer-v3-deltanet-v3-s998/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base-w192-sc025-et510-s991`
- тип `hvz_base` · сид 991 · железо RTX PRO 6000 Blackwell · 121.5 мин (всё задание) · …2026-11-23 10:29 UTC · шагов 87500/98370 · патчи OV12 · EVAL: trainonly=0.39451 · зависит от: enc-full-asm
```bash
cd $W/overlay/OV12; export AVITO_PATHS=$W/overlay/OV12/.g153_paths.toml PYTHONPATH=$W/overlay/OV12:$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV12/configs/recipes/teacher_hard_label_ds_w192_ht_sc025_et510.toml --member hvz_full_ds_w192_ht_sc025_et510_s991 --seed 991 --out-dir $R/base-w192-sc025-et510-s991 --drive-dir $R/base-w192-sc025-et510-s991/members/hvz_full_ds_w192_ht_sc025_et510_s991 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/overlay/OV12/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/base-w192-sc025-et510-s991/members --members hvz_full_ds_w192_ht_sc025_et510_s991 --ft-tag n2cpv3s3noenc --out-dir $R/base-w192-sc025-et510-s991/out --tmp-dir $W/tmp_export/base-w192-sc025-et510-s991
AVITO_PATHS=$W/overlay/OV12/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/base-w192-sc025-et510-s991/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base_hl_s956-1121t215744`
- тип `hvz_base` · сид 956 · железо A100 80GB · 144.1 мин (всё задание) · 2026-11-21…2026-11-21 23:51 UTC · шагов 98370/98370 · EVAL: trainonly=0.39323
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/fedos/recipes/teacher_hard_label_noenc.toml --member hvz_noenc_w128_s956 --seed 956 --out-dir $R/base_hl_s956-1121t215744 --drive-dir $R/base_hl_s956-1121t215744/members/hvz_noenc_w128_s956 --ckpt-minutes 20 --progress-every 250
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base_hl_s956-1121t215744/members --members hvz_noenc_w128_s956 --ft-tag n2cpv3s3noenc --out-dir $R/base_hl_s956-1121t215744/out --tmp-dir $W/tmp_export/base_hl_s956-1121t215744
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base_hl_s956-1121t215744/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base_hl_s957-1121t215755`
- тип `hvz_base` · сид 957 · железо RTX PRO 6000 Blackwell · 66.4 мин (всё задание) · 2026-11-21…2026-11-22 03:21 UTC · шагов 98370/98370 · EVAL: trainonly=0.39444
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/fedos/recipes/teacher_hard_label_noenc.toml --member hvz_noenc_w128_s957 --seed 957 --out-dir $R/base_hl_s957-1121t215755 --drive-dir $R/base_hl_s957-1121t215755/members/hvz_noenc_w128_s957 --ckpt-minutes 20 --progress-every 250
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base_hl_s957-1121t215755/members --members hvz_noenc_w128_s957 --ft-tag n2cpv3s3noenc --out-dir $R/base_hl_s957-1121t215755/out --tmp-dir $W/tmp_export/base_hl_s957-1121t215755
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base_hl_s957-1121t215755/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base_hl_s958-1121t215800`
- тип `hvz_base` · сид 958 · железо RTX PRO 6000 Blackwell · 64.9 мин (всё задание) · 2026-11-21…2026-11-22 04:04 UTC · шагов 97500/98370 · EVAL: trainonly=0.39231
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/fedos/recipes/teacher_hard_label_noenc.toml --member hvz_noenc_w128_s958 --seed 958 --out-dir $R/base_hl_s958-1121t215800 --drive-dir $R/base_hl_s958-1121t215800/members/hvz_noenc_w128_s958 --ckpt-minutes 20 --progress-every 250
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base_hl_s958-1121t215800/members --members hvz_noenc_w128_s958 --ft-tag n2cpv3s3noenc --out-dir $R/base_hl_s958-1121t215800/out --tmp-dir $W/tmp_export/base_hl_s958-1121t215800
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base_hl_s958-1121t215800/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base_pl_full-s970`
- тип `hvz_base` · сид 970 · железо A100 80GB · 130.1 мин (всё задание) · 2026-11-22…2026-11-22 09:16 UTC · шагов 87500/98370 · EVAL: trainonly=0.39418 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label_popularity_light.toml --member hvz_poplight_full_w128_s970 --seed 970 --out-dir $R/base_pl_full-s970 --drive-dir $R/base_pl_full-s970/members/hvz_poplight_full_w128_s970 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base_pl_full-s970/members --members hvz_poplight_full_w128_s970 --ft-tag n2cpv3s3noenc --out-dir $R/base_pl_full-s970/out --tmp-dir $W/tmp_export/base_pl_full-s970
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base_pl_full-s970/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `base_pl_full-s971`
- тип `hvz_base` · сид 971 · железо RTX PRO 6000 Blackwell · 64.3 мин (всё задание) · 2026-11-22…2026-11-22 09:21 UTC · шагов 97500/98370 · EVAL: trainonly=0.39577 · зависит от: enc-full-asm
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
$PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/teacher_hard_label_popularity_light.toml --member hvz_poplight_full_w128_s971 --seed 971 --out-dir $R/base_pl_full-s971 --drive-dir $R/base_pl_full-s971/members/hvz_poplight_full_w128_s971 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/base_pl_full-s971/members --members hvz_poplight_full_w128_s971 --ft-tag n2cpv3s3noenc --out-dir $R/base_pl_full-s971/out --tmp-dir $W/tmp_export/base_pl_full-s971
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/base_pl_full-s971/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `dump-dualstream-4`
- тип `hvz_dump_train` · железо RTX PRO 6000 Blackwell · 15.4 мин (всё задание) · …2026-11-22 14:02 UTC · патчи OV1 · зависит от: base-full-dualstream-s970, base-full-dualstream-s971, base-full-dualstream-s972, base-full-dualstream-s973
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1
$PY $W/overlay/OV1/scripts/05_build_teacher.py dump $R/base-full-dualstream-s970/members/hvz_full_ds_w128_s970/checkpoints/hvz_full_ds_w128_s970.pt $R/base-full-dualstream-s971/members/hvz_full_ds_w128_s971/checkpoints/hvz_full_ds_w128_s971.pt $R/base-full-dualstream-s972/members/hvz_full_ds_w128_s972/checkpoints/hvz_full_ds_w128_s972.pt $R/base-full-dualstream-s973/members/hvz_full_ds_w128_s973/checkpoints/hvz_full_ds_w128_s973.pt --out-file $R/dump-dualstream-4/teacher_dump-dualstream-4.npy
```

#### `dump-full4`
- тип `hvz_dump_train` · железо RTX PRO 6000 Blackwell · 10.9 мин (всё задание) · 2026-11-21…2026-11-22 05:47 UTC · зависит от: base-full-s970, base-full-s971, base-full-s972, base-full-s973
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=
$PY $HV/scripts/05_build_teacher.py dump $R/base-full-s970/members/hvz_full_w128_s970/checkpoints/hvz_full_w128_s970.pt $R/base-full-s971/members/hvz_full_w128_s971/checkpoints/hvz_full_w128_s971.pt $R/base-full-s972/members/hvz_full_w128_s972/checkpoints/hvz_full_w128_s972.pt $R/base-full-s973/members/hvz_full_w128_s973/checkpoints/hvz_full_w128_s973.pt --out-file $R/dump-full4/teacher_dump-full4.npy
```

#### `dump-hl4`
- тип `hvz_dump_train` · железо RTX PRO 6000 Blackwell · 10.1 мин (всё задание) · 2026-11-21…2026-11-22 04:50 UTC · зависит от: base-hl-s955, base_hl_s956-1121t215744, base_hl_s957-1121t215755, base_hl_s958-1121t215800
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=
$PY $HV/scripts/05_build_teacher.py dump $R/base-hl-s955/members/hvz_noenc_w128_s955/checkpoints/hvz_noenc_w128_s955.pt $R/base_hl_s956-1121t215744/members/hvz_noenc_w128_s956/checkpoints/hvz_noenc_w128_s956.pt $R/base_hl_s957-1121t215755/members/hvz_noenc_w128_s957/checkpoints/hvz_noenc_w128_s957.pt $R/base_hl_s958-1121t215800/members/hvz_noenc_w128_s958/checkpoints/hvz_noenc_w128_s958.pt --out-file $R/dump-hl4/teacher_dump-hl4.npy
```

#### `dump-plfull-2`
- тип `hvz_dump_train` · железо A100 80GB · 10.4 мин (всё задание) · 2026-11-22…2026-11-22 10:10 UTC · зависит от: base_pl_full-s970, base_pl_full-s971
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=
$PY $HV/scripts/05_build_teacher.py dump $R/base_pl_full-s970/members/hvz_poplight_full_w128_s970/checkpoints/hvz_poplight_full_w128_s970.pt $R/base_pl_full-s971/members/hvz_poplight_full_w128_s971/checkpoints/hvz_poplight_full_w128_s971.pt --out-file $R/dump-plfull-2/teacher_dump-plfull-2.npy
```

#### `dump-v2-ovn-softclone-2`
- тип `hvz_dump_train` · железо RTX PRO 6000 Blackwell · 14.1 мин (всё задание) · 2026-11-23…2026-11-23 09:28 UTC · патчи OV4 · зависит от: base-full-ds-v2-ovn-softclone-s991, base-full-ds-v2-ovn-softclone-s992
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4
$PY $W/overlay/OV4/scripts/05_build_teacher.py dump $R/base-full-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991/checkpoints/hvz_full_ds_w128_s991.pt $R/base-full-ds-v2-ovn-softclone-s992/members/hvz_full_ds_w128_s992/checkpoints/hvz_full_ds_w128_s992.pt --out-file $R/dump-v2-ovn-softclone-2/teacher_dump-v2-ovn-softclone-2.npy
```

#### `teacher-mean8`
- тип `hvz_teacher` · железо RTX PRO 6000 Blackwell · 2.2 мин (всё задание) · 2026-11-21…2026-11-22 05:49 UTC · зависит от: dump-full4, dump-hl4
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=
# учитель: центрированное среднее дампов dump-full4, dump-hl4 (их 05_build_teacher.py average);
#   $R/teacher-mean8/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/teacher-mean8/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/teacher-mean8/teacher/paths_average.toml и $R/teacher-mean8/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/teacher-mean8/teacher/dumps",
#   а ключ mean2 = "$R/teacher-mean8/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/teacher-mean8/teacher/paths_average.toml $PY $HV/scripts/05_build_teacher.py average $R/teacher-mean8/teacher/teacher.toml --out-file $R/teacher-mean8/teacher/teacher_mean2.npy
cp $R/teacher-mean8/teacher/teacher_mean2.npy $R/teacher-mean8/teacher_teacher-mean8.npy
```

#### `teacher-plds-g146-w40`
- тип `hvz_teacher` · железо RTX PRO 6000 Blackwell · 142.9 мин (всё задание) · …2026-11-23 11:32 UTC · зависит от: dump-dualstream-4, dump-plfull-2
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4 (их 05_build_teacher.py average);
#   $R/teacher-plds-g146-w40/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/teacher-plds-g146-w40/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/teacher-plds-g146-w40/teacher/paths_average.toml и $R/teacher-plds-g146-w40/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/teacher-plds-g146-w40/teacher/dumps",
#   а ключ mean2 = "$R/teacher-plds-g146-w40/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/teacher-plds-g146-w40/teacher/paths_average.toml $PY $HV/scripts/05_build_teacher.py average $R/teacher-plds-g146-w40/teacher/teacher.toml --out-file $R/teacher-plds-g146-w40/teacher/teacher_mean2.npy
$PY $B/hvz_teacher_mix.py --teacher $R/teacher-plds-g146-w40/teacher/teacher_mean2.npy --external <g146_e12ema_train512.parquet из tag:g146-t56arch-x01x02x03-train512> --weight 0.4 --scale teacher_std --out $R/teacher-plds-g146-w40/teacher_teacher-plds-g146-w40.npy --report $R/teacher-plds-g146-w40/mix.json
```

#### `student-ds-ds4-s980`
- тип `hvz_student` · сид 980 · железо A100 80GB · 167.5 мин (всё задание) · 2026-11-22…2026-11-22 17:18 UTC · шагов 99840/99840 · патчи OV2 · EVAL: trainonly=0.39973 · зависит от: dump-dualstream-4, enc-full-asm
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# учитель: центрированное среднее дампов dump-dualstream-4 (их 05_build_teacher.py average);
#   $R/student-ds-ds4-s980/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-ds4-s980/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-ds4-s980/teacher/paths_average.toml и $R/student-ds-ds4-s980/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-ds4-s980/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-ds4-s980/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-ds4-s980/teacher/paths_average.toml $PY $W/overlay/OV2/scripts/05_build_teacher.py average $R/student-ds-ds4-s980/teacher/teacher.toml --out-file $R/student-ds-ds4-s980/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-ds4-s980/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV2/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s980_ds4 --seed 980 --out-dir $R/student-ds-ds4-s980 --drive-dir $R/student-ds-ds4-s980/members/hvz_student_full_ds_w192_s980_ds4 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-ds4-s980/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-ds4-s980/members --members hvz_student_full_ds_w192_s980_ds4 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-ds4-s980/out --tmp-dir $W/tmp_export/student-ds-ds4-s980
AVITO_PATHS=$R/student-ds-ds4-s980/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-ds4-s980/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-plds-g146-s981`
- тип `hvz_student` · сид 981 · железо RTX PRO 6000 Blackwell · 105.3 мин (всё задание) · …2026-11-23 13:17 UTC · шагов 99840/99840 · патчи OV2 · EVAL: trainonly=0.39863 · зависит от: enc-full-asm, teacher-plds-g146-w40
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# учитель — готовый файл $R/teacher-plds-g146-w40/teacher_teacher-plds-g146-w40.npy; $R/student-ds-plds-g146-s981/teacher/paths.toml = копия AVITO_PATHS, где в [teachers] mean11 = "$R/teacher-plds-g146-w40/teacher_teacher-plds-g146-w40.npy"
AVITO_PATHS=$R/student-ds-plds-g146-s981/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV2/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s981_plds_g146 --seed 981 --out-dir $R/student-ds-plds-g146-s981 --drive-dir $R/student-ds-plds-g146-s981/members/hvz_student_full_ds_w192_s981_plds_g146 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-plds-g146-s981/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-plds-g146-s981/members --members hvz_student_full_ds_w192_s981_plds_g146 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-plds-g146-s981/out --tmp-dir $W/tmp_export/student-ds-plds-g146-s981
AVITO_PATHS=$R/student-ds-plds-g146-s981/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-plds-g146-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-plds-s980`
- тип `hvz_student` · сид 980 · железо RTX PRO 6000 Blackwell · 105.1 мин (всё задание) · 2026-11-22…2026-11-22 15:57 UTC · шагов 99840/99840 · патчи OV2 · EVAL: trainonly=0.39882 · зависит от: dump-plfull-2, dump-dualstream-4, enc-full-asm
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4 (их 05_build_teacher.py average);
#   $R/student-ds-plds-s980/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-plds-s980/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-plds-s980/teacher/paths_average.toml и $R/student-ds-plds-s980/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-plds-s980/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-plds-s980/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-plds-s980/teacher/paths_average.toml $PY $W/overlay/OV2/scripts/05_build_teacher.py average $R/student-ds-plds-s980/teacher/teacher.toml --out-file $R/student-ds-plds-s980/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-plds-s980/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV2/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s980_plds --seed 980 --out-dir $R/student-ds-plds-s980 --drive-dir $R/student-ds-plds-s980/members/hvz_student_full_ds_w192_s980_plds --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-plds-s980/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-plds-s980/members --members hvz_student_full_ds_w192_s980_plds --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-plds-s980/out --tmp-dir $W/tmp_export/student-ds-plds-s980
AVITO_PATHS=$R/student-ds-plds-s980/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-plds-s980/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-plds-s981`
- тип `hvz_student` · сид 981 · железо RTX PRO 6000 Blackwell · 104.9 мин (всё задание) · 2026-11-22…2026-11-22 17:50 UTC · шагов 99840/99840 · патчи OV2 · EVAL: trainonly=0.40022 · зависит от: dump-plfull-2, dump-dualstream-4, enc-full-asm
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4 (их 05_build_teacher.py average);
#   $R/student-ds-plds-s981/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-plds-s981/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-plds-s981/teacher/paths_average.toml и $R/student-ds-plds-s981/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-plds-s981/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-plds-s981/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-plds-s981/teacher/paths_average.toml $PY $W/overlay/OV2/scripts/05_build_teacher.py average $R/student-ds-plds-s981/teacher/teacher.toml --out-file $R/student-ds-plds-s981/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-plds-s981/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV2/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s981_plds --seed 981 --out-dir $R/student-ds-plds-s981 --drive-dir $R/student-ds-plds-s981/members/hvz_student_full_ds_w192_s981_plds --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-plds-s981/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-plds-s981/members --members hvz_student_full_ds_w192_s981_plds --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-plds-s981/out --tmp-dir $W/tmp_export/student-ds-plds-s981
AVITO_PATHS=$R/student-ds-plds-s981/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-plds-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-v2sc-plds8-deltanet-twin-v2-s996`
- тип `hvz_student` · сид 996 · железо RTX PRO 6000 Blackwell · 175.2 мин (всё задание) · …2026-11-24 06:22 UTC · шагов 99840/99840 · патчи OV6 · EVAL: trainonly=0.39854 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV6; export AVITO_PATHS=$W/overlay/OV6/.g153_paths.toml PYTHONPATH=$W/overlay/OV6:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths_average.toml и $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths_average.toml $PY $W/overlay/OV6/scripts/05_build_teacher.py average $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/teacher.toml --out-file $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV6/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s996_v2scplds8deltanetv2 --seed 996 --out-dir $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996 --drive-dir $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/members/hvz_student_full_ds_w192_s996_v2scplds8deltanetv2 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/members --members hvz_student_full_ds_w192_s996_v2scplds8deltanetv2 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/out --tmp-dir $W/tmp_export/student-ds-v2sc-plds8-deltanet-twin-v2-s996
AVITO_PATHS=$R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-v2sc-plds8-deltanet-twin-v2-s996/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-v2sc-plds8-me16dedup-s989`
- тип `hvz_student` · сид 989 · железо RTX PRO 6000 Blackwell · 109.7 мин (всё задание) · …2026-11-24 00:48 UTC · шагов 99840/99840 · патчи OV8 · EVAL: trainonly=0.39900 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV8; export AVITO_PATHS=$W/overlay/OV8/.g153_paths.toml PYTHONPATH=$W/overlay/OV8:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths_average.toml и $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths_average.toml $PY $W/overlay/OV8/scripts/05_build_teacher.py average $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/teacher.toml --out-file $R/student-ds-v2sc-plds8-me16dedup-s989/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV8/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s989_v2scplds8me16 --seed 989 --out-dir $R/student-ds-v2sc-plds8-me16dedup-s989 --drive-dir $R/student-ds-v2sc-plds8-me16dedup-s989/members/hvz_student_full_ds_w192_s989_v2scplds8me16 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-v2sc-plds8-me16dedup-s989/members --members hvz_student_full_ds_w192_s989_v2scplds8me16 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-v2sc-plds8-me16dedup-s989/out --tmp-dir $W/tmp_export/student-ds-v2sc-plds8-me16dedup-s989
AVITO_PATHS=$R/student-ds-v2sc-plds8-me16dedup-s989/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-v2sc-plds8-me16dedup-s989/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-v2sc-plds8-popmask48-f1d30-s986`
- тип `hvz_student` · сид 986 · железо RTX PRO 6000 Blackwell · 108.4 мин (всё задание) · …2026-11-23 21:14 UTC · шагов 99840/99840 · патчи OV10 · EVAL: trainonly=0.39801 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV10; export AVITO_PATHS=$W/overlay/OV10/.g153_paths.toml PYTHONPATH=$W/overlay/OV10:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths_average.toml и $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths_average.toml $PY $W/overlay/OV10/scripts/05_build_teacher.py average $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/teacher.toml --out-file $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV10/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s986_v2scplds8pm48f1d30 --seed 986 --out-dir $R/student-ds-v2sc-plds8-popmask48-f1d30-s986 --drive-dir $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/members/hvz_student_full_ds_w192_s986_v2scplds8pm48f1d30 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/members --members hvz_student_full_ds_w192_s986_v2scplds8pm48f1d30 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/out --tmp-dir $W/tmp_export/student-ds-v2sc-plds8-popmask48-f1d30-s986
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-f1d30-s986/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-v2sc-plds8-popmask48-f1d30-s986/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-v2sc-plds8-popmask48-s985`
- тип `hvz_student` · сид 985 · железо RTX PRO 6000 Blackwell · 107.6 мин (всё задание) · …2026-11-23 21:01 UTC · шагов 99840/99840 · патчи OV11 · EVAL: trainonly=0.39912 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV11; export AVITO_PATHS=$W/overlay/OV11/.g153_paths.toml PYTHONPATH=$W/overlay/OV11:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-ds-v2sc-plds8-popmask48-s985/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-v2sc-plds8-popmask48-s985/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths_average.toml и $R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-v2sc-plds8-popmask48-s985/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-v2sc-plds8-popmask48-s985/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths_average.toml $PY $W/overlay/OV11/scripts/05_build_teacher.py average $R/student-ds-v2sc-plds8-popmask48-s985/teacher/teacher.toml --out-file $R/student-ds-v2sc-plds8-popmask48-s985/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV11/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s985_v2scplds8pm48 --seed 985 --out-dir $R/student-ds-v2sc-plds8-popmask48-s985 --drive-dir $R/student-ds-v2sc-plds8-popmask48-s985/members/hvz_student_full_ds_w192_s985_v2scplds8pm48 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-v2sc-plds8-popmask48-s985/members --members hvz_student_full_ds_w192_s985_v2scplds8pm48 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-v2sc-plds8-popmask48-s985/out --tmp-dir $W/tmp_export/student-ds-v2sc-plds8-popmask48-s985
AVITO_PATHS=$R/student-ds-v2sc-plds8-popmask48-s985/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-v2sc-plds8-popmask48-s985/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-ds-v2sc-plds8-s981`
- тип `hvz_student` · сид 981 · железо RTX PRO 6000 Blackwell · 109.2 мин (всё задание) · 2026-11-23…2026-11-23 11:17 UTC · шагов 99840/99840 · патчи OV4 · EVAL: trainonly=0.40006 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-ds-v2sc-plds8-s981/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-ds-v2sc-plds8-s981/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-ds-v2sc-plds8-s981/teacher/paths_average.toml и $R/student-ds-v2sc-plds8-s981/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-ds-v2sc-plds8-s981/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-ds-v2sc-plds8-s981/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-ds-v2sc-plds8-s981/teacher/paths_average.toml $PY $W/overlay/OV4/scripts/05_build_teacher.py average $R/student-ds-v2sc-plds8-s981/teacher/teacher.toml --out-file $R/student-ds-v2sc-plds8-s981/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-ds-v2sc-plds8-s981/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV4/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s981_v2scplds8 --seed 981 --out-dir $R/student-ds-v2sc-plds8-s981 --drive-dir $R/student-ds-v2sc-plds8-s981/members/hvz_student_full_ds_w192_s981_v2scplds8 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-ds-v2sc-plds8-s981/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-ds-v2sc-plds8-s981/members --members hvz_student_full_ds_w192_s981_v2scplds8 --ft-tag n2cpv3s3noenc --out-dir $R/student-ds-v2sc-plds8-s981/out --tmp-dir $W/tmp_export/student-ds-v2sc-plds8-s981
AVITO_PATHS=$R/student-ds-v2sc-plds8-s981/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-ds-v2sc-plds8-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-full-s981`
- тип `hvz_student` · сид 981 · железо RTX PRO 6000 Blackwell · 79.0 мин (всё задание) · 2026-11-21…2026-11-22 07:14 UTC · шагов 99840/99840 · EVAL: trainonly=0.39677 · зависит от: enc-full-asm, teacher-mean8
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
# учитель — готовый файл $R/teacher-mean8/teacher_teacher-mean8.npy; $R/student-full-s981/teacher/paths.toml = копия AVITO_PATHS, где в [teachers] mean11 = "$R/teacher-mean8/teacher_teacher-mean8.npy"
AVITO_PATHS=$R/student-full-s981/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $HV/configs/recipes/student_wide.toml --member hvz_student_full_w192_s981_teacher --seed 981 --out-dir $R/student-full-s981 --drive-dir $R/student-full-s981/members/hvz_student_full_w192_s981_teacher --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-full-s981/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-full-s981/members --members hvz_student_full_w192_s981_teacher --ft-tag n2cpv3s3noenc --out-dir $R/student-full-s981/out --tmp-dir $W/tmp_export/student-full-s981
AVITO_PATHS=$R/student-full-s981/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-full-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `student-pairformer-v3-k48-v2-s997`
- тип `hvz_student` · сид 997 · железо RTX PRO 6000 Blackwell · 132.0 мин (всё задание) · …2026-11-24 05:11 UTC · шагов 99840/99840 · патчи OV9 · EVAL: trainonly=0.39798 · зависит от: dump-dualstream-4, dump-plfull-2, dump-v2-ovn-softclone-2, enc-full-asm
```bash
cd $W/overlay/OV9; export AVITO_PATHS=$W/overlay/OV9/.g153_paths.toml PYTHONPATH=$W/overlay/OV9:$B
# учитель: центрированное среднее дампов dump-plfull-2, dump-dualstream-4, dump-v2-ovn-softclone-2 (их 05_build_teacher.py average);
#   $R/student-pairformer-v3-k48-v2-s997/teacher/teacher.toml: name = "mean2" и по блоку [[dumps]] file = "teacher_<дамп>", members = [...] на каждый дамп;
#   $R/student-pairformer-v3-k48-v2-s997/teacher/dumps/ — ссылки на $R/<дамп>/teacher_<дамп>.npy и .n;
#   $R/student-pairformer-v3-k48-v2-s997/teacher/paths_average.toml и $R/student-pairformer-v3-k48-v2-s997/teacher/paths.toml — копии AVITO_PATHS, где в [teachers] dumps = "$R/student-pairformer-v3-k48-v2-s997/teacher/dumps",
#   а ключ mean2 (для average) / mean11 (для ученика) = "$R/student-pairformer-v3-k48-v2-s997/teacher/teacher_mean2.npy"
AVITO_PATHS=$R/student-pairformer-v3-k48-v2-s997/teacher/paths_average.toml $PY $W/overlay/OV9/scripts/05_build_teacher.py average $R/student-pairformer-v3-k48-v2-s997/teacher/teacher.toml --out-file $R/student-pairformer-v3-k48-v2-s997/teacher/teacher_mean2.npy
AVITO_PATHS=$R/student-pairformer-v3-k48-v2-s997/teacher/paths.toml $PY $B/hvz_train.py --eval-feeds $B/eval_feeds_10791.txt -- $W/overlay/OV9/configs/recipes/student_full_dualstream.toml --member hvz_student_full_ds_w192_s997_v2scplds8pfv3k48v2 --seed 997 --out-dir $R/student-pairformer-v3-k48-v2-s997 --drive-dir $R/student-pairformer-v3-k48-v2-s997/members/hvz_student_full_ds_w192_s997_v2scplds8pfv3k48v2 --ckpt-minutes 20 --progress-every 250 --skip-val-evals
AVITO_PATHS=$R/student-pairformer-v3-k48-v2-s997/teacher/paths.toml $PY $B/fedos_export.py --members-root $R/student-pairformer-v3-k48-v2-s997/members --members hvz_student_full_ds_w192_s997_v2scplds8pfv3k48v2 --ft-tag n2cpv3s3noenc --out-dir $R/student-pairformer-v3-k48-v2-s997/out --tmp-dir $W/tmp_export/student-pairformer-v3-k48-v2-s997
AVITO_PATHS=$R/student-pairformer-v3-k48-v2-s997/teacher/paths.toml $PY $B/hvz_export_report.py --out-dir $R/student-pairformer-v3-k48-v2-s997/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-ds-v2-ovn-s990`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.4 мин (всё задание) · 2026-11-22…2026-11-22 16:25 UTC · патчи OV3 · EVAL: outerft=0.39671; trainonly=0.39581; final=0.39662 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-ds-v2-ovn-s990
```bash
cd $W/overlay/OV3; export AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml PYTHONPATH=$W/overlay/OV3:$B
# trainonly-предикты базы: cp $R/base-full-ds-v2-ovn-s990/members/hvz_full_ds_w128_s990/predictions/nn_hvz_full_ds_w128_s990_trainonly_{val,test}.npy $R/ft-outer-ds-v2-ovn-s990/members/hvz_full_ds_w128_s990/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-ds-v2-ovn-s990/members/hvz_full_ds_w128_s990/checkpoints/hvz_full_ds_w128_s990.pt --member hvz_full_ds_w128_s990 --recipe $W/overlay/OV3/configs/recipes/finetune.toml --out-dir $R/ft-outer-ds-v2-ovn-s990 --drive-dir $R/ft-outer-ds-v2-ovn-s990/members/hvz_full_ds_w128_s990 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-ds-v2-ovn-s990/members --members hvz_full_ds_w128_s990 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-ds-v2-ovn-s990/out --tmp-dir $W/tmp_export/ft-outer-ds-v2-ovn-s990 --pool-name hvz_full_ds_w128_s990_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV3/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-ds-v2-ovn-s990/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-ds-v2-ovn-softclone-s991`
- тип `hvz_ft` · железо A100 80GB · 5.4 мин (всё задание) · 2026-11-22…2026-11-22 19:09 UTC · патчи OV4 · EVAL: outerft=0.39770; trainonly=0.39737; final=0.39779 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-ds-v2-ovn-softclone-s991
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4:$B
# trainonly-предикты базы: cp $R/base-full-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991/predictions/nn_hvz_full_ds_w128_s991_trainonly_{val,test}.npy $R/ft-outer-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991/checkpoints/hvz_full_ds_w128_s991.pt --member hvz_full_ds_w128_s991 --recipe $W/overlay/OV4/configs/recipes/finetune.toml --out-dir $R/ft-outer-ds-v2-ovn-softclone-s991 --drive-dir $R/ft-outer-ds-v2-ovn-softclone-s991/members/hvz_full_ds_w128_s991 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-ds-v2-ovn-softclone-s991/members --members hvz_full_ds_w128_s991 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-ds-v2-ovn-softclone-s991/out --tmp-dir $W/tmp_export/ft-outer-ds-v2-ovn-softclone-s991 --pool-name hvz_full_ds_w128_s991_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-ds-v2-ovn-softclone-s991/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-dualstream-s970`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.5 мин (всё задание) · …2026-11-22 11:53 UTC · патчи OV1 · EVAL: outerft=0.39787; trainonly=0.39657; final=0.39713 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-dualstream-s970
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
# trainonly-предикты базы: cp $R/base-full-dualstream-s970/members/hvz_full_ds_w128_s970/predictions/nn_hvz_full_ds_w128_s970_trainonly_{val,test}.npy $R/ft-outer-dualstream-s970/members/hvz_full_ds_w128_s970/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-dualstream-s970/members/hvz_full_ds_w128_s970/checkpoints/hvz_full_ds_w128_s970.pt --member hvz_full_ds_w128_s970 --recipe $W/overlay/OV1/configs/recipes/finetune.toml --out-dir $R/ft-outer-dualstream-s970 --drive-dir $R/ft-outer-dualstream-s970/members/hvz_full_ds_w128_s970 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-dualstream-s970/members --members hvz_full_ds_w128_s970 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-dualstream-s970/out --tmp-dir $W/tmp_export/ft-outer-dualstream-s970 --pool-name hvz_full_ds_w128_s970_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-dualstream-s970/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-dualstream-s971`
- тип `hvz_ft` · железо A100 80GB · 5.4 мин (всё задание) · …2026-11-22 12:02 UTC · патчи OV1 · EVAL: outerft=0.39710; trainonly=0.39696; final=0.39689 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-dualstream-s971
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
# trainonly-предикты базы: cp $R/base-full-dualstream-s971/members/hvz_full_ds_w128_s971/predictions/nn_hvz_full_ds_w128_s971_trainonly_{val,test}.npy $R/ft-outer-dualstream-s971/members/hvz_full_ds_w128_s971/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-dualstream-s971/members/hvz_full_ds_w128_s971/checkpoints/hvz_full_ds_w128_s971.pt --member hvz_full_ds_w128_s971 --recipe $W/overlay/OV1/configs/recipes/finetune.toml --out-dir $R/ft-outer-dualstream-s971 --drive-dir $R/ft-outer-dualstream-s971/members/hvz_full_ds_w128_s971 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-dualstream-s971/members --members hvz_full_ds_w128_s971 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-dualstream-s971/out --tmp-dir $W/tmp_export/ft-outer-dualstream-s971 --pool-name hvz_full_ds_w128_s971_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-dualstream-s971/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-dualstream-s972`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.4 мин (всё задание) · …2026-11-22 11:55 UTC · патчи OV1 · EVAL: outerft=0.39671; trainonly=0.39531; final=0.39632 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-dualstream-s972
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
# trainonly-предикты базы: cp $R/base-full-dualstream-s972/members/hvz_full_ds_w128_s972/predictions/nn_hvz_full_ds_w128_s972_trainonly_{val,test}.npy $R/ft-outer-dualstream-s972/members/hvz_full_ds_w128_s972/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-dualstream-s972/members/hvz_full_ds_w128_s972/checkpoints/hvz_full_ds_w128_s972.pt --member hvz_full_ds_w128_s972 --recipe $W/overlay/OV1/configs/recipes/finetune.toml --out-dir $R/ft-outer-dualstream-s972 --drive-dir $R/ft-outer-dualstream-s972/members/hvz_full_ds_w128_s972 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-dualstream-s972/members --members hvz_full_ds_w128_s972 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-dualstream-s972/out --tmp-dir $W/tmp_export/ft-outer-dualstream-s972 --pool-name hvz_full_ds_w128_s972_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-dualstream-s972/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-dualstream-s973`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.4 мин (всё задание) · …2026-11-22 13:48 UTC · патчи OV1 · EVAL: outerft=0.39751; trainonly=0.39534; final=0.39666 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-dualstream-s973
```bash
cd $W/overlay/OV1; export AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml PYTHONPATH=$W/overlay/OV1:$B
# trainonly-предикты базы: cp $R/base-full-dualstream-s973/members/hvz_full_ds_w128_s973/predictions/nn_hvz_full_ds_w128_s973_trainonly_{val,test}.npy $R/ft-outer-dualstream-s973/members/hvz_full_ds_w128_s973/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-dualstream-s973/members/hvz_full_ds_w128_s973/checkpoints/hvz_full_ds_w128_s973.pt --member hvz_full_ds_w128_s973 --recipe $W/overlay/OV1/configs/recipes/finetune.toml --out-dir $R/ft-outer-dualstream-s973 --drive-dir $R/ft-outer-dualstream-s973/members/hvz_full_ds_w128_s973 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-dualstream-s973/members --members hvz_full_ds_w128_s973 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-dualstream-s973/out --tmp-dir $W/tmp_export/ft-outer-dualstream-s973 --pool-name hvz_full_ds_w128_s973_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV1/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-dualstream-s973/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-full-s973`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.2 мин (всё задание) · 2026-11-22…2026-11-22 07:35 UTC · EVAL: outerft=0.39692; trainonly=0.39605; final=0.39673 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: base-full-s973
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
# trainonly-предикты базы: cp $R/base-full-s973/members/hvz_full_w128_s973/predictions/nn_hvz_full_w128_s973_trainonly_{val,test}.npy $R/ft-outer-full-s973/members/hvz_full_w128_s973/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/base-full-s973/members/hvz_full_w128_s973/checkpoints/hvz_full_w128_s973.pt --member hvz_full_w128_s973 --recipe $HV/configs/recipes/finetune.toml --out-dir $R/ft-outer-full-s973 --drive-dir $R/ft-outer-full-s973/members/hvz_full_w128_s973 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-full-s973/members --members hvz_full_w128_s973 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-full-s973/out --tmp-dir $W/tmp_export/ft-outer-full-s973 --pool-name hvz_full_w128_s973_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-full-s973/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-s981`
- тип `hvz_ft` · железо A100 80GB · 6.6 мин (всё задание) · 2026-11-22…2026-11-22 07:37 UTC · EVAL: outerft=0.39755; trainonly=0.39677; final=0.39699 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: student-full-s981
```bash
cd $HV; export AVITO_PATHS=$W/fedos/paths.toml PYTHONPATH=$B
# trainonly-предикты базы: cp $R/student-full-s981/members/hvz_student_full_w192_s981_teacher/predictions/nn_hvz_student_full_w192_s981_teacher_trainonly_{val,test}.npy $R/ft-outer-s981/members/hvz_student_full_w192_s981_teacher/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/student-full-s981/members/hvz_student_full_w192_s981_teacher/checkpoints/hvz_student_full_w192_s981_teacher.pt --member hvz_student_full_w192_s981_teacher --recipe $HV/configs/recipes/finetune.toml --out-dir $R/ft-outer-s981 --drive-dir $R/ft-outer-s981/members/hvz_student_full_w192_s981_teacher --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/fedos/paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-s981/members --members hvz_student_full_w192_s981_teacher --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-s981/out --tmp-dir $W/tmp_export/ft-outer-s981 --pool-name hvz_student_full_w192_s981_teacher_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/fedos/paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-student-ds-ds4-s980`
- тип `hvz_ft` · железо A100 80GB · 5.3 мин (всё задание) · 2026-11-22…2026-11-22 17:24 UTC · патчи OV2 · EVAL: outerft=0.39917; trainonly=0.39973; final=0.39965 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: student-ds-ds4-s980
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# trainonly-предикты базы: cp $R/student-ds-ds4-s980/members/hvz_student_full_ds_w192_s980_ds4/predictions/nn_hvz_student_full_ds_w192_s980_ds4_trainonly_{val,test}.npy $R/ft-outer-student-ds-ds4-s980/members/hvz_student_full_ds_w192_s980_ds4/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/student-ds-ds4-s980/members/hvz_student_full_ds_w192_s980_ds4/checkpoints/hvz_student_full_ds_w192_s980_ds4.pt --member hvz_student_full_ds_w192_s980_ds4 --recipe $W/overlay/OV2/configs/recipes/finetune.toml --out-dir $R/ft-outer-student-ds-ds4-s980 --drive-dir $R/ft-outer-student-ds-ds4-s980/members/hvz_student_full_ds_w192_s980_ds4 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-student-ds-ds4-s980/members --members hvz_student_full_ds_w192_s980_ds4 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-student-ds-ds4-s980/out --tmp-dir $W/tmp_export/ft-outer-student-ds-ds4-s980 --pool-name hvz_student_full_ds_w192_s980_ds4_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-student-ds-ds4-s980/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-student-ds-plds-s980`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.6 мин (всё задание) · 2026-11-22…2026-11-22 15:59 UTC · патчи OV2 · EVAL: outerft=0.39882; trainonly=0.39882; final=0.39918 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: student-ds-plds-s980
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# trainonly-предикты базы: cp $R/student-ds-plds-s980/members/hvz_student_full_ds_w192_s980_plds/predictions/nn_hvz_student_full_ds_w192_s980_plds_trainonly_{val,test}.npy $R/ft-outer-student-ds-plds-s980/members/hvz_student_full_ds_w192_s980_plds/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/student-ds-plds-s980/members/hvz_student_full_ds_w192_s980_plds/checkpoints/hvz_student_full_ds_w192_s980_plds.pt --member hvz_student_full_ds_w192_s980_plds --recipe $W/overlay/OV2/configs/recipes/finetune.toml --out-dir $R/ft-outer-student-ds-plds-s980 --drive-dir $R/ft-outer-student-ds-plds-s980/members/hvz_student_full_ds_w192_s980_plds --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-student-ds-plds-s980/members --members hvz_student_full_ds_w192_s980_plds --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-student-ds-plds-s980/out --tmp-dir $W/tmp_export/ft-outer-student-ds-plds-s980 --pool-name hvz_student_full_ds_w192_s980_plds_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-student-ds-plds-s980/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-student-ds-plds-s981`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.6 мин (всё задание) · 2026-11-22…2026-11-22 17:53 UTC · патчи OV2 · EVAL: outerft=0.39990; trainonly=0.40022; final=0.40011 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: student-ds-plds-s981
```bash
cd $W/overlay/OV2; export AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml PYTHONPATH=$W/overlay/OV2:$B
# trainonly-предикты базы: cp $R/student-ds-plds-s981/members/hvz_student_full_ds_w192_s981_plds/predictions/nn_hvz_student_full_ds_w192_s981_plds_trainonly_{val,test}.npy $R/ft-outer-student-ds-plds-s981/members/hvz_student_full_ds_w192_s981_plds/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/student-ds-plds-s981/members/hvz_student_full_ds_w192_s981_plds/checkpoints/hvz_student_full_ds_w192_s981_plds.pt --member hvz_student_full_ds_w192_s981_plds --recipe $W/overlay/OV2/configs/recipes/finetune.toml --out-dir $R/ft-outer-student-ds-plds-s981 --drive-dir $R/ft-outer-student-ds-plds-s981/members/hvz_student_full_ds_w192_s981_plds --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-student-ds-plds-s981/members --members hvz_student_full_ds_w192_s981_plds --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-student-ds-plds-s981/out --tmp-dir $W/tmp_export/ft-outer-student-ds-plds-s981 --pool-name hvz_student_full_ds_w192_s981_plds_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV2/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-student-ds-plds-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `ft-outer-student-ds-v2sc-plds8-s981`
- тип `hvz_ft` · железо RTX PRO 6000 Blackwell · 2.9 мин (всё задание) · …2026-11-23 12:23 UTC · патчи OV4 · EVAL: outerft=0.40063; trainonly=0.40006; final=0.40035 · outer-FT: обучение на 3615 лентах val вне EVAL (исключено 10318 user / 10808 лент) · зависит от: student-ds-v2sc-plds8-s981
```bash
cd $W/overlay/OV4; export AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml PYTHONPATH=$W/overlay/OV4:$B
# trainonly-предикты базы: cp $R/student-ds-v2sc-plds8-s981/members/hvz_student_full_ds_w192_s981_v2scplds8/predictions/nn_hvz_student_full_ds_w192_s981_v2scplds8_trainonly_{val,test}.npy $R/ft-outer-student-ds-v2sc-plds8-s981/members/hvz_student_full_ds_w192_s981_v2scplds8/predictions/
$PY $B/hvz_ft_resumable.py --checkpoint $R/student-ds-v2sc-plds8-s981/members/hvz_student_full_ds_w192_s981_v2scplds8/checkpoints/hvz_student_full_ds_w192_s981_v2scplds8.pt --member hvz_student_full_ds_w192_s981_v2scplds8 --recipe $W/overlay/OV4/configs/recipes/finetune.toml --out-dir $R/ft-outer-student-ds-v2sc-plds8-s981 --drive-dir $R/ft-outer-student-ds-v2sc-plds8-s981/members/hvz_student_full_ds_w192_s981_v2scplds8 --extras all --outer-eval-exclude --eval-feeds $B/eval_feeds_10791.txt
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/fedos_export.py --members-root $R/ft-outer-student-ds-v2sc-plds8-s981/members --members hvz_student_full_ds_w192_s981_v2scplds8 --ft-tag n2cpv3s3_outerft --out-dir $R/ft-outer-student-ds-v2sc-plds8-s981/out --tmp-dir $W/tmp_export/ft-outer-student-ds-v2sc-plds8-s981 --pool-name hvz_student_full_ds_w192_s981_v2scplds8_outerft_mix --ft-branch outerft
AVITO_PATHS=$W/overlay/OV4/.g153_paths.toml $PY $B/hvz_export_report.py --out-dir $R/ft-outer-student-ds-v2sc-plds8-s981/out --eval-feeds $B/eval_feeds_10791.txt
```

#### `tab-gen2-v4-blackwell-s42`
- тип `script` · железо RTX PRO 6000 Blackwell · 128.7 мин (всё задание) · …2026-11-23 19:11 UTC
```bash
# скрипт fedos/packages/g153_colab_worker/scripts/run_tab_gen2_v4_blackwell.py --seed 42 --member tab_gen2_v4_s42 --dtype bf16 --batch-feeds 64 --lr 0.003 --max-rss-gib 140 --num-threads 16 --teacher-weight 0 --corpus-partitions 128 — см. семейство tab_gen2
```


## 3. Тройка, R4 и g

| Запуск | Исторические аргументы или контракт | Отчёт и код |
|---|---|---|
| TAB53n, TAB23, TAB29 PRE | KD v3, сиды 53/23/29, 12 эпох, 512 шардов, τ=2, α=0.5, KL, EMA e12. Адаптированный раннер: `python tab_pre/run_tab_pre.py --seed S --encoding TAB53n --train`. | [Тройка, шаги 1–5](members/triple/README.md). |
| TAB K1 | Пять фолдов по user, Adam 1e-4, три эпохи, сиды 7 и для TAB23 также 3. В K1 30 period-колонок обнулялись. | [Тройка, шаг 6](members/triple/README.md). Исторический запускатель отсутствует, результаты хранятся в probe21. |
| R4 | Пять сидов LightGBM LambdaRank, 398 исходных признаков + 4 прошлых приора + 114 графовых. Технический отчёт замены P5: EVAL +0.970 [ +0.359; +1.599 ] ×10⁻³. | [Тройка, раздел R4](members/triple/README.md), `gleb/hyp/2026-11-20_director43_r4_p43b_eval.md:7–12`. |
| `n72_f_dynamics` → `n94_f5gate` | 64 train-шарда, seed 72, binary LightGBM. Control 33 / full 58 признаков, 143 / 214 раунда. Вес 0.8 выбран на ES из шести доз и четырёх горизонтов. | [Канал g, пять команд](members/g_channel/README.md). Для сборки №8 берётся исходная колонка `g_Z` из probe21. |

## 4. g146, TAB-Gen2 и холодный маршрут

| Запуск | Контроль и основная команда | Код и параметры |
|---|---|---|
| g146 PRE | `pre/full_pre_arch.py`, v3, seed 53, 512×12, bf16. Исторический прогон RTX 3090, 78 080 с. | [g146, шаги 1–4](members/g146_t56arch/README.md). |
| g146 K1s7 | `k1/k1_g146.py`, `--ft-seed 7`. Вход — EMA e12 PRE. | [g146, шаг 5](members/g146_t56arch/README.md). |
| g146 train512 | `train512/g146_train_oof.py --step-b --batch 128` по восстановленному контракту. Скоринг train на модели, обученной на тех же шардах. | [g146, шаг 6](members/g146_t56arch/README.md). |
| `tab_gen2_hist_v100_s42` | `train_gpu_handoff.py --stage train --model tab_v2 --preset v100_full --loss ovn --batch-feeds 16 --seed 42 --teacher-weight 0.0`. Исторически V100, FP32, 99/512 шардов, 11 160 с. | [TAB-Gen2, полная команда и происхождение](members/tab_gen2/README.md). |
| `tab-gen2-v4-blackwell-s42` | `run_tab_gen2_v4_blackwell.py --seed 42 --member tab_gen2_v4_s42 --dtype bf16 --batch-feeds 64 --lr 0.003 --teacher-weight 0 --corpus-partitions 128`. | [TAB-Gen2, полная команда](members/tab_gen2/README.md) и карточка в §2. |
| Холодная маска | `python -m src.stats --only item_cand` и `python build_base.py` из `members/cold_mask`. Правило маршрута Efresh — доля свежих холодных ≥0.5, вес H3 0.4. | [Маска и команды](members/cold_mask/README.md). |

## 5. Сборка из сохранённых скоров

[build_member_blends.py](build/build_member_blends.py) собирает TEST-экспорты №8, S989 и H3. [check_rebuild.py](../final/check_rebuild.py) собирает Efresh_S989, E_S989, eq_kd7 и два финальных файла. Эти команды не запускают обучение. Наличие команды в каталоге не означает, что исходный прогон был повторён.
