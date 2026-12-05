"""Артефакт подготовки данных? Если индексы эмбеддингов (или item_id) присваивались по порядку обхода лент, их порядок внутри ленты может нести порядок
показа (в val/test кандидаты перемешаны ДО показа, позиция показа сильно влияет на клик). Проверки:
1) val: NDCG при сортировке кандидатов по возрастанию / убыванию embedding_idx и item_id (случайный порядок ≈ база);
2) train: корреляция Спирмена в ленте между pos и embedding_idx / item_id (если индексы шли по порядку показа — будет видно сразу)."""
import sys

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
rng = np.random.default_rng(0)
F, Y, E, I, R, FO = [], [], [], [], [], []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "item_id__embedding_idx", "target"])
    for fid, it, ei, y in zip(*(t.column(c).to_pylist() for c in t.column_names)):
        n = len(it)
        F.append(np.full(n, fid))
        Y.append(np.asarray(y))
        E.append(np.asarray(ei, np.float64))
        I.append(np.asarray(it, np.float64))
        R.append(rng.random(n))
        FO.append(-np.arange(n, dtype=np.float64))          # порядок строк в файле (первые выше)
F, Y, E, I, R, FO = map(np.concatenate, (F, Y, E, I, R, FO))
for nm, s in (("случайно", R), ("порядок в файле", FO), ("emb_idx по возрастанию", -E), ("emb_idx по убыванию", E),
              ("item_id по возрастанию", -I), ("item_id по убыванию", I)):
    print(f"val NDCG, {nm:24s}: {ndcg_per_feed(F, s, Y)[1].mean():.5f}", flush=True)
rho_e, rho_i = [], []
for f in parts(D, "train")[:8]:
    t = pq.read_table(f, columns=["pos", "item_id", "item_id__embedding_idx"])
    for pos, it, ei in zip(*(t.column(c).to_pylist() for c in t.column_names)):
        if len(pos) < 10:
            continue
        rho_e.append(spearmanr(pos, ei)[0])
        rho_i.append(spearmanr(pos, it)[0])
print(f"train: средний Спирмен в ленте pos ~ emb_idx {np.nanmean(rho_e):+.4f} (доля |rho| > 0.5: {np.mean(np.abs(rho_e) > 0.5):.3f}); "
      f"pos ~ item_id {np.nanmean(rho_i):+.4f}")
