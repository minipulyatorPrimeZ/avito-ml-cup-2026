"""Где бустинг (tr_cvonly, без скоров сетей) проигрывает сети (nn_pair12_e12) на val: средний вклад позитива 1/log2(ранг+2)
по корзинам свойств позитива. Плюс общая корреляция z-скоров в ленте."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

R = Path(r"D:\avitoTech\competition\runs")
F = Path(r"D:\avitoTech\feats")


def load_pred(r):
    t = pq.read_table(R / r / "val_pred.parquet", columns=["feed_id", "item_id", "target", "score"]).to_pandas()
    return t.set_index(["feed_id", "item_id"])


def feats():
    parts = []
    for f in sorted((F / "val").glob("*.parquet")):
        a = pq.read_table(f, columns=["feed_id", "item_id", "h_max", "h_max1", "cat_share", "cat_cnt20", "user_cos", "f5", "f4", "f1", "n_cand", "hist_len"]).to_pandas()
        b = pq.read_table(F / "extra1" / "val" / f.name, columns=["item_n", "ucat_n"]).to_pandas()
        c = pq.read_table(F / "covis" / "val" / f.name, columns=["cv256"]).to_pandas()
        parts.append(pd.concat([a, b, c], axis=1))
    return pd.concat(parts).set_index(["feed_id", "item_id"])


import pandas as pd  # noqa: E402

A, B = load_pred("tr_cvonly"), load_pred("nn_pair12_e12")
X = feats()
df = A.rename(columns={"score": "gb"}).join(B[["score"]].rename(columns={"score": "nn"})).join(X)
g = df.groupby(level=0)
for m in ("gb", "nn"):
    df[m + "_z"] = (df[m] - g[m].transform("mean")) / (g[m].transform("std") + 1e-9)
    # пессимистичный ранг позитива: число кандидатов со скором >= его скора, минус 1 (как в метрике с ничьими)
    df[m + "_rk"] = g[m].rank(ascending=False, method="max") - 1
print(f"корреляция z-скоров в ленте: {np.corrcoef(df.gb_z, df.nn_z)[0, 1]:.3f}")
P = df[df.target == 1].copy()
for m in ("gb", "nn"):
    P[m + "_g"] = 1 / np.log2(P[m + "_rk"] + 2)
P["d"] = P.nn_g - P.gb_g
print(f"позитивов {len(P):,}; средний вклад: бустинг {P.gb_g.mean():.4f}, сеть {P.nn_g.mean():.4f}, разница {P.d.mean():+.4f}")


def by(col, edges, name=None):
    name = name or col
    print(f"\n{name}:")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (P[col] >= lo) & (P[col] < hi)
        if m.sum() < 200:
            continue
        print(f"  [{lo:>7.3g},{hi:>7.3g}) доля {m.mean():.3f}: бустинг {P.gb_g[m].mean():.4f}, сеть {P.nn_g[m].mean():.4f}, разница {P.d[m].mean():+.4f} ± {P.d[m].std() / np.sqrt(m.sum()):.4f}")


by("h_max", [-1, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01], "max cos позитива с историей")
by("cat_share", [0, 0.001, 0.05, 0.2, 0.5, 1.01], "доля категории позитива в истории")
by("item_n", [0, 0.5, 3, 20, 1e9], "показов товара в train (istat)")
by("cv256", [0, 1e-9, 0.01, 0.1, 1e9], "covis cv256")
by("hist_len", [0, 50, 150, 255, 257], "длина истории")
by("n_cand", [0, 30, 60, 100, 150, 1000], "длина ленты")
by("f5", [0, 0.2, 0.4, 0.6, 0.8, 1.01], "f5")
