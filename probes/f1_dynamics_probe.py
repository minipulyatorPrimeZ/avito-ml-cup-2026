"""Меняются ли f1..f5 по ходу ленты? Ленты train с порядком ранкера (pos известен), 6 файлов.
(1) Корреляция признака с pos внутри (лента, категория) — после вычитания среднего группы.
(2) Событийный разрез: для товаров той же категории, показанных ПОСЛЕ клика в этой категории, против показанных ДО — разница f − среднее группы;
    контроль — те же позиции в группах без клика (сдвиг по позиции сам по себе).
Если f1 (или другой) прыгает после клика — признак обновляется в реальном времени и в перемешанной ленте test выдаёт клики."""
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

files = sorted(glob.glob(r"D:\avitoTech\competition\competition\train\impressions\*.parquet"))[1:200:33]
fr = []
for f in files:
    t = pq.read_table(f, columns=["feed_id", "item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "target", "pos"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    d = {"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off))}
    for c in ["category_id", "f1", "f2", "f3", "f4", "f5", "target", "pos"]:
        d[c] = t.column(c).combine_chunks().flatten().to_numpy()
    fr.append(pd.DataFrame(d))
d = pd.concat(fr, ignore_index=True)
d["y"] = (d.target > 0).astype(np.int8)
print(f"строк {len(d)}, лент {d.feed_id.nunique()}", flush=True)
d = d.sort_values(["feed_id", "pos"]).reset_index(drop=True)
g = d.groupby(["feed_id", "category_id"])
d["gn"] = g.y.transform("size")
d = d[d.gn >= 3].copy()
g = d.groupby(["feed_id", "category_id"])
F = ["f1", "f2", "f3", "f4", "f5"]
for c in F:
    d[c + "_c"] = d[c] - g[c].transform("mean")
d["pos_c"] = d.pos - g.pos.transform("mean")
print("(1) корреляция (f − среднее группы) с (pos − среднее группы) внутри (лента, категория), групп ≥ 3:")
print("   " + "  ".join(f"{c} {np.corrcoef(d[c + '_c'], d.pos_c)[0, 1]:+.3f}" for c in F), flush=True)
# (2) первый клик в группе: позиция первого клика
d["clkpos"] = np.where(d.y == 1, d.pos, np.inf)
d["first_clk"] = d.groupby(["feed_id", "category_id"]).clkpos.transform("min")
has = np.isfinite(d.first_clk)
after = has & (d.pos > d.first_clk)
before = has & (d.pos < d.first_clk)
print(f"(2) групп с кликом: строк до клика {before.sum()}, после {after.sum()}", flush=True)
for c in F:
    a, b = d.loc[after, c + "_c"], d.loc[before, c + "_c"]
    # контроль: в группах без клика — та же разница поздних и ранних позиций (по медиане позиции группы)
    nc = ~has
    late = nc & (d.pos_c > 0)
    early = nc & (d.pos_c < 0)
    print(f"   {c}: после − до клика {a.mean() - b.mean():+.4f} (± {np.sqrt(a.var() / len(a) + b.var() / len(b)):.4f}); "
          f"контроль поздние − ранние без клика {d.loc[late, c + '_c'].mean() - d.loc[early, c + '_c'].mean():+.4f}", flush=True)
# (3) непосредственно соседние: следующий товар той же категории сразу после клика против предыдущего
d["nxt"] = d.groupby(["feed_id", "category_id"]).f1.shift(-1)
d["prv"] = d.groupby(["feed_id", "category_id"]).f1.shift(1)
k = (d.y == 1) & d.nxt.notna() & d.prv.notna()
print(f"(3) f1 соседей того же класса вокруг клика: следующий − предыдущий {(d.nxt[k] - d.prv[k]).mean():+.4f} (n {k.sum()}); "
      f"вокруг некликнутых {(d.nxt[(d.y == 0) & d.nxt.notna() & d.prv.notna()] - d.prv[(d.y == 0) & d.nxt.notna() & d.prv.notna()]).mean():+.4f}", flush=True)
