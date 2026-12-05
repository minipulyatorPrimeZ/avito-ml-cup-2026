"""20.11: КОГДА меняется f5? Если счётчик пересчитывается пакетно (в определённые часы), информация канала будущего приходит ступенями,
а не непрерывно по окну W — тогда «длина окна» не та координата, и короткие окна привата (28–29.09) надо понимать иначе.
Проба: пары последовательных показов одного товара (test, все ленты), Δf5 != 0 в зависимости от (а) разрыва во времени,
(б) часа МСК второго показа при малом разрыве, (в) пересечения границ часа/суток. То же для f1..f4 для сравнения."""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

D = r"D:\avitoTech\competition\competition"
split = os.environ.get("SPLIT", "test")
rows = []
for f in sorted(glob.glob(os.path.join(D, split, "impressions", "*.parquet"))):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "f1", "f2", "f3", "f4", "f5"]).to_pandas()
    n = t.item_id.map(len).values
    df = pd.DataFrame({"ts": np.repeat(t.timestamp.values.astype(np.int64), n), "item": np.concatenate(t.item_id.values)})
    for c in ["f1", "f2", "f3", "f4", "f5"]:
        df[c] = np.concatenate(t[c].values).astype(np.float32)
    rows.append(df)
df = pd.concat(rows, ignore_index=True).sort_values(["item", "ts"], kind="stable").reset_index(drop=True)
print(f"{split}: строк {len(df)}, товаров {df.item.nunique()}", flush=True)

same = df.item.values[1:] == df.item.values[:-1]
gap = (df.ts.values[1:] - df.ts.values[:-1])[same]
ts2 = df.ts.values[1:][same]
ts1 = df.ts.values[:-1][same]
h2 = ((ts2 + 3 * 3600) % 86400) // 3600
d1 = (ts1 + 3 * 3600) // 86400
d2 = (ts2 + 3 * 3600) // 86400
H1 = (ts1 + 3 * 3600) // 3600
H2 = (ts2 + 3 * 3600) // 3600
ch = {c: (df[c].values[1:] != df[c].values[:-1])[same] for c in ["f1", "f2", "f3", "f4", "f5"]}
print(f"пар последовательных показов: {same.sum()}", flush=True)

bins = [0, 60, 300, 900, 1800, 3600, 3 * 3600, 6 * 3600, 12 * 3600, 86400, 2 * 86400, 10 * 86400]
print("\nдоля пар с изменением признака по разрыву во времени (f1 f2 f3 f4 f5), n:")
for a, b in zip(bins[:-1], bins[1:]):
    m = (gap >= a) & (gap < b)
    if m.sum() == 0:
        continue
    print(f"  {a/3600:7.2f}–{b/3600:7.2f} ч  " + "  ".join(f"{ch[c][m].mean():.3f}" for c in ch) + f"   n={m.sum()}")

print("\nразрыв < 30 мин, один и тот же час (не пересекли границу часа): f5 изменился, по часу МСК:")
m0 = (gap < 1800)
for h in range(24):
    m = m0 & (h2 == h) & (H1 == H2)
    mc = m0 & (h2 == h) & (H1 != H2)
    if m.sum() + mc.sum() == 0:
        continue
    print(f"  {h:02d} ч: внутри часа {ch['f5'][m].mean():.4f} (n={m.sum()})   через границу часа {ch['f5'][mc].mean() if mc.sum() else float('nan'):.4f} (n={mc.sum()})")

print("\nразрыв < 6 ч: внутри суток против через полночь (МСК):")
m6 = gap < 6 * 3600
for nm, m in [("внутри суток", m6 & (d1 == d2)), ("через полночь", m6 & (d1 != d2))]:
    print(f"  {nm}: " + "  ".join(f"{c} {ch[c][m].mean():.4f}" for c in ch) + f"  n={m.sum()}")
