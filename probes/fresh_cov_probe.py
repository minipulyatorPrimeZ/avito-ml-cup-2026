"""19.11: свежий covis из историй лент val/test (честно — только ленты раньше текущей). covis-индексы строятся по историям train (до 19.09);
истории лент val/test содержат события 14–29.09 — в т. ч. клики по объявлениям, появившимся после train. Верхняя граница пользы: какая доля
холодных кандидатов (нет в P3) встречается в истории хотя бы одной более ранней ленты val/test (другого пользователя), и какая доля холодных позитивов val.
Для каждого товара — самое раннее время ленты val/test, в истории которой он есть (событие было до этого времени)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
CV = Path(r"D:\avitoTech\feats\covis_nn")
first = {}
rows = []
for split in ("val", "test"):
    for f in parts(D, split):
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id"] + (["target"] if split == "val" else []))
        ts = t.column("timestamp").to_numpy().astype(np.int64)
        h = t.column("history__item_id").combine_chunks()
        hl = pc.fill_null(pc.list_value_length(h), 0).to_numpy(zero_copy_only=False)
        hi = h.flatten().to_numpy()
        hts = np.repeat(ts, hl)
        df = pd.DataFrame({"i": hi, "t": hts}).groupby("i").t.min()
        for k, v in df.items():
            o = first.get(k)
            if o is None or v < o:
                first[k] = v
        it = t.column("item_id").combine_chunks()
        n = np.diff(it.offsets.to_numpy())
        x3 = np.load(CV / split / (Path(f).name + ".npz"))["x3"]
        tg = t.column("target").combine_chunks().flatten().to_numpy() if split == "val" else np.zeros(int(n.sum()))
        rows.append(pd.DataFrame({"split": split, "feed_id": np.repeat(t.column("feed_id").to_numpy(), n), "ts": np.repeat(ts, n),
                                  "item": it.flatten().to_numpy(), "cold": x3[:, 2] == 0, "y": tg > 0}))
    print(split, "готово", flush=True)
R = pd.concat(rows, ignore_index=True)
fs = pd.Series(first)
R["first"] = fs.reindex(R.item.values).values
R["past"] = R["first"] < R["ts"]  # товар уже был в истории более ранней ленты val/test
R["any"] = R["first"].notna()
R["day"] = (R.ts + 3 * 3600) // 86400 - 20702
for (sp, d), g in R.groupby(["split", "day"]):
    c = g[g.cold]
    s = f"{sp} д{d}: кандидатов {len(g)}, холодных {g.cold.mean():.3f}; из холодных в прошлых историях val/test {c.past.mean():.3f} (в любых {c['any'].mean():.3f})"
    if sp == "val":
        cp = c[c.y]
        s += f"; холодных позитивов {len(cp)}, из них в прошлых историях {cp.past.mean():.3f}; холодных негативов в прошлых {c[~c.y].past.mean():.3f}"
    print(s, flush=True)
