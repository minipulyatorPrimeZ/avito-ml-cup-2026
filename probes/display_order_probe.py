"""Как показывали ленты val: в порядке ранкера (перемешаны только в файле) или в случайном порядке?
Подпись обрезки «у последнего клика» в ленте ранкера: CTR высок вверху И подскакивает в самом низу порядка ранкера (последний показанный).
Сравниваем CTR по относительному месту в предсказанном порядке ранкера (голова ранкера, prod) в:
  train, ленты ранкера (q < 0.5) — OOF 32 файлов; там же по настоящему pos;
  train, случайные ленты (q > 0.9) — OOF;
  val — prod/val_pred.parquet.
Если у val есть подскок внизу как у лент ранкера — val показан в порядке ранкера."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RUN = Path(r"D:\avitoTech\competition\runs\nn_pair12_imlp_s45")
TR = Path(r"D:\avitoTech\competition\competition\train\impressions")
z = np.load(r"D:\avitoTech\feats\rnd.npz")
q = pd.Series(z["q"], index=z["feed_id"])
fr = []
for f in sorted(glob.glob(str(RUN / "oof_train" / "*.parquet"))):
    o = pq.read_table(f).to_pandas()
    t = pq.read_table(TR / Path(f).name, columns=["feed_id", "item_id", "target", "pos"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    a = pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), np.diff(off)),
                      "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(),
                      "y": t.column("target").combine_chunks().flatten().to_numpy() > 0,
                      "pos": t.column("pos").combine_chunks().flatten().to_numpy()})
    a = a.drop_duplicates(["feed_id", "item_id"], keep=False)
    o = o.drop_duplicates(["feed_id", "item_id"], keep=False).rename(columns={"score": "rel"})
    fr.append(a.merge(o, on=["feed_id", "item_id"], how="inner"))
tr = pd.concat(fr, ignore_index=True)
tr["q"] = q.reindex(tr.feed_id).values
v = pq.read_table(RUN / "prod" / "val_pred.parquet").to_pandas().rename(columns={"score": "prod"})
v["y"] = v.target > 0
vr = pq.read_table(RUN / "val_pred.parquet", columns=["feed_id", "item_id", "score"]).to_pandas().rename(columns={"score": "rel"})
v = v.merge(vr, on=["feed_id", "item_id"])


def curve(d, col, asc):
    d = d.copy()
    d["L"] = d.groupby("feed_id").y.transform("size")
    d = d[d.L >= 20]
    r = d.groupby("feed_id")[col].rank(ascending=asc, method="first") - 1
    d["u"] = r / (d.L - 1)
    d["dec"] = np.minimum((d.u * 10).astype(int), 9)
    last = d.u == 1.0
    first = d.u == 0.0
    c = d.groupby("dec").y.mean()
    return " ".join(f"{x:.4f}" for x in c.values) + f" | первый {d.y[first].mean():.3f}, последний {d.y[last].mean():.3f} (лент {d.feed_id.nunique()})"


print("CTR по децилям относительного места (0 = верх), ленты ≥ 20 кандидатов; + CTR первого и последнего места", flush=True)
rk = tr[tr.q < 0.5]
rn = tr[tr.q > 0.9]
print(f"train ранкер, настоящий pos:      {curve(rk, 'pos', True)}", flush=True)
print(f"train ранкер, предсказанный prod: {curve(rk, 'prod', False)}", flush=True)
print(f"train случайные, настоящий pos:   {curve(rn, 'pos', True)}", flush=True)
print(f"train случайные, prod:            {curve(rn, 'prod', False)}", flush=True)
print(f"val, prod:                        {curve(v, 'prod', False)}", flush=True)
print(f"train случайные, rel:             {curve(rn, 'rel', False)}", flush=True)
print(f"val, rel:                         {curve(v, 'rel', False)}", flush=True)
