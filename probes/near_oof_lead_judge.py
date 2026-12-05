"""Судья для БЛИЖНИХ сетей с каналом будущего: OOF-предсказания на 32 файлах train, которых сеть не видела (--exclude-dir).
Случайные ленты (q > 0.9); будущее у строк — до конца непрерывного куска (дни 0–8 → конец 14.09, 11–13 → конец 19.09), поток lead_rnd (как у сети при OOF).
Дни 11 / 12 / 13 — аналоги 27 / 28 / 29.09 привата; дни 6–8 — то же внутри первого куска. Парно: nn_pair12_lead_s49 против nn_pair12_imlp_s45 / s47 (без канала).
Сети видели те же дни в других файлах — это не «будущее», но для парного сравнения с каналом и без него честно."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
TR = Path(r"D:\avitoTech\competition\competition\train\impressions")
z = np.load(r"D:\avitoTech\feats\rnd.npz")
q = pd.Series(z["q"], index=z["feed_id"])
LEAD = sys.argv[1].split(",") if len(sys.argv) > 1 else ["nn_pair12_lead_s49"]
BASE = sys.argv[2].split(",") if len(sys.argv) > 2 else ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]
files = sorted(Path(p).name for p in glob.glob(str(R / LEAD[0] / "oof_train" / "*.parquet")))
lab = []
for fn in files:
    t = pq.read_table(TR / fn, columns=["feed_id", "timestamp", "item_id", "target"])
    off = t.column("item_id").combine_chunks().offsets.to_numpy()
    ln = np.diff(off)
    lab.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), ln),
                             "item_id": t.column("item_id").combine_chunks().flatten().to_numpy(),
                             "y": (t.column("target").combine_chunks().flatten().to_numpy() > 0).astype(np.int8),
                             "day": np.repeat((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702, ln)}))
lab = pd.concat(lab, ignore_index=True)
lab = lab[q.reindex(lab.feed_id).values > 0.9].drop_duplicates(["feed_id", "item_id"], keep=False)
print(f"случайных лент q>0.9 в {len(files)} OOF-файлах: {lab.feed_id.nunique()}; по дням: " +
      ", ".join(f"{d}: {n}" for d, n in lab.groupby("day").feed_id.nunique().items()), flush=True)


def pf(run):
    o = pd.concat([pq.read_table(R / run / "oof_train" / fn, columns=["feed_id", "item_id", "score"]).to_pandas() for fn in files])
    o = o.drop_duplicates(["feed_id", "item_id"], keep=False)
    m = lab.merge(o, on=["feed_id", "item_id"], how="inner").sort_values(["feed_id", "item_id"])
    g = m.groupby("feed_id").score
    m["z"] = (m.score - g.transform("mean")) / (g.transform("std") + 1e-9)
    return m.set_index(["feed_id", "item_id"])


M = {r: pf(r) for r in LEAD + BASE}
idx = M[LEAD[0]].index
for r in M:
    idx = idx.intersection(M[r].index)
y = M[LEAD[0]].loc[idx, "y"].values
fid = idx.get_level_values(0).values
dd = M[LEAD[0]].loc[idx, "day"].values


def nd(s):
    f, v = ndcg_per_feed(fid, s, y)
    return pd.Series(v, index=f)


fday = pd.Series(dd, index=fid).groupby(level=0).first()
zl = sum(M[r].loc[idx, "z"].values for r in LEAD) / len(LEAD)
zb = sum(M[r].loc[idx, "z"].values for r in BASE) / len(BASE)
d = nd(zl) - nd(zb)
dayf = fday.reindex(d.index).values
print(f"{'+'.join(LEAD)} − {'+'.join(BASE)} (z-средние): все {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
for lo, hi, nm in ((0, 5, "дни 0–5 (будущего ≥ 3 дн.)"), (6, 8, "дни 6–8 (будущего 0–3 дн.)"), (11, 11, "д11 ≈ 27.09"), (12, 12, "д12 ≈ 28.09"), (13, 13, "д13 ≈ 29.09")):
    mk = (dayf >= lo) & (dayf <= hi)
    print(f"  {nm:28s} {d[mk].mean():+.4f} ± {d[mk].std() / np.sqrt(mk.sum()):.4f} (лент {mk.sum()})")
for r in BASE:
    dr = nd(sum(M[x].loc[idx, "z"].values for x in LEAD) / len(LEAD)) - nd(M[r].loc[idx, "z"].values)
    print(f"  к {r}: {dr.mean():+.4f} ± {dr.std() / np.sqrt(len(dr)):.4f}")
