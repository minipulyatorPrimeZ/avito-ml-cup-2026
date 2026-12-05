"""E12: диагностические сабмиты «приор показа»: бленд 2 сидов (сумма z-score в ленте) ± δ·has (has — будущий показ товара в окне сети: 2/6/24/48 ч до конца 29.09).
  -> D:/avitoTech/tmp/fable/out/sub_leadr2_has+0.2.parquet, sub_lead2_has-0.2.parquet (feed_id, item_id, score)"""
import glob, os
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
R = "D:/avitoTech/competition/runs/"; W = np.array([2., 6, 24, 48, 96]); OUT = "D:/avitoTech/tmp/fable/out/"; os.makedirs(OUT, exist_ok=True)
rows = []
for f in sorted(glob.glob("D:/avitoTech/competition/competition/test/impressions/*.parquet")):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id"]); iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy())
    z = np.load("D:/avitoTech/feats/lead/test/" + os.path.basename(f) + ".npz"); n = np.zeros((int(ln.sum()), 5), np.float32); n[z["idx"]] = z["n"]
    ts = np.repeat(t.column("timestamp").to_numpy(), ln); av = ((20702 + 23 + 1)*86400 - 3*3600 - ts)/3600.0; j = np.searchsorted(W, np.minimum(av, 96), side="right") - 1
    has = np.where(j >= 0, n[np.arange(len(ts)), np.maximum(j, 0)], 0) > 0
    rows.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), ln), "item_id": iv.flatten().to_numpy(), "has": has}))
T = pd.concat(rows, ignore_index=True)
for name, runs, dlt in [("sub_leadr2_has+0.2", ["far_leadr", "far_leadr_s22"], +0.2), ("sub_lead2_has-0.2", ["far_lead", "far_lead_s22"], -0.2)]:
    s = 0
    for r in runs:
        p = pq.read_table(R + r + "/submission.parquet").to_pandas(); g = p.groupby("feed_id").score; p["z"] = (p.score - g.transform("mean"))/(g.transform("std") + 1e-9)
        m = T.merge(p[["feed_id", "item_id", "z"]], on=["feed_id", "item_id"], how="left"); assert m.z.notna().all(); s = s + m.z.values
    sc = (s + len(runs)*dlt*T.has.values).astype(np.float32)
    tmp = OUT + name + ".tmp"; pq.write_table(pa.table({"feed_id": T.feed_id.values, "item_id": T.item_id.values, "score": sc}), tmp); os.replace(tmp, OUT + name + ".parquet")
    print(name, len(T), "has", T.has.mean())
