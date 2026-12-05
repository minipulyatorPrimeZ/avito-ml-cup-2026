"""E8: отклик сетей на признаки будущего в test (без меток): сдвиг z-score относительно башни у строк с показом/без, по знаку Δf5 первого показа."""
import glob, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
R = "D:/avitoTech/competition/runs/"
W = np.array([2., 6, 24, 48, 96])
rows = []
for f in sorted(glob.glob("D:/avitoTech/competition/competition/test/impressions/*.parquet")):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id"])
    iv = t.column("item_id").combine_chunks(); ln = np.diff(iv.offsets.to_numpy())
    z = np.load("D:/avitoTech/feats/lead/test/" + os.path.basename(f) + ".npz"); nr = int(ln.sum())
    n = np.zeros((nr, 5), np.float32); n[z["idx"]] = z["n"]; d1 = np.zeros(nr, np.float32); d1[z["idx"]] = z["d51"]
    rows.append(pd.DataFrame({"feed_id": np.repeat(t.column("feed_id").to_numpy(), ln), "item_id": iv.flatten().to_numpy(), "ts": np.repeat(t.column("timestamp").to_numpy(), ln),
                              "n2": n[:, 0], "n6": n[:, 1], "n24": n[:, 2], "n48": n[:, 3], "d1": d1}))
T = pd.concat(rows, ignore_index=True)
av = ((20702 + 23 + 1)*86400 - 3*3600 - T.ts.values)/3600.0; j = np.searchsorted(W, np.minimum(av, 96), side="right") - 1
N = T[["n2", "n6", "n24", "n48"]].values; T["n"] = np.where(j >= 0, N[np.arange(len(T)), np.clip(j, 0, 3)], 0); T["j"] = j
def zb(runs):
    s = 0
    for r in runs:
        p = pq.read_table(R + r + "/submission.parquet").to_pandas(); g = p.groupby("feed_id").score; p["z"] = (p.score - g.transform("mean"))/(g.transform("std") + 1e-9)
        s = s + T.merge(p[["feed_id", "item_id", "z"]], on=["feed_id", "item_id"], how="left").z.values
    return s/len(runs)
zi = zb(["far_imlp", "far_imlp_s22"]); zl = zb(["far_lead", "far_lead_s22"]); zr = zb(["far_leadr", "far_leadr_s22"])
has = T.n.values > 0; d1 = T.d1.values
for nm, m in [("окно 48ч (26–27.09)", T.j.values == 3), ("окно 24ч (28.09)", T.j.values == 2), ("окно 2–6ч (29.09)", (T.j.values >= 0) & (T.j.values <= 1))]:
    print(nm)
    for cn, c in [("нет показа", ~has), ("есть показ", has), ("  Δ>0.01", has & (d1 > 0.01)), ("  0<Δ≤0.01", has & (d1 > 1e-6) & (d1 <= 0.01)), ("  Δ=0", has & (np.abs(d1) <= 1e-6)), ("  −0.01≤Δ<0", has & (d1 < -1e-6) & (d1 >= -0.01)), ("  Δ<−0.01", has & (d1 < -0.01))]:
        mm = m & c
        print(f"  {cn:14s} доля {mm.sum()/m.sum():.3f} | сдвиг z: lead {np.nanmean(zl[mm] - zi[mm]):+.3f}  leadr {np.nanmean(zr[mm] - zi[mm]):+.3f} | sd сдвига lead {np.nanstd(zl[mm] - zi[mm]):.3f} leadr {np.nanstd(zr[mm] - zi[mm]):.3f}")
print("corr(z lead, z leadr) =", np.corrcoef(np.nan_to_num(zl), np.nan_to_num(zr))[0, 1], "corr(lead, imlp) =", np.corrcoef(np.nan_to_num(zl), np.nan_to_num(zi))[0, 1], "corr(leadr, imlp) =", np.corrcoef(np.nan_to_num(zr), np.nan_to_num(zi))[0, 1])
