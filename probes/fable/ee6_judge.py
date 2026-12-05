"""E3: бленды 2 сидов на val2 q>0.9 (как на паблике): lead / leadr / imlp по дням, sd парных разностей -> шум паблика."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs" + "\\"
m = np.load(r"D:\avitoTech\val2\meta.npz"); meta = pd.DataFrame({"q": m["q"], "day": m["day"], "nc": m["ncand"]}, index=m["feed_id"])
def rd(run, fn):
    t = pq.read_table(R + run + "\\" + fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
    return t
def z(t):
    g = t.groupby("feed_id").score; return ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).values
def nd(t, s):
    f, v = ndcg_per_feed(t.feed_id.values, s, t.target.values); return pd.Series(v, index=f)
b1, b2 = rd("far_imlp", "val2_pred.parquet"), rd("far_imlp_s22", "val2_pred.parquet")
S = {"imlp2": z(b1) + z(b2)}
for nm, runs, fn in [("lead2@rnd", ["far_lead", "far_lead_s22"], "val2_pred_rnd.parquet"), ("leadr2@rnd", ["far_leadr", "far_leadr_s22"], "val2_pred_rnd.parquet"),
                     ("lead2@train", ["far_lead", "far_lead_s22"], "val2_pred.parquet")]:
    try: S[nm] = sum(z(rd(r, fn)) for r in runs)
    except Exception as e: print(nm, "нет", e)
ND = {k: nd(b1, v) for k, v in S.items()}
keep = meta.q.reindex(ND["imlp2"].index).values > 0.9; dd = meta.day.reindex(ND["imlp2"].index).values
def rep(nm, x):
    s = f"{nm:28s} {x[keep].mean():+.4f} ± {x[keep].std()/np.sqrt(keep.sum()):.4f} sd {x[keep].std():.4f} |"
    for d in (11, 12, 13):
        mm = keep & (dd == d); s += f" д{d} {x[mm].mean():+.4f} ± {x[mm].std()/np.sqrt(mm.sum()):.4f} (sd {x[mm].std():.3f})"
    print(s)
for a, b in [("lead2@rnd", "imlp2"), ("leadr2@rnd", "imlp2"), ("lead2@train", "imlp2"), ("leadr2@rnd", "lead2@rnd"), ("leadr2@rnd", "lead2@train")]:
    if a in ND: rep(f"{a} − {b}", (ND[a] - ND[b]).values)

import glob
tf = sorted(glob.glob("D:/avitoTech/competition/competition/test/impressions/*.parquet"))
T = pd.concat([pq.read_table(f, columns=["feed_id", "timestamp", "user_id"]).to_pandas().assign(nc=np.diff(pq.read_table(f, columns=["item_id"]).column("item_id").combine_chunks().offsets.to_numpy())) for f in tf])
T = T.sort_values("timestamp"); last = ~T.duplicated("user_id", keep="last") | (T.user_id == 0)
T = T[last]; T["day"] = (T.timestamp + 3*3600)//86400 - 20702
cut = (20702 + 21)*86400 - 3*3600 + 11*3600 + 32*60
pub = T.timestamp < cut
print("последних лент test:", len(T), "паблик", pub.sum(), "| ncand медиана паблик", T.nc[pub].median(), "приват", T.nc[~pub].median())
edges = np.array([0, 15, 25, 40, 60, 80, 110, 150, 210, 300, 100000])
nc = meta.nc.reindex(ND["imlp2"].index).values
def rw(x, mask, tnc):
    hb = np.histogram(tnc, edges)[0]/len(tnc); b = np.digitize(nc[mask], edges) - 1
    hv = np.bincount(b, minlength=len(edges) - 1)/mask.sum(); w = (hb/np.maximum(hv, 1e-9))[b]; w = w/w.sum()
    mu = (w*x[mask]).sum(); se = np.sqrt((w*w*(x[mask] - mu)**2).sum()); return mu, se, 1/(w*w).sum()
segs = {"паблик (д11 под длины паблика)": [(11, T.nc[pub].values, 1.0)],
        "приват (д11/12/13 = 27.09 после 11:32 / 28.09 / 29.09)": [(11, T.nc[~pub & (T.day == 21)].values, None), (12, T.nc[T.day == 22].values, None), (13, T.nc[T.day == 23].values, None)]}
npr = (~pub).sum()
for sn, parts_ in segs.items():
    print(sn)
    for a, b in [("lead2@rnd", "imlp2"), ("leadr2@rnd", "imlp2"), ("lead2@train", "imlp2"), ("leadr2@rnd", "lead2@rnd")]:
        x = (ND[a] - ND[b]).values; tot, var, det = 0, 0, []
        for d, tnc, wt in parts_:
            wt = wt if wt is not None else len(tnc)/npr
            mu, se, neff = rw(x, keep & (dd == d), tnc); tot += wt*mu; var += (wt*se)**2; det.append(f"д{d} {mu:+.4f} ± {se:.4f} (вес {wt:.2f}, n_eff {neff:.0f})")
        print(f"  {a} − {b}: {tot:+.4f} ± {np.sqrt(var):.4f} | " + "; ".join(det))
