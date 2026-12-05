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
# перевзвешивание д11 под длину лент паблика не делаем; печатаем sd -> SE для 8170 лент
x = (ND["leadr2@rnd"] - ND["lead2@rnd"]).values[keep & (dd == 11)]
print(f"SE разности leadr−lead для 8170 лент (sd д11): {x.std()/np.sqrt(8170):.5f}")
# доля лент val2 q>0.9 по числу кандидатов
nc = meta.nc.reindex(ND["imlp2"].index).values
print("кандидатов в ленте val2 q>0.9: медиана", np.median(nc[keep]), "ср.", nc[keep].mean())
for lo, hi in [(0, 40), (40, 80), (80, 160), (160, 1000)]:
    mm = keep & (nc >= lo) & (nc < hi)
    print(f"  ncand {lo}-{hi}: лент {mm.sum()}  leadr−imlp {(ND['leadr2@rnd']-ND['imlp2']).values[mm].mean():+.4f}  lead@rnd−imlp {(ND['lead2@rnd']-ND['imlp2']).values[mm].mean():+.4f}  lead@train−imlp {(ND['lead2@train']-ND['imlp2']).values[mm].mean():+.4f}")
