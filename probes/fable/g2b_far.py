# G2b: разбавление канала в z-сумме на дальних сетях (val2 q>0.9, поток rnd; полный / cap1 / cap0) — быстрый вариант по кэшу ee2
import sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
C = np.load(r"D:\avitoTech\tmp\fable\cache\ee2_val2.npz"); fid, ts, y, item = C["fid"], C["ts"], C["y"], C["item"]
o = np.lexsort((item, fid)); keyc = fid[o]*(1 << 32) + item[o]; R = r"D:\avitoTech\competition\runs" + "\\"
def rd(r, fn):
    t = pq.read_table(R + r + "\\" + fn, columns=["feed_id", "item_id", "score"]).to_pandas()
    g = t.groupby("feed_id").score; z = ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).values
    kp = t.feed_id.values.astype(np.int64)*(1 << 32) + t.item_id.values.astype(np.int64)
    op = np.argsort(kp); j = np.searchsorted(kp[op], keyc); assert (kp[op][j] == keyc).all()
    zz = np.empty(len(fid), np.float32); zz[o] = z[op][j]; return zz
day = (ts + 3*3600)//86400 - 20702
B = {s: rd(r, "val2_pred.parquet") for s, r in [("B21", "far_imlp"), ("B22", "far_imlp_s22"), ("B23", "far_imlp_s23")]}
for name, suf, sel in (("всё будущее (дни 11–13)", "", day <= 13), ("д11 ≈ 27.09, всё будущее", "", day == 11), ("cap1, дни 11–12 ≈ 28.09", "_c1", day <= 12), ("cap0 ≈ 29.09", "_c0", day <= 13)):
    Z = dict(B); Z["L21"] = rd("far_leadr", f"val2_pred_rnd{suf}.parquet"); Z["L22"] = rd("far_leadr_s22", f"val2_pred_rnd{suf}.parquet")
    fs, ys = fid[sel], y[sel]
    def nd(s): return ndcg_per_feed(fs, s[sel], ys)[1]
    def ens(spec):
        if not isinstance(spec, dict): spec = {k: 1 for k in spec}
        return nd(sum(w*Z[k] for k, w in spec.items())/sum(spec.values()))
    def cmp(la, a, b):
        x = ens(a) - ens(b); print(f"  {la:48s} {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f}", flush=True)
    print(f"\n=== val2 q>0.9, {name}: " + "  ".join(f"{k} {ens([k]).mean():.5f}" for k in Z), flush=True)
    BBB = ["B21", "B22", "B23"]
    cmp("1 сеть: L21 − B21", ["L21"], ["B21"]); cmp("1 сеть: L22 − B22", ["L22"], ["B22"])
    cmp("2 из 2: LL − BB", ["L21", "L22"], ["B21", "B22"])
    cmp("1 из 2: L21+B22 − BB", ["L21", "B22"], ["B21", "B22"]); cmp("1 из 2: B21+L22 − BB", ["B21", "L22"], ["B21", "B22"])
    cmp("1 из 3: L21+B22+B23 − BBB", ["L21", "B22", "B23"], BBB); cmp("2 из 3: L21+L22+B23 − BBB", ["L21", "L22", "B23"], BBB)
    cmp("1 из 3, вес 2: 2·L21+B22+B23 − BBB", {"L21": 2, "B22": 1, "B23": 1}, BBB); cmp("1 из 3, вес 4", {"L21": 4, "B22": 1, "B23": 1}, BBB)
    cmp("добавить LL к BBB (2 из 5)", ["L21", "L22"] + BBB, BBB)
    cmp("добавить BBB к LL (LL+BBB − LL)", ["L21", "L22"] + BBB, ["L21", "L22"])
    cmp("добавить B23 к LL (LL+B23 − LL)", ["L21", "L22", "B23"], ["L21", "L22"])
    cmp("2·LL + B23 − LL", {"L21": 2, "L22": 2, "B23": 1}, ["L21", "L22"])
    cmp("3·LL + BBB − LL", {"L21": 3, "L22": 3, "B21": 1, "B22": 1, "B23": 1}, ["L21", "L22"])
    cmp("контроль: BBB − BB (3-й сид без канала)", BBB, ["B21", "B22"])
    cmp("LL − L21 (2-й сид с каналом)", ["L21", "L22"], ["L21"])
    base = (Z["B21"] + Z["B22"] + Z["B23"])/3; dl = (Z["L21"] + Z["L22"])/2 - (Z["B21"] + Z["B22"])/2; b0 = nd(base); s = "  λ-скан BBB + λ·(LL − BB): "
    for lam in (0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0):
        x = nd(base + lam*dl) - b0; s += f"{lam}: {x.mean():+.4f}  "
    print(s + f"(± {x.std()/np.sqrt(len(x)):.4f})", flush=True)
