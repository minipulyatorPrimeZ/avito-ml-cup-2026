"""E9: «приор показа»: сдвиг δ·has поверх бленда far_leadr (2 сида) и far_lead: val2 q>0.9 (поток случайных лент, окна как у сети) и val «свой день»."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, "D:/avitoTech/competition")
from common import ndcg_per_feed
R = "D:/avitoTech/competition/runs/"; W = np.array([2., 6, 24, 48, 96])
def load(path, runs):
    C = dict(np.load(path)); fid, item = C["fid"], C["item"]; o = np.lexsort((item, fid)); keyc = fid[o]*(1 << 32) + item[o]; zs = 0
    for r, fn in runs:
        t = pq.read_table(R + r + "/" + fn, columns=["feed_id", "item_id", "score"]).to_pandas()
        g = t.groupby("feed_id").score; z = ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).values
        kp = t.feed_id.values.astype(np.int64)*(1 << 32) + t.item_id.values.astype(np.int64); op = np.argsort(kp); j = np.searchsorted(kp[op], keyc)
        zz = np.empty(len(fid), np.float32); zz[o] = z[op][j]; zs = zs + zz
    return C, zs/len(runs)
for nm, path, fn, endf in [("val2 q>0.9, поток случайных лент", "D:/avitoTech/tmp/fable/cache/ee2_val2.npz", "val2_pred_rnd.parquet", lambda d: np.full_like(d, 13)),
                           ("val, свой день", "D:/avitoTech/tmp/fable/cache/ee5_val.npz", "val_pred.parquet", lambda d: d)]:
    C, zr = load(path, [("far_leadr", fn), ("far_leadr_s22", fn)]); _, zl = load(path, [("far_lead", fn), ("far_lead_s22", fn)])
    day = (C["ts"] + 3*3600)//86400 - 20702; h = np.minimum(((endf(day) + 20702 + 1)*86400 - 3*3600 - C["ts"])/3600.0, 96.0)
    j = np.searchsorted(W, h, side="right") - 1; hw = np.where(j >= 0, W[np.maximum(j, 0)], 0.0); has = (C["FD"][:, 0] <= hw)
    d1 = C["FV"][:, 0]
    print(f"\n{nm}: has {has.mean():.3f}; сдвиг z (lead − leadr): has {np.mean(zl[has] - zr[has]):+.3f}, нет {np.mean(zl[~has] - zr[~has]):+.3f}; "
          f"Δ≤0: {np.mean((zl - zr)[has & (d1 <= 1e-6)]):+.3f}, Δ>0: {np.mean((zl - zr)[has & (d1 > 1e-6)]):+.3f}")
    zi = np.load("D:/avitoTech/feats/istats.npz"); it = C["item"]; L = len(zi["item_n_A"]); ii = np.minimum(it, L - 1)
    ntr = zi["item_n_A"][ii] + zi["item_n_B"][ii] + (zi["item_n_C"][ii] if "val," in nm else 0); cold = (ntr <= 0) | (it >= L)
    fs, n0 = ndcg_per_feed(C["fid"], zr, C["y"])
    print(f"  сдвиг z leadr − imlp не считаем; холодных среди has {cold[has].mean():.3f}")
    for dlt in (-0.4, -0.2, -0.1, 0.1):
        _, n1 = ndcg_per_feed(C["fid"], zr + dlt*(has & cold), C["y"]); x = n1 - n0
        _, n2 = ndcg_per_feed(C["fid"], zr + dlt*(has & ~cold), C["y"]); x2 = n2 - n0
        print(f"  δ {dlt:+.1f}: leadr + δ·has·холодный: {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f} | leadr + δ·has·знакомый: {x2.mean():+.4f} ± {x2.std()/np.sqrt(len(x2)):.4f}")
