# G2: разбавление канала в z-сумме на дальних сетях: val2 q>0.9 (поток случайных лент; полный / cap0 / cap1) и val «свой день»
import sys, itertools, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed
R = r"D:\avitoTech\competition\runs" + "\\"
m = np.load(r"D:\avitoTech\val2\meta.npz"); meta = pd.DataFrame({"q": m["q"], "day": m["day"]}, index=m["feed_id"])
def rd(run, fn):
    t = pq.read_table(R + run + "\\" + fn, columns=["feed_id", "item_id", "target", "score"]).to_pandas().sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
    g = t.groupby("feed_id").score; t["z"] = ((t.score - g.transform("mean"))/(g.transform("std") + 1e-9)).astype(np.float32)
    return t
def stand(name, lfn, bfn, mask_fn):
    L = {s: rd(r, lfn) for s, r in [("L21", "far_leadr"), ("L22", "far_leadr_s22")]}
    B = {s: rd(r, bfn) for s, r in [("B21", "far_imlp"), ("B22", "far_imlp_s22"), ("B23", "far_imlp_s23")]}
    ref = B["B21"]; Z = {k: v.z.values for k, v in {**L, **B}.items()}
    def nd(s):
        f, v = ndcg_per_feed(ref.feed_id.values, s, ref.target.values); return pd.Series(v, index=f)
    keep = mask_fn(nd(Z["B21"]).index)
    def ens(spec):  # spec: dict name->weight
        return nd(sum(w * Z[k] for k, w in spec.items()) / sum(spec.values()))[keep]
    print(f"\n=== {name}: лент {keep.sum()}")
    def cmp(a, b, la):
        x = (ens(a) - ens(b)).values; print(f"  {la:46s} {x.mean():+.4f} ± {x.std()/np.sqrt(len(x)):.4f}")
    e = lambda *ks: {k: 1 for k in ks}
    for k in Z: print(f"  {k}: {ens({k:1}).mean():.5f}", end="")
    print()
    cmp(e("L21"), e("B21"), "1 сеть: L21 − B21")
    cmp(e("L22"), e("B22"), "1 сеть: L22 − B22")
    cmp(e("L21","L22"), e("B21","B22"), "2 из 2: LL − BB")
    cmp(e("L21","B22"), e("B21","B22"), "1 из 2: L21+B22 − BB")
    cmp(e("B21","L22"), e("B21","B22"), "1 из 2: B21+L22 − BB")
    cmp(e("L21","B22","B23"), e("B21","B22","B23"), "1 из 3: L21+B22+B23 − BBB")
    cmp(e("L21","L22","B23"), e("B21","B22","B23"), "2 из 3: L21+L22+B23 − BBB")
    cmp({"L21":2,"B22":1,"B23":1}, e("B21","B22","B23"), "1 из 3 с весом 2: 2·L21+B22+B23 − BBB")
    cmp({"L21":3,"B22":1,"B23":1}, e("B21","B22","B23"), "1 из 3 с весом 3")
    cmp(e("L21","L22","B21","B22","B23"), e("B21","B22","B23"), "добавить 2 L к BBB (2 из 5)")
    cmp(e("L21","L22","B21","B22","B23"), e("L21","L22"), "добавить BBB к LL (5 сетей − LL)")
    cmp(e("L21","L22","B23"), e("L21","L22"), "добавить B23 к LL")
    cmp(e("L21","L22","B21","B22"), e("L21","L22"), "добавить B21+B22 к LL (те же сиды)")
    cmp({"L21":2,"L22":2,"B23":1}, e("L21","L22"), "LL×2 + B23 − LL")
    cmp(e("B21","B22","B23"), e("B21","B22"), "контроль: 3-й сид без канала BBB − BB")
    # лямбда-скан: BBB + lam * (mean L − mean B21,B22)
    base = (Z["B21"] + Z["B22"] + Z["B23"]) / 3; dl = (Z["L21"] + Z["L22"]) / 2 - (Z["B21"] + Z["B22"]) / 2
    b0 = nd(base)[keep]; s = "  λ-скан BBB + λ·(LL − BB): "
    for lam in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        x = (nd(base + lam * dl)[keep] - b0).values; s += f"{lam}: {x.mean():+.4f}  "
    print(s + f"(± ~{x.std()/np.sqrt(len(x)):.4f})")
q9 = lambda idx: (meta.q.reindex(idx).values > 0.9)
stand("val2 q>0.9, поток rnd, всё будущее", "val2_pred_rnd.parquet", "val2_pred.parquet", q9)
stand("val2 q>0.9, д11 (≈27.09)", "val2_pred_rnd.parquet", "val2_pred.parquet", lambda idx: q9(idx) & (meta.day.reindex(idx).values == 11))
stand("val2 q>0.9, cap1, дни 11–12 (≈28.09)", "val2_pred_rnd_c1.parquet", "val2_pred.parquet", lambda idx: q9(idx) & (meta.day.reindex(idx).values <= 12))
stand("val2 q>0.9, cap0 (≈29.09)", "val2_pred_rnd_c0.parquet", "val2_pred.parquet", q9)
stand("val «свой день»", "val_pred.parquet", "val_pred.parquet", lambda idx: np.ones(len(idx), bool))
