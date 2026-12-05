# -*- coding: utf-8 -*-
"""k2: поправка z + lam * g(near) поверх бленда сетей на судье K (ленты ранкера 32 OOF-файлов) и R; подбор lam на половине файлов.
  python k2_eval.py [сети через запятую]      по умолчанию 4 сети с башней (s45, s47, s46, s48)"""
import os, sys, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import j_lib as L
t0 = time.time()
SEQ = Path(r"D:\avitoTech\feats\covis_seq\train"); TR = Path(r"D:\avitoTech\competition\competition\train\impressions")
C = Path(r"D:\avitoTech\tmp\fable\cache")
nets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47", "nn_cv_imlp_s46", "nn_cv_imlp_s48"]
key = L.base["key"]; files = [str(x) for x in L.base["files"]]
cf = C / "k_feat_oof.npz"
if cf.exists():
    z = np.load(cf); X = z["X"]; ffile = z["ffile"]
else:
    X = np.zeros((len(key), 6), np.float32)       # near, far, near10, max near, max far, пар
    ffile = np.zeros(L.F, np.int16); fkey = key[L.start] >> 32
    for k, fn in enumerate(files):
        t = pq.read_table(TR / fn, columns=["feed_id", "item_id"])
        it = t.column("item_id").combine_chunks(); ln = np.diff(it.offsets.to_numpy())
        fid = np.repeat(t.column("feed_id").to_numpy(), ln).astype(np.int64); iid = it.flatten().to_numpy().astype(np.int64)
        zz = np.load(SEQ / (fn + ".npz")); ptr = zz["ptr"]; ev = zz["ev"]
        assert len(ptr) == len(iid) + 1
        vn = np.expm1(zz["vn"].astype(np.float64)) / 1000; vf = np.expm1(zz["vf"].astype(np.float64)) / 1000
        cid = np.repeat(np.arange(len(iid)), np.diff(ptr))
        f = np.zeros((len(iid), 6), np.float32)
        f[:, 0] = np.bincount(cid, vn, len(iid)); f[:, 1] = np.bincount(cid, vf, len(iid)); f[:, 2] = np.bincount(cid, vn * (ev < 10), len(iid))
        np.maximum.at(f[:, 3], cid, vn); np.maximum.at(f[:, 4], cid, vf); f[:, 5] = np.diff(ptr)
        kk = fid * (1 << 32) + iid
        j = np.searchsorted(key, kk); j[j >= len(key)] = 0; ok = key[j] == kk
        X[j[ok]] = f[ok]
        jf = np.searchsorted(fkey, t.column("feed_id").to_numpy().astype(np.int64)); jf[jf >= L.F] = 0
        ffile[jf[fkey[jf] == t.column("feed_id").to_numpy()]] = k
    np.savez(cf, X=X, ffile=ffile)
print("признаки", X.shape, round(time.time() - t0), flush=True)
gid, day, y = L.gid, L.day, L.y
near, far, near10, mxn, mxf = (X[:, i].astype(np.float64) for i in range(5))
anyl = (near + far) > 0
zb = L.bl(nets) / len(nets)
# --- покрытие и калибровка (ленты ранкера и случайные)
e = np.exp(zb - np.maximum.reduceat(zb, L.start)[gid]); p = e / np.add.reduceat(e, L.start)[gid]
p = p * L.npos[gid]          # ожидание кликов: softmax ансамбля * число кликов ленты
print("=== покрытие и факт/ожидание по ансамблю (ожидание = softmax z * число кликов ленты)")
for nm, fm in [("дни 5–8, ранкер", (day >= 5) & (day <= 8) & L.rkr), ("дни 11–13, ранкер", (day >= 11) & L.rkr), ("дни 11–13, случайные", (day >= 11) & L.rnd), ("дни 0–4 (должно быть 0)", day <= 4)]:
    m = fm[gid]; yy = y[m] > 0
    s = f"{nm:24s} строк {m.sum():>9,}: связь {anyl[m].mean():.3f} (позитивы {anyl[m][yy].mean():.3f}), near {(near[m] > 0).mean():.3f} (позитивы {(near[m] > 0)[yy].mean():.3f})"
    for gn, gm in [("нет", ~anyl), ("far", anyl & (near == 0)), ("near", near > 0)]:
        mm = m & gm
        if mm.sum() and p[mm].sum() > 0:
            s += f" | {gn} {y[mm].sum() / p[mm].sum():.3f}"
    print(s, flush=True)
d0 = L.disc(zb)
half = (ffile % 2 == 0)         # половины по файлам (16 + 16)
G = {"д11–13": day >= 11, "д5–8": (day >= 5) & (day <= 8), "все": np.ones(L.F, bool)}


def rep(name, s):
    dd = L.disc(s) - d0
    out = {}
    row = f"{name:44s}"
    for g, gm in G.items():
        out[g] = L.K(dd, gm); row += f" K {g} {L.fmt(out[g])} |"
    out["A"] = L.K(dd, G["д11–13"] & half); out["B"] = L.K(dd, G["д11–13"] & ~half)
    out["R"] = L.Rj(dd, day >= 5); out["RA"] = L.Rj(dd, (day >= 5) & half); out["RB"] = L.Rj(dd, (day >= 5) & ~half)
    row += f" K д11–13 A {out['A'][0]:+.5f} B {out['B'][0]:+.5f} | R д≥5 {L.fmt(out['R'])}"
    print(row, f"[{time.time() - t0:.0f}s]", flush=True)
    return out


print("=== поправки (разность к бленду", "+".join(nets), ")")
fam = {
    "log1p(50·near)": lambda lam: zb + lam * np.log1p(50 * near),
    "log1p(50·(near+far/3))": lambda lam: zb + lam * np.log1p(50 * (near + far / 3)),
    "log1p(50·near10)": lambda lam: zb + lam * np.log1p(50 * near10),
    "log1p(50·max near)": lambda lam: zb + lam * np.log1p(50 * mxn),
    "[near>0]": lambda lam: zb + lam * (near > 0),
    "log1p(50·far)": lambda lam: zb + lam * np.log1p(50 * far),
}
lams = [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45]
res = {}
for fn, f in fam.items():
    for lam in lams:
        res[(fn, lam)] = rep(f"{fn}, lam {lam}", f(lam))
print("=== вне подбора: lam (и вид поправки) выбираются на одной половине файлов по K д11–13, оценка на другой")
for scope, keys in [("только log1p(50·near)", [k for k in res if k[0] == "log1p(50·near)"]), ("все виды", list(res))]:
    ka = max(keys, key=lambda k: res[k]["A"][0]); kb = max(keys, key=lambda k: res[k]["B"][0])
    ea, eb = res[ka]["B"], res[kb]["A"]
    est = (ea[0] + eb[0]) / 2; se = np.sqrt(ea[1] ** 2 + eb[1] ** 2) / 2
    ra, rb = res[ka]["RB"], res[kb]["RA"]
    print(f"{scope:24s}: выбор на A -> {ka} -> на B {L.fmt(ea)}; выбор на B -> {kb} -> на A {L.fmt(eb)};  K д11–13 вне подбора {est:+.5f} ± {se:.5f};  R вне подбора {(ra[0] + rb[0]) / 2:+.5f} ± {np.sqrt(ra[1] ** 2 + rb[1] ** 2) / 2:.5f}")
print("сек", round(time.time() - t0))
