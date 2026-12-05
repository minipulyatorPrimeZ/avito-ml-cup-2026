# Контрасты групп сетей: val / R / K (IPS + длины test), ошибки с кластером по пользователю; шум сида; чувствительные метрики.
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
C = r"D:/avitoTech/tmp/fable/cache/"
z = np.load(C + "i_pos.npz"); nets = [str(x) for x in z["nets"]]; K = len(nets); ni = {x: i for i, x in enumerate(nets)}
n = z["n"]; q = z["q"]; ts = z["ts"]; uid = z["uid"]; pg = z["pg"]; ppos = z["ppos"].astype(int); rk = z["rk"]
day = (ts + 3 * 3600) // 86400 - 20702
F = len(n); npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = cum[npos]
cv = np.load(C + "i_curve.npz"); edges = cv["edges"]; e = cv["e"]
pbin = np.searchsorted(edges, ppos, side="right") - 1
L = np.load(C + "i_len.npz"); lb = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]
def len_w(mask, target):
    h = np.histogram(target, lb)[0] / len(target); b = np.searchsorted(lb, n, side="right") - 1
    hs = np.bincount(b[mask], minlength=len(lb) - 1) / mask.sum()
    return (h / np.maximum(hs, 1e-9))[b]
def contrib(gain, w_click, a_feed):
    num = np.zeros((K, F))
    for k in range(K): num[k] = np.bincount(pg, w_click * gain[k], F)
    num /= np.maximum(idcg, 1e-9)
    den = np.bincount(pg, w_click, F) / np.maximum(npos, 1)
    return num * a_feed / (a_feed * den).sum() * F
disc = 1.0 / np.log2(rk + 2.0)
rnd = q > 0.9; rkr = q < 0.5
cR = contrib(disc, np.ones(len(pg)), rnd.astype(float))
cK = contrib(disc, 1 / e[pbin], len_w(rkr, L["test_ln"]) * rkr)
cK0 = contrib(disc, np.ones(len(pg)), rkr.astype(float))
# кластер по пользователю (аноним 0 — каждая лента сама по себе)
u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
_, uinv = np.unique(u, return_inverse=True); U = uinv.max() + 1
print("лент", F, "пользователей-кластеров", U)
def ms(d):   # среднее и ошибка с кластером по пользователю
    s = np.bincount(uinv, d, U); return d.mean(), np.sqrt((s ** 2).sum() - s.sum() ** 2 / U) / F
v = np.load(C + "i_vpos.npz"); vn = v["n"]; vF = len(vn); vnp = np.bincount(v["pg"], minlength=vF); vid = cum[vnp]; vday = v["day"]
cV = np.zeros((K, vF))
for k in range(K): cV[k] = np.bincount(v["pg"], 1.0 / np.log2(v["rk"][k] + 2.0), vF) / vid
def g(c, A, B): return c[[ni[x] for x in A]].mean(0) - c[[ni[x] for x in B]].mean(0)
def line(nm, A, B):
    dv = g(cV, A, B); out = f"{nm:34s} val {dv.mean():+.4f} ± {dv.std() / np.sqrt(vF):.4f} (д16 {dv[vday == 16].mean():+.4f}, д18 {dv[vday == 18].mean():+.4f}) |"
    for tag, c in (("R", cR), ("K", cK), ("K0", cK0)):
        m, s = ms(g(c, A, B)); out += f" {tag} {m:+.4f} ± {s:.4f} |"
    dk = g(cK, A, B)
    for lo, hi in ((0, 4), (5, 8), (11, 13)):
        mk = (day >= lo) & (day <= hi); out += f" K д{lo}-{hi} {dk[mk].sum() / mk.sum() * 1:+.4f}"
    print(out)
P12n = ["nn_pair12_s36", "nn_pair12_s37", "nn_pair12_s39"]; P12o = ["nn_pair12_e12", "nn_pair12_s33"]
Tn = ["nn_cv_e12s3", "nn_cv_e12s4"]; To = ["nn_cv_e12s2", "nn_cv_e12", "nn_cv_e16"]
Pi = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]; Ti = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]
print("\n== контрасты (средние NDCG групп одиночных сетей) ==")
line("голова 1.0/3: pair12 новые−старые", P12n, P12o)
line("голова 1.0/3: трансф. новые−старые", Tn, To)
line("башня: pair imlp − pair12 новые", Pi, P12n)
line("башня: трансф. imlp − новые", Ti, Tn)
line("башня: обе архитектуры", Pi + Ti, P12n + Tn)
line("трансф. новые − pair12 новые", Tn, P12n)
line("трансф. imlp − pair imlp", Ti, Pi)
line("эпохи cv e12 − e8", ["nn_cv_e12"], ["nn_cv_e8"])
line("эпохи cv e16 − e12", ["nn_cv_e16"], ["nn_cv_e12"])
line("эпохи pair12 e12 − e8_s35", ["nn_pair12_e12"], ["nn_pair12_e8_s35"])
line("pair24 − pair12 (старые)", ["nn_pair24_e12", "nn_pair24_s34"], P12o)
line("pair24_s38 − pair12 новые", ["nn_pair24_s38"], P12n)
line("covis: cv_e8 − aux_e8b", ["nn_cv_e8"], ["nn_aux_e8b"])
line("канал: lead_s49 − imlp s45,s47", ["nn_pair12_lead_s49"], Pi)
line("ist-lag: w2_lag − w2_base", ["near_w2_lag"], ["near_w2_base"])
print("\n== пары сидов одной настройки ==")
for a, b in (("nn_pair12_s36", "nn_pair12_s37"), ("nn_pair12_s36", "nn_pair12_s39"), ("nn_pair12_s37", "nn_pair12_s39"), ("nn_cv_e12s3", "nn_cv_e12s4"),
             ("nn_pair12_imlp_s45", "nn_pair12_imlp_s47"), ("nn_cv_imlp_s46", "nn_cv_imlp_s48"), ("nn_pair24_e12", "nn_pair24_s34"), ("nn_pair12_e12", "nn_pair12_s33"), ("nn_cv_e12", "nn_cv_e12s2")):
    line(a.replace("nn_", "") + " − " + b.replace("nn_", ""), [a], [b])
# чувствительные метрики: t-статистика контрастов при разных gain
print("\n== t-статистики контрастов для разных gain(rank) на val и на K ==")
gains = {"ndcg": lambda r: 1 / np.log2(r + 2.0), "1/sqrt": lambda r: 1 / np.sqrt(r + 1.0), "-log": lambda r: -np.log2(r + 2.0), "1/log^2": lambda r: 1 / np.log2(r + 2.0) ** 2, "top10": lambda r: (r < 10).astype(float)}
cons = [("голова pair", P12n, P12o), ("голова трансф", Tn, To), ("башня обе", Pi + Ti, P12n + Tn), ("трансф−pair", Tn + Ti, P12n + Pi), ("cv e12−e8", ["nn_cv_e12"], ["nn_cv_e8"]), ("covis", ["nn_cv_e8"], ["nn_aux_e8b"]), ("сид s36−s37", ["nn_pair12_s36"], ["nn_pair12_s37"]), ("сид s45−s47", ["nn_pair12_imlp_s45"], ["nn_pair12_imlp_s47"])]
aK = len_w(rkr, L["test_ln"]) * rkr
for gn, gf in gains.items():
    gv = np.zeros((K, vF)); 
    for k in range(K): gv[k] = np.bincount(v["pg"], gf(v["rk"][k]), vF) / np.maximum(vnp, 1)
    gk = contrib(gf(rk), 1 / e[pbin], aK) if gn == "ndcg" else None
    if gk is None:
        gk = np.zeros((K, F))
        for k in range(K): gk[k] = np.bincount(pg, gf(rk[k]) / e[pbin], F) / np.maximum(npos, 1) * aK
    out = f"{gn:8s}"
    for nm, A, B in cons:
        d = g(gv, A, B); m, s = ms(g(gk, A, B)); out += f" | {nm}: val t={d.mean() / d.std() * np.sqrt(vF):+.1f} K t={m / s:+.1f}"
    print(out)
