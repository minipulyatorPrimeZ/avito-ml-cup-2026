# Разведка судей на OOF: кривая просмотра, IPS-NDCG, согласие с R (случайные ленты OOF) и V (val).
import numpy as np, sys
np.set_printoptions(linewidth=250, precision=4, suppress=True)
C = r"D:/avitoTech/tmp/fable/cache/"
z = np.load(C + "i_pos.npz"); nets = [str(x) for x in z["nets"]]; K = len(nets)
n = z["n"]; q = z["q"]; ts = z["ts"]; uid = z["uid"]; pg = z["pg"]; ppos = z["ppos"].astype(int); rk = z["rk"]; maxpos = z["maxpos"]
day = (ts + 3 * 3600) // 86400 - 20702
F = len(n); npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = cum[npos]
print("лент", F, "без позитива", (npos == 0).sum(), "q>0.9:", (q > 0.9).sum(), "q<0.1:", (q < 0.1).sum(), "0.1-0.5:", ((q >= 0.1) & (q < 0.5)).sum(), "0.5-0.9:", ((q >= 0.5) & (q <= 0.9)).sum())
print("длина: случайные медиана", np.median(n[q > 0.9]), "ранкер", np.median(n[q < 0.1]), "кликов/ленту", npos[q > 0.9].mean(), npos[q < 0.1].mean())
# --- кривая просмотра по случайным лентам: ctr = a(pos-bin) * c(место от конца) ---
allpos = z["allpos"].astype(int); ally = z["ally"]; allg = z["allg"]
edges = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
def fit_curve(mask_feed, label):
    m = mask_feed[allg]; pb = np.searchsorted(edges, allpos[m], side="right") - 1
    fe = np.minimum(maxpos[allg[m]] - allpos[m], 6)      # место от конца (по pos), 6 = «далеко»
    yy = ally[m].astype(float); nb = len(edges) - 1
    a = np.ones(nb); c = np.ones(7)
    for _ in range(50):
        a = np.bincount(pb, yy, nb) / np.bincount(pb, c[fe], nb)
        c = np.bincount(fe, yy, 7) / np.bincount(fe, a[pb], 7); c /= c[6]
    raw = np.bincount(pb, yy, nb) / np.bincount(pb, minlength=nb)
    print(label, "кликов", int(yy.sum())); print("  pos-бины ", edges[:-1]); print("  сырой CTR", raw); print("  a(pos)/a0", a / a[0]); print("  c(от конца 0..6)", c)
    return a / a[0], raw / raw[0]
eR, eRraw = fit_curve(q > 0.9, "случайные q>0.9")
eK, eKraw = fit_curve(q < 0.1, "ранкер q<0.1")
np.savez(C + "i_curve.npz", edges=edges, e=eR, eraw=eRraw)
pbin = np.searchsorted(edges, ppos, side="right") - 1
disc = 1.0 / np.log2(rk + 2.0)                      # K x P
def judge(w_click, a_feed, mask):
    """самонормированный IPS-NDCG; возвращает значения по сетям и вклад по лентам (K x F) для ошибок"""
    num = np.zeros((K, F))
    for k in range(K): num[k] = np.bincount(pg, w_click * disc[k], F)
    num /= np.maximum(idcg, 1e-9)
    den = np.bincount(pg, w_click, F) / np.maximum(npos, 1)
    a = a_feed * mask
    D = (a * den).sum()
    return (num * a).sum(1) / D, num * a / D * F     # вклад: среднее по F = значение
def se_pair(contrib, ia, ib):
    d = contrib[ia].mean(0) - contrib[ib].mean(0) if np.ndim(ia) else contrib[ia] - contrib[ib]
    return d.mean(), d.std() / np.sqrt(F)
one = np.ones(len(pg)); af = np.ones(F)
L = np.load(C + "i_len.npz"); lb = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]
def len_w(mask, target):
    h = np.histogram(target, lb)[0] / len(target); b = np.searchsorted(lb, n, side="right") - 1
    hs = np.bincount(b[mask], minlength=len(lb) - 1) / mask.sum()
    return (h / np.maximum(hs, 1e-9))[b]
rnd = q > 0.9; rkr = q < 0.5; allm = np.ones(F, bool)
J = {}
J["R  случ. q>0.9"] = judge(one, af, rnd)
J["Rt случ.+длины test"] = judge(one, len_w(rnd, L["test_ln"]), rnd)
J["B  все, без попр."] = judge(one, af, allm)
J["K0 ранкер без попр."] = judge(one, af, rkr)
J["K1 ранкер IPS"] = judge(1 / eR[pbin], af, rkr)
J["K1r ранкер IPS сырой"] = judge(1 / eRraw[pbin], af, rkr)
J["K2 ранкер IPS^2"] = judge(1 / eR[pbin] ** 2, af, rkr)
J["K1t IPS+длины test"] = judge(1 / eR[pbin], len_w(rkr, L["test_ln"]), rkr)
J["K0t без IPS+длины test"] = judge(one, len_w(rkr, L["test_ln"]), rkr)
J["A1t все IPS(1-q)+длины"] = judge(1 / eR[pbin] ** (1 - q[pg]), len_w(allm, L["test_ln"]), allm)
# val
v = np.load(C + "i_vpos.npz"); vn = v["n"]; vF = len(vn); vnp = np.bincount(v["pg"], minlength=vF); vid = cum[vnp]
vnum = np.zeros((K, vF))
for k in range(K): vnum[k] = np.bincount(v["pg"], 1.0 / np.log2(v["rk"][k] + 2.0), vF) / vid
V = vnum.mean(1); vday = v["day"]
print("\nсеть                     val     д16     д18   | " + " | ".join(f"{k[:9]:9s}" for k in J))
for k in range(K):
    print(f"{nets[k]:22s} {V[k]:.5f} {vnum[k][vday == 16].mean():.5f} {vnum[k][vday == 18].mean():.5f} | " + " | ".join(f"{J[j][0][k]:9.5f}" for j in J))
# шум пары одиночных сетей и согласие между судьями
def pair_se(contrib, Fn):
    s = []
    for a in range(K):
        for b in range(a + 1, K):
            d = contrib[a] - contrib[b]; s.append(d.std() / np.sqrt(Fn))
    return np.median(s)
print("\nмедианная ошибка пары одиночных сетей: val %.5f" % pair_se(vnum, vF))
Vc = V - V.mean()
core = [i for i, x in enumerate(nets) if x not in ("nn_oof", "nn_aux_e8b", "near_w2_base", "near_w2_lag")]
for j in J:
    val, con = J[j]; se = pair_se(con, F); x = val - val.mean()
    out = f"{j:24s} шум пары {se:.5f} |"
    for nm, yv, ycon, Fn in (("val", V, vnum, vF), ("R", J["R  случ. q>0.9"][0], J["R  случ. q>0.9"][1], F)):
        for tag, ii in (("все", list(range(K))), ("ядро", core)):
            xx = x[ii] - x[ii].mean(); yy = yv[ii] - yv[ii].mean()
            b = (xx * yy).sum() / (xx * xx).sum(); res = yy - b * xx
            # ожидаемый шум остатка: шум y (центрированного) + b * шум x
            yc = ycon[ii] - ycon[ii].mean(0); sy = yc.std(1) / np.sqrt(Fn)
            xc = con[ii] - con[ii].mean(0); sx = xc.std(1) / np.sqrt(F)
            exp = np.sqrt((sy ** 2 + (b * sx) ** 2).mean()) if nm == "val" else np.sqrt((sy ** 2).mean())
            out += f" {nm}/{tag}: corr {np.corrcoef(xx, yy)[0, 1]:.3f} накл {b:.2f} ост {res.std():.5f} (шум {exp:.5f}) |"
    print(out)
np.savez(C + "i_j.npz", nets=np.array(nets), V=V, **{("J%d" % i): J[j][0] for i, j in enumerate(J)})
