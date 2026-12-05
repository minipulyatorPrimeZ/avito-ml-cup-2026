import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
C = r"D:/avitoTech/tmp/fable/cache/"
z = np.load(C + "i_pos.npz"); nets = [str(x) for x in z["nets"]]; K = len(nets); ni = {x: i for i, x in enumerate(nets)}
n = z["n"]; q = z["q"]; ts = z["ts"]; pg = z["pg"]; ppos = z["ppos"].astype(int); rk = z["rk"]
day = (ts + 3 * 3600) // 86400 - 20702
F = len(n); npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = cum[npos]
cv = np.load(C + "i_curve.npz"); edges = cv["edges"]; e = cv["e"]
pbin = np.searchsorted(edges, ppos, side="right") - 1
L = np.load(C + "i_len.npz"); lb = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]
lbin = np.searchsorted(lb, n, side="right") - 1
def len_w(mask, target):
    h = np.histogram(target, lb)[0] / len(target); hs = np.bincount(lbin[mask], minlength=len(lb) - 1) / mask.sum()
    return (h / np.maximum(hs, 1e-9))[lbin]
disc = 1.0 / np.log2(rk + 2.0)
def contrib(w_click, a_feed):
    num = np.zeros((K, F))
    for k in range(K): num[k] = np.bincount(pg, w_click * disc[k], F)
    num /= np.maximum(idcg, 1e-9)
    den = np.bincount(pg, w_click, F) / np.maximum(npos, 1)
    return num * a_feed / (a_feed * den).sum() * F
rnd = q > 0.9; rkr = q < 0.5
print("лент по дням (ранкер q<0.5):", {int(d): int(((day == d) & rkr).sum()) for d in np.unique(day)})
print("лент по дням (случайные):", {int(d): int(((day == d) & rnd).sum()) for d in np.unique(day)})
# 1. уровень: IPS^gamma на лентах ранкера с длинами случайных лент против R
cR = contrib(np.ones(len(pg)), rnd.astype(float)); lvR = cR.mean(1)
aw = len_w(rkr, n[rnd]) * rkr
print("\n1) уровень NDCG (среднее по 24 сетям): R = %.4f ± %.4f" % (lvR.mean(), cR.mean(0).std() / np.sqrt(F)))
for gm in (0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    c = contrib(1 / e[pbin] ** gm, aw); print("   gamma %.2f: K(длины случайных) = %.4f" % (gm, c.mean(1).mean()))
# то же по корзинам длины, gamma=1
c1 = contrib(1 / e[pbin], rkr.astype(float))
print("   по длине (gamma 1): длина / R / K")
for b in range(len(lb) - 1):
    mr = rnd & (lbin == b); mk = rkr & (lbin == b)
    if mr.sum() > 100:
        # самонормировка внутри корзины
        def lev(mask, w):
            num = np.bincount(pg, w * disc.mean(0), F) / np.maximum(idcg, 1e-9); den = np.bincount(pg, w, F) / np.maximum(npos, 1)
            return num[mask].sum() / den[mask].sum()
        print("   %4d-%-5d лент R %5d: R %.4f  K %.4f  K0 %.4f" % (lb[b], lb[b + 1], mr.sum(), lev(mr, np.ones(len(pg))), lev(mk, 1 / e[pbin]), lev(mk, np.ones(len(pg)))))
# 2. согласие с val по подмножествам дней и gamma
v = np.load(C + "i_vpos.npz"); vF = len(v["n"]); vnp = np.bincount(v["pg"], minlength=vF); vid = cum[vnp]
cV = np.zeros((K, vF))
for k in range(K): cV[k] = np.bincount(v["pg"], 1.0 / np.log2(v["rk"][k] + 2.0), vF) / vid
V = cV.mean(1)
sets = {"все": list(range(K)), "без lead": [i for i, x in enumerate(nets) if "lead" not in x],
        "ядро без lead": [i for i, x in enumerate(nets) if x not in ("nn_oof", "nn_aux_e8b", "near_w2_base", "near_w2_lag", "nn_pair12_lead_s49")]}
print("\n2) val ~ K: наклон / остаток / ожидаемый шум остатка")
for nm, dm in (("все дни", np.ones(F, bool)), ("дни 0-4", day <= 4), ("дни 5-8", (day >= 5) & (day <= 8)), ("дни 11-13", day >= 11), ("дни 5-13", day >= 5)):
    for gm in (0.0, 1.0, 1.5):
        m = rkr & dm; c = contrib(1 / e[pbin] ** gm, len_w(m, L["test_ln"]) * m); x = c.mean(1)
        out = f"  {nm:10s} gamma {gm:.1f} лент {m.sum():6d}:"
        for sn, ii in sets.items():
            xx = x[ii] - x[ii].mean(); yy = V[ii] - V[ii].mean(); b = (xx * yy).sum() / (xx * xx).sum(); res = yy - b * xx
            sy = (cV[ii] - cV[ii].mean(0)).std(1) / np.sqrt(vF); sx = (c[ii] - c[ii].mean(0)).std(1) / np.sqrt(F)
            out += f" [{sn}: corr {np.corrcoef(xx, yy)[0, 1]:.3f} накл {b:.2f} ост {res.std():.5f} шум {np.sqrt((sy ** 2 + (b * sx) ** 2).mean()):.5f}]"
        print(out)
# 3. аномалия pair24_e12 − pair24_s34 и для сравнения pair12_e12 − s33, голова
def dd(a, b, c): return c[ni[a]] - c[ni[b]]
cK = contrib(1 / e[pbin], rkr.astype(float))
print("\n3) разрез разности по корзинам (самонорм. IPS, ленты ранкера): позиция клика / длина / q")
pairs = [("nn_pair24_e12", "nn_pair24_s34"), ("nn_pair12_e12", "nn_pair12_s33"), ("nn_pair12_s36", "nn_pair12_e12"), ("nn_pair12_imlp_s45", "nn_pair12_s36")]
for a, b in pairs:
    w = 1 / e[pbin]; dg = (disc[ni[a]] - disc[ni[b]]) / idcg[pg]; mk = rkr[pg]
    out = f"{a} − {b}\n   по позиции клика:"
    for lo, hi in ((0, 1), (1, 4), (4, 11), (11, 27), (27, 64), (64, 150), (150, 9999)):
        s = mk & (ppos >= lo) & (ppos < hi); out += f" [{lo}-{hi}) {np.sum(w[s] * dg[s]) / np.sum(w[s]):+.4f}"
    out += "\n   по длине ленты:"
    for lo, hi in ((0, 11), (11, 30), (30, 67), (67, 130), (130, 250), (250, 9999)):
        s = mk & (n[pg] >= lo) & (n[pg] < hi); out += f" [{lo}-{hi}) {np.sum(w[s] * dg[s]) / np.sum(w[s]):+.4f}"
    out += "\n   R по длине:"
    for lo, hi in ((0, 67), (67, 130), (130, 250), (250, 9999)):
        s = rnd[pg] & (n[pg] >= lo) & (n[pg] < hi); out += f" [{lo}-{hi}) {np.sum(dg[s]) / s.sum():+.4f}"
    out += "\n   val по длине:"
    vn = v["n"]; dv = cV[ni[a]] - cV[ni[b]]
    for lo, hi in ((0, 11), (11, 30), (30, 67), (67, 130), (130, 250), (250, 9999)):
        s = (vn >= lo) & (vn < hi); out += f" [{lo}-{hi}) {dv[s].mean():+.4f}"
    print(out)
