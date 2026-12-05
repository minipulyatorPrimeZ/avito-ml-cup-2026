# -*- coding: utf-8 -*-
"""j2: способ бленда, веса семейств, отбор членов — K / R / val (парно к eq T4 = 2 pair + 2 трансформера с башней)."""
import numpy as np, time, sys
import j_lib as L
t0 = time.time()
P = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]; T = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]
PN = ["nn_pair12_s36", "nn_pair12_s37", "nn_pair12_s39"]; TN = ["nn_cv_e12s3", "nn_cv_e12s4"]
T4 = P + T
L.vraw(T4[0])
def rankn(x, gid, n, start):
    o = np.lexsort((x, gid)); r = np.empty(len(x)); r[o] = np.arange(len(x)) - start[gid[o]]
    return r / np.maximum(n[gid] - 1, 1)
def cen(x, gid, n):
    return x - (np.bincount(gid, x) / n)[gid]
def both(fo, fv):
    """fo(getz, getraw, gid, n, start) -> score"""
    return fo, fv
def mk(f):
    so = f(lambda x: L.z(x).astype(np.float64), lambda x: L.raw(x).astype(np.float64), L.gid, L.n, L.start)
    sv = f(L.vz, L.vraw, L._v["vgid"], L._v["vn"], L._v["vstart"])
    return L.disc(so), L.vdisc(sv)
def zsum(nets, w=None):
    return lambda z, r, g, n, s: sum((1.0 if w is None else w[i]) * z(x) for i, x in enumerate(nets))
ref = mk(zsum(T4))
def rep(name, f, base=None):
    b = ref if base is None else base
    d = mk(f)
    dd = d[0] - b[0]; dv = d[1] - b[1]
    print(f"{name:52s} K {L.fmt(L.K(dd))} | K д11–13 {L.fmt(L.K(dd, L.day >= 11))} | R {L.fmt(L.Rj(dd))} | val {L.fmt(L.V(dv))} (д16 {L.V(dv, 16)[0]:+.4f}, д18 {L.V(dv, 18)[0]:+.4f})  [{time.time() - t0:.0f}s]", flush=True)
    return d
print("=== база: eq T4 (z-score, равные веса). Всё ниже — разность к ней, если не сказано иное")
print("--- веса семейств (вес трансформеров при весе pair 1)")
for wt in (0.0, 0.5, 0.75, 1.5, 2.0, 3.0, 1e6):
    rep(f"w_trans = {wt:g}", zsum(T4, [1, 1, wt, wt] if wt < 1e5 else [0, 0, 1, 1]))
print("--- способ бленда (те же 4 сети)")
rep("ранги (среднее нормированных рангов)", lambda z, r, g, n, s: sum(rankn(r(x), g, n, s) for x in T4))
rep("сырые логиты (центр. без масштаба)", lambda z, r, g, n, s: sum(cen(r(x), g, n) for x in T4))
rep("z, обрезка ±2.5", lambda z, r, g, n, s: sum(np.clip(z(x), -2.5, 2.5) for x in T4))
rep("z, tanh(z/2)", lambda z, r, g, n, s: sum(np.tanh(z(x) / 2) for x in T4))
rep("z, sign|z|^1.3", lambda z, r, g, n, s: sum(np.sign(z(x)) * np.abs(z(x)) ** 1.3 for x in T4))
rep("exp(z) (среднее «вероятностей»)", lambda z, r, g, n, s: sum(np.exp(z(x)) for x in T4))
rep("exp(сырой логит) (среднее softmax)", lambda z, r, g, n, s: sum(np.exp(cen(r(x), g, n)) / (np.bincount(g, np.exp(cen(r(x), g, n))))[g] for x in T4))
rep("z семейств: z(z(p1)+z(p2)) + z(z(t1)+z(t2))", lambda z, r, g, n, s: sum(z(x) for x in T4))  # тождественно базе при равном sd — контроль 0
rep("max-ранг: 0.5·z-сумма + 0.5·ранги·3.4", lambda z, r, g, n, s: 0.5 * sum(z(x) for x in T4) + 0.5 * 3.4 * sum(rankn(r(x), g, n, s) for x in T4))
print("--- состав")
rep("только 2 pair", zsum(P)); rep("только 2 трансформера", zsum(T))
rep("1 pair + 1 trans (s45+s46)", zsum([P[0], T[0]])); rep("1 pair + 1 trans (s47+s48)", zsum([P[1], T[1]]))
rep("T4 + pair24_s38", zsum(T4 + ["nn_pair24_s38"]))
rep("T4 + 2·pair24_s38", zsum(T4 + ["nn_pair24_s38"], [1, 1, 1, 1, 2]))
rep("T4 + 4 сети без башни (s36,s37,e12s3,e12s4)", zsum(T4 + PN[:2] + TN))
rep("2·T4 + 4 сети без башни", zsum(T4 + PN[:2] + TN, [2] * 4 + [1] * 4))
rep("T4 + s36+s37+s39+e12s3+e12s4+pair24_s38 (10)", zsum(T4 + PN + TN + ["nn_pair24_s38"]))
old = ["nn_cv_e12", "nn_cv_e16", "nn_pair24_s34", "nn_pair12_e12", "nn_pair12_s33"]
rep("T4 + 5 старых (стар. голова)", zsum(T4 + old))
print("--- третий сид без башни (к s36+s37 | к e12s3+e12s4)")
b2 = mk(zsum(PN[:2])); rep("s36+s37+s39 − s36+s37", zsum(PN), b2)
b1 = mk(zsum(PN[:1])); rep("s36+s37 − s36", zsum(PN[:2]), b1)
b3 = mk(zsum(TN)); rep("e12s3+e12s4+e12s2 − e12s3+e12s4", zsum(TN + ["nn_cv_e12s2"]), b3)
b4 = mk(zsum(TN[:1])); rep("e12s3+e12s4 − e12s3", zsum(TN), b4)
print("сек", time.time() - t0)
