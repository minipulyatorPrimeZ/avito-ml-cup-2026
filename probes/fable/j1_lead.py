# -*- coding: utf-8 -*-
"""j1: как K ведёт себя на сетях с каналом; эпохи/pair24 на K."""
import numpy as np, time
import j_lib as L
t0 = time.time()
D = {}
def d(x):
    if x not in D: D[x] = L.disc(L.z(x).astype(np.float64))
    return D[x]
def cmp(a, b, name=None):
    dd = d(a) - d(b)
    dm = [(L.day <= 4), (L.day >= 5) & (L.day <= 8), (L.day >= 11)]
    print(f"{name or a + ' − ' + b:46s} K {L.fmt(L.K(dd))} | д0–4 {L.fmt(L.K(dd, dm[0]))} | д5–8 {L.fmt(L.K(dd, dm[1]))} | д11–13 {L.fmt(L.K(dd, dm[2]))} | R {L.fmt(L.Rj(dd))}", flush=True)
    return dd
P = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]; T = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]
import os
has48 = False
for a in ["nn_pair12_lead_s49"] + (["nn_pair12_lead_s49_w48"] if has48 else []):
    for b in P: cmp(a, b)
for b in T: cmp("nn_cv_lead_s50", b)
if has48: cmp("nn_pair12_lead_s49_w48", "nn_pair12_lead_s49")
# разность разностей: (s50 − s49) − (s46 − s45)
dd = (d("nn_cv_lead_s50") - d("nn_pair12_lead_s49")) - (0.5 * (d(T[0]) + d(T[1])) - 0.5 * (d(P[0]) + d(P[1])))
print("разность разностей (trans−pair с каналом) − (без):", L.fmt(L.K(dd)), "R", L.fmt(L.Rj(dd)))
print("--- эпохи и число событий")
cmp("nn_pair12_e12", "nn_pair12_e8_s35"); cmp("nn_pair12_s33", "nn_pair12_e8_s35")
cmp("nn_pair24_s34", "nn_pair12_s33"); cmp("nn_pair24_s34", "nn_pair12_e12")
for b in ["nn_pair12_s36", "nn_pair12_s37", "nn_pair12_s39"]: cmp("nn_pair24_s38", b)
cmp("nn_cv_e12", "nn_cv_e8"); cmp("nn_cv_e16", "nn_cv_e12")
print("сек", time.time() - t0)
