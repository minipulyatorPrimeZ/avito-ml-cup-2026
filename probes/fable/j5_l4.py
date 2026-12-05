# -*- coding: utf-8 -*-
import numpy as np, time
import j_lib as L
P = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]; T = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]; T4 = P + T
LP = ["nn_pair12_lead_s49_w48", "nn_pair12_lead_s52"]; LT = ["nn_cv_lead_s50_w48", "nn_cv_lead_s54"]; L4 = LP + LT
dm = [(L.day <= 4), (L.day >= 5) & (L.day <= 8), (L.day >= 11)]
def D(nets, w=None): return L.disc(L.bl(nets, w))
def rep(name, a, b):
    dd = a - b
    print(f"{name:44s} K {L.fmt(L.K(dd))} | д0–4 {L.fmt(L.K(dd, dm[0]))} | д5–8 {L.fmt(L.K(dd, dm[1]))} | д11–13 {L.fmt(L.K(dd, dm[2]))} | R {L.fmt(L.Rj(dd))}", flush=True)
t4 = D(T4); l4 = D(L4)
rep("L4 − T4", l4, t4)
rep("L4 + T4 − L4", D(L4 + T4), l4)
rep("2·L4 + T4 − L4", D(L4 + T4, [2] * 4 + [1] * 4), l4)
rep("L4: w_trans 1.5", D(L4, [1, 1, 1.5, 1.5]), l4)
rep("L4: w_trans 0.67", D(L4, [1.5, 1.5, 1, 1]), l4)
rep("L4 − (s49+s50)", l4, D([LP[0], LT[0]]))
rep("L4 − (s52+s54)", l4, D([LP[1], LT[1]]))
rep("L4 + pair24_s38 − L4", D(L4 + ["nn_pair24_s38"]), l4)
# val: эпохи pair (старая голова)
L.vraw("nn_pair12_e12")
for a, b in (("nn_pair12_e12", "nn_pair12_e8_s35"), ("nn_pair12_s33", "nn_pair12_e8_s35"), ("nn_pair24_s38", "nn_pair12_s36"), ("nn_pair24_s38", "nn_pair12_s37"), ("nn_pair24_s38", "nn_pair12_s39")):
    dv = L.vdisc(L.vz(a)) - L.vdisc(L.vz(b)); print(f"val {a} − {b}: {L.fmt(L.V(dv))} (д16 {L.V(dv, 16)[0]:+.4f}, д18 {L.V(dv, 18)[0]:+.4f})")
