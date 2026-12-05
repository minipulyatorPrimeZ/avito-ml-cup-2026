# -*- coding: utf-8 -*-
import numpy as np, time, os, sys
import j_lib as L
D = {}
def d(x):
    if x not in D: D[x] = L.disc(L.z(x).astype(np.float64))
    return D[x]
def cmp(a, b):
    if not all(os.path.isdir(L.RUNS / x / "oof_train") and len(os.listdir(L.RUNS / x / "oof_train")) >= 32 for x in (a, b)):
        print("нет OOF:", a, b); return
    dd = d(a) - d(b)
    dm = [(L.day <= 4), (L.day >= 5) & (L.day <= 8), (L.day >= 11)]
    print(f"{a + ' − ' + b:50s} K {L.fmt(L.K(dd))} | д0–4 {L.fmt(L.K(dd, dm[0]))} | д5–8 {L.fmt(L.K(dd, dm[1]))} | д11–13 {L.fmt(L.K(dd, dm[2]))} | R {L.fmt(L.Rj(dd))}", flush=True)
for a, b in [x.split(":") for x in sys.argv[1:]]:
    cmp(a, b)
