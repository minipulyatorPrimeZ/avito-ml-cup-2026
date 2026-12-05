"""17.11: состав ансамбля по доступному будущему ленты (H08). На 29.09 (окно ≤ 6 ч) канал слаб — добавка сетей без канала даёт разнообразие;
при длинном будущем она разбавляет канал. Аналог 29.09 — val «свой день» (окна ≤ 6 ч, настоящие длины и поток).
Сравнения на val (по дням 16/18, ± по лентам): L4 + k·T4 − L4 при k = 0.5, 1, 2; то же со стеком (2·стек5); варианты T4 (только трансформеры/только pair)."""
import runpy

import numpy as np
import pandas as pd

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
L4 = ["nn_pair12_lead_s49", "nn_pair12_lead_s52", "nn_cv_lead_s50", "nn_cv_lead_s54"]
T4 = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47", "nn_cv_imlp_s46", "nn_cv_imlp_s48"]
TP = ["nn_pair12_imlp_s45", "nn_pair12_imlp_s47"]
TT = ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]
S5 = ["tr_stack5"] * 2


def ser(lst):
    f, v = nd("+".join(lst))
    return pd.Series(v, index=f)


def rep(nm, a, b):
    d = (a - b).values
    day = np.array([dmap[int(x)] for x in a.index])
    print(f"  {nm:44s} {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f})", flush=True)


base = ser(L4)
print(f"val «свой день» (аналог 29.09): L4 {base.mean():.5f}")
for k in (1, 2):
    rep(f"L4×{k} + T4 − L4 (доля канала {k * 4 / (k * 4 + 4):.2f})", ser(L4 * k + T4), base)
rep("L4 + T4 трансформеры − L4", ser(L4 + TT), base)
rep("L4 + T4 pair − L4", ser(L4 + TP), base)
rep("L4 + s51 (поток всех лент) − L4", ser(L4 + ["nn_pair12_leada_s51"]), base)
bs = ser(L4 + S5)
print(f"со стеком: L4 + 2·стек5 {bs.mean():.5f}")
rep("L4 + T4 + 2·стек5 − (L4 + 2·стек5)", ser(L4 + T4 + S5), bs)
rep("L4×2 + T4 + 3·стек5 − (L4 + 2·стек5)", ser(L4 * 2 + T4 + S5 + ["tr_stack5"]), bs)
rep("T4 + 2·стек5 − (L4 + 2·стек5) (без канала вовсе)", ser(T4 + S5), bs)
