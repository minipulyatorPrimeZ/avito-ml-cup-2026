"""Перевзвешенный под test val (доля холодных кандидатов ленты как в test) для вопросов финала. Импорт функций из gap_probe.py."""
import runpy

import numpy as np

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"]
EQN4, EQ6 = g["EQN4"], g["EQ6"]
T = "nn_cv_e12s3_f32+nn_cv_e12s4_f32"
P = "nn_pair12_s36_f32+nn_pair12_s37_f32+nn_pair24_s38_f32+nn_pair12_s39_f32"
pairs = [("e12s4 − s36 (паблик +0.0006)", "nn_cv_e12s4", "nn_pair12_s36"),
         ("s37 − s36 (паблик −0.0006)", "nn_pair12_s37", "nn_pair12_s36"),
         ("eq6_f32 − eq_n4 (паблик +0.0003)", EQ6, EQN4),
         ("eq_n4 + 2·стек5 − eq_n4", EQN4 + "+tr_stack5+tr_stack5", EQN4),
         ("eq6: трансформеры ×2 − ×1", EQ6, f"{T}+{P}"),
         ("eq6: трансформеры ×3 − ×2", f"{T}+{T}+{T}+{P}", EQ6),
         ("eq_n4 fp32 − bf16", "nn_cv_e12s3_f32+nn_cv_e12s4_f32+nn_pair12_s36_f32+nn_pair12_s37_f32", EQN4)]
for nm, a, b in pairs:
    f, va = nd(a)
    _, vb = nd(b)
    d = va - vb
    cs = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    q = np.quantile(cs, [1 / 3, 2 / 3])
    terc = [d[(cs > lo) & (cs <= hi)].mean() for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 2))]
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)]
    dw = (d * w).sum() / w.sum()
    sw = np.sqrt(((w * (d - dw)) ** 2).sum()) / w.sum()
    print(f"{nm:36s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | по холодным {terc[0]:+.4f} / {terc[1]:+.4f} / {terc[2]:+.4f} | "
          f"под test {dw:+.4f} ± {sw:.4f} | д18 {d[day == 18].mean():+.4f}", flush=True)
