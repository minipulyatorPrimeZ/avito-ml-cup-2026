"""Финальные сети на всех 512 файлах (nn_cv_all_s43, nn_pair12_all_s44) в ансамбле: val, по дням, по терцилям холодных, val под test.
Функции — из gap_probe.py (cold_share по P3, веса под долю холодных test)."""
import runpy

import numpy as np

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"]
EQN4, EQ6 = g["EQN4"], g["EQ6"]
S2 = "+tr_stack5+tr_stack5"
ALL = "+nn_cv_all_s43+nn_cv_all_s43+nn_pair12_all_s44"
print("\nабсолютные значения (val, под test):")
for nm, spec in (("eq_n4s (паблик 0.38695)", EQN4 + S2), ("eq6_f32 (паблик 0.38680)", EQ6), ("eq6_f32 + 2·стек5", EQ6 + S2),
                 ("eq6_f32 + all", EQ6 + ALL), ("eq6_f32 + all + 2·стек5", EQ6 + ALL + S2), ("eq6_f32 + all + 3·стек5", EQ6 + ALL + S2 + "+tr_stack5"),
                 ("cv_all_s43", "nn_cv_all_s43"), ("pair12_all_s44", "nn_pair12_all_s44")):
    f, v = nd(spec)
    cs = np.array([cs_val[int(x)] for x in f])
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)]
    day = np.array([dmap[int(x)] for x in f])
    print(f"  {nm:28s} val {v.mean():.5f} | д16 {v[day == 16].mean():.5f} д18 {v[day == 18].mean():.5f} | под test {(v * w).sum() / w.sum():.5f}", flush=True)
pairs = [("cv_all_s43 − e12s4_f32", "nn_cv_all_s43", "nn_cv_e12s4_f32"),
         ("cv_all_s43 − e12s3_f32", "nn_cv_all_s43", "nn_cv_e12s3_f32"),
         ("pair_all_s44 − s36_f32", "nn_pair12_all_s44", "nn_pair12_s36_f32"),
         ("eq6 + all − eq6", EQ6 + ALL, EQ6),
         ("eq6 + all + 2·стек5 − eq6 + 2·стек5", EQ6 + ALL + S2, EQ6 + S2),
         ("eq6 + all + 2·стек5 − eq_n4s", EQ6 + ALL + S2, EQN4 + S2),
         ("eq6 + 2·стек5 − eq_n4s", EQ6 + S2, EQN4 + S2)]
print("\nпарные разницы:")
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
    print(f"  {nm:38s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | д16 {d[day == 16].mean():+.4f} д18 {d[day == 18].mean():+.4f} | "
          f"по холодным {terc[0]:+.4f} / {terc[1]:+.4f} / {terc[2]:+.4f} | под test {dw:+.4f} ± {sw:.4f}", flush=True)
