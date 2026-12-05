"""Стек v6 против v5 в бленде с eq6_f32: обычный val, по дням, val под test."""
import runpy

import numpy as np

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, cs_val, dmap, edges, hv, ht, EQ6 = g["nd"], g["cs_val"], g["dmap"], g["edges"], g["hv"], g["ht"], g["EQ6"]
pairs = [("eq6 + 2·стек6 − eq6", EQ6 + "+tr_stack6+tr_stack6", EQ6),
         ("eq6 + 1·стек6 − eq6", EQ6 + "+tr_stack6", EQ6),
         ("eq6 + 2·стек5 − eq6", EQ6 + "+tr_stack5+tr_stack5", EQ6),
         ("eq6 + 1·стек5 − eq6", EQ6 + "+tr_stack5", EQ6),
         ("стек6 − стек5 (одни)", "tr_stack6", "tr_stack5")]
for nm, a, b in pairs:
    f, va = nd(a)
    _, vb = nd(b)
    d = va - vb
    cs = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)]
    dw = (d * w).sum() / w.sum()
    print(f"{nm:24s} val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f}) | под test {dw:+.4f}",
          flush=True)
