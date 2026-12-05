import runpy
import numpy as np
g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap, cs_val, edges, hv, ht = g["nd"], g["dmap"], g["cs_val"], g["edges"], g["hv"], g["ht"]
B3, I3 = "far_f32+far_f32_s22+far_f32_s23", "far_imlp+far_imlp_s22+far_imlp_s23"
fa, va = nd(I3)
_, vb = nd(B3)
_, vm = nd(B3 + "+" + I3)
d = va - vb
cs = np.array([cs_val[int(x)] for x in fa])
day = np.array([dmap[int(x)] for x in fa])
w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)]
dw = (d * w).sum() / w.sum()
print(f"ансамбль 3 imlp {va.mean():.5f}, ансамбль 3 базы {vb.mean():.5f}, все 6 {vm.mean():.5f}")
print(f"3 imlp − 3 базы: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} | д16 {d[day == 16].mean():+.4f} д18 {d[day == 18].mean():+.4f} | под test {dw:+.4f}")
