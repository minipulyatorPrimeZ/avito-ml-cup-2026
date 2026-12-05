import runpy
import numpy as np
g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap, cs_val, edges, hv, ht = g["nd"], g["dmap"], g["cs_val"], g["edges"], g["hv"], g["ht"]
T3 = "far_f32+far_f32_s22+far_f32_s23"
specs = [("учитель (3 сида)", T3), ("2 ученика", "far_kd+far_kd_s22"), ("учитель + 2 ученика", T3 + "+far_kd+far_kd_s22")]
V = {}
for nm, s in specs:
    f, v = nd(s)
    V[nm] = v
    cs = np.array([cs_val[int(x)] for x in f])
    w = (ht / np.maximum(hv, 1e-9))[np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)]
    print(f"far val {nm:22s} {v.mean():.5f} | под test {(v * w).sum() / w.sum():.5f}", flush=True)
d = V["2 ученика"] - V["учитель (3 сида)"]
print(f"2 ученика − учитель: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}")
