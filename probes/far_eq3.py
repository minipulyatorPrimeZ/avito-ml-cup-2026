import runpy
import numpy as np
g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
for spec in ("far_f32", "far_f32_s22", "far_f32_s23", "far_f32+far_f32_s22", "far_f32+far_f32_s22+far_f32_s23", "far_imlp", "far_f32+far_f32_s22+far_f32_s23+far_imlp"):
    f, v = nd(spec)
    day = np.array([dmap[int(x)] for x in f])
    print(f"{spec:44s} {v.mean():.5f} | d16 {v[day == 16].mean():.5f} d18 {v[day == 18].mean():.5f}", flush=True)
