import runpy
import numpy as np
g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
P3 = "far_f32+far_f32_s22+far_f32_s23"
for spec in ("far_htau3w1", P3 + "+far_htau3w1", P3 + "+far_htau3w1+far_htau3w1", P3 + "+far_htau3w1+far_htau3w1+far_htau3w1"):
    f, v = nd(spec)
    day = np.array([dmap[int(x)] for x in f])
    print(f"{spec:60s} {v.mean():.5f} | d16 {v[day == 16].mean():.5f} d18 {v[day == 18].mean():.5f}", flush=True)
