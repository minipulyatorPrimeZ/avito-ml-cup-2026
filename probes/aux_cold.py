"""Вес/температура головы ранкера против доли холодных кандидатов в ленте (дальний val; холодный = нет в индексе covis P2, как у дальних сетей)."""
import runpy

import numpy as np

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd, dmap = g["nd"], g["dmap"]
cs2 = g["cold_share"]("val", "x2")
print(f"доля холодных (P2) по лентам val: {np.mean(list(cs2.values())):.3f}")
pairs = [("w1 − w0.3 (tau 3, pair)", "far_tau3w1", "far_tau3"),
         ("w2 − w1 (tau 3, pair)", "far_tau3w2", "far_tau3w1"),
         ("tau 3 − tau 10 (w0.3, pair)", "far_tau3", "far_ptc12"),
         ("w1 − w0.3 (трансформер)", "far_htau3w1", "far_htau3"),
         ("сиды базы s22 − s21", "far_f32_s22", "far_f32")]
for nm, a, b in pairs:
    f, va = nd(a)
    _, vb = nd(b)
    d = va - vb
    cs = np.array([cs2[int(x)] for x in f])
    q = np.quantile(cs, [1 / 3, 2 / 3])
    terc = []
    for lo, hi in ((-1, q[0]), (q[0], q[1]), (q[1], 2)):
        m = (cs > lo) & (cs <= hi)
        terc.append(f"{d[m].mean():+.4f}±{d[m].std() / np.sqrt(m.sum()):.4f}")
    print(f"{nm:28s} все {d.mean():+.4f} | по доле холодных (мало → много): {' / '.join(terc)}", flush=True)
