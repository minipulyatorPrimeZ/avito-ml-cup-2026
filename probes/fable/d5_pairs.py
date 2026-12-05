import sys, numpy as np
from pathlib import Path
C = Path(r"D:\avitoTech\tmp\fable\cache")
m = np.load(C / "d4_meta.npz")
def L(n): return np.load(C / ("d4_%s.npz" % n))["res"]
cols = {"KL3": 1, "KL10": 2, "спирмен": 3, "топ1": 4, "топ3": 5, "NDCG": 8}
for pair in sys.argv[1:]:
    a, b = pair.split(":")
    A, B = L(a), L(b)
    for nm, s in [("не видел, ранкер", (m["day"] >= 11) & (m["q"] < 0.1)), ("видел, ранкер", (m["day"] <= 8) & (m["q"] < 0.1))]:
        s = s & (A[:, 0] >= 10)
        out = []
        for k, c in cols.items():
            d = A[s, c] - B[s, c]
            out.append("%s %+.4f±%.4f" % (k, d.mean(), d.std() / np.sqrt(len(d))))
        print("%s − %s [%s, n=%d]: %s" % (a, b, nm, s.sum(), "  ".join(out)))
