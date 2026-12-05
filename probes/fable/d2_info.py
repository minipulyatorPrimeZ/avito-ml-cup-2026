import sys, numpy as np, pyarrow.parquet as pq
from pathlib import Path
R = Path(r"D:\avitoTech\competition\runs")
def load(run):
    t = pq.read_table(R / run / "val_pred.parquet", columns=["feed_id", "item_id", "target", "score"])
    f, it = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()
    o = np.lexsort((it, f))
    return f[o], t.column("target").to_numpy()[o].astype(float), t.column("score").to_numpy().astype(np.float64)[o]
def nll(f, y, s, a=1.0):
    start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    ln = np.diff(np.r_[start, len(f)]); g = np.repeat(np.arange(len(start)), ln)
    m = np.maximum.reduceat(a * s, start)
    e = np.exp(a * s - m[g]); lse = np.log(np.bincount(g, e)) + m
    lp = a * s - lse[g]
    return -(lp * y).sum() / y.sum(), ln, g
for run in sys.argv[1:]:
    f, y, s = load(run)
    u, ln, g = nll(f, y, np.zeros_like(s))
    best = min((nll(f, y, s, a)[0], a) for a in [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6])
    npos = np.bincount(g, y)
    # нижняя граница при известном числе кликов: энтропия равномерного выбора внутри «топ-k оракула» не считаем; печатаем базовые величины
    print("%-22s кликов %d, лент %d, ср. ln(n) на клик %.4f, NLL(скор) %.4f, лучший масштаб a=%.2f NLL %.4f, объяснено %.4f нат" % (
        run, int(y.sum()), len(ln), u, nll(f, y, s)[0], best[1], best[0], u - best[0]))
