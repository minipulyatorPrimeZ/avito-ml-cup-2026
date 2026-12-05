"""19.11 (H08): выигрыш от добавления сетей без канала (T2: s46, s48) к ансамблю с каналом — в зависимости от окна будущего ленты h.
R — случайные ленты 32 OOF-файлов (q > 0.9), окно h = min(до конца куска данных, 96 ч), как у OOF-предсказаний сетей с каналом.
val — «свой день»: окно = до конца дня ленты (0–24 ч).
Сравнение A = база + T2 против B = база (сумма z-score в ленте, равные веса). База — сети с каналом, у которых есть OOF (без s61/s62)."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\tmp\fable")
import i_judge as J  # noqa: E402

BASE = sys.argv[1].split(",") if len(sys.argv) > 1 else ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_cv_lead_s54", "nn_cv_lead_do05_s56"]
EXTRA = sys.argv[2].split(",") if len(sys.argv) > 2 else ["nn_cv_imlp_s46", "nn_cv_imlp_s48"]

b = np.load(J.C / "i_base.npz")
y = b["y"]; n = b["n"]; q = b["q"]; ts = b["ts"]; uid = b["uid"]
F = len(n); start = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
day = (ts + 3 * 3600) // 86400 - 20702
end_day = np.where(day <= 8, 8, 13)
h = np.minimum((((end_day + 20702 + 1) * 86400 - 3 * 3600) - ts) / 3600.0, 96.0)
pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)
z = {x: J.feed_z(J.net_scores(x, b), gid, n) for x in BASE + EXTRA}
sB = sum(z[x] for x in BASE)
sA = sB + sum(z[x] for x in EXTRA)
dd = J.pos_disc(sA, y, gid, start, pidx) - J.pos_disc(sB, y, gid, start, pidx)
f = np.bincount(pg, dd, F) / idcg
u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
_, cl = np.unique(u, return_inverse=True); ncl = cl.max() + 1
rnd = q > 0.9
print("база:", ",".join(BASE), "| доп.:", ",".join(EXTRA))


def rep(m, nm):
    x, s = J.clustered(f * m, cl, ncl, max(m.sum(), 1))
    print(f"  {nm:34s} {x:+.5f} ± {s:.5f}  ({x / max(s, 1e-9):+.1f}σ)  лент {m.sum()}")


print("R (случайные ленты OOF), по окну будущего h:")
rep(rnd, "все")
for lo, hi in ((0, 24), (24, 48), (48, 72), (72, 95.99), (95.99, 97)):
    rep(rnd & (h >= lo) & (h < hi), f"h {lo:g}–{hi:g} ч")
rep(rnd & (h < 48), "h < 48 ч (как 28–29.09)")
rep(rnd & (h >= 48), "h ≥ 48 ч (как паблик и 27.09)")

# ---- val «свой день»: окно 0–24 ч
R = J.R
v0 = pq.read_table(R / BASE[0] / "val_pred.parquet").to_pandas()
vk = v0.feed_id.values.astype(np.int64) * (1 << 32) + v0.item_id.values
o = np.lexsort((v0.item_id.values, v0.feed_id.values)); vfid = v0.feed_id.values[o]; vy = v0.target.values[o]
vstart = np.r_[0, np.flatnonzero(vfid[1:] != vfid[:-1]) + 1]; vn = np.diff(np.r_[vstart, len(vfid)]); vgid = np.repeat(np.arange(len(vstart)), vn)


def vz(x):
    t = pq.read_table(R / x / "val_pred.parquet").to_pandas()
    assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, vk), x
    return J.feed_z(t.score.values[o], vgid, vn)


vp = np.flatnonzero(vy > 0); vpg = vgid[vp]; vnp = np.bincount(vpg, minlength=len(vn)); vid = np.maximum(cum[vnp], 1e-9)
vb = sum(vz(x) for x in BASE); va = vb + sum(vz(x) for x in EXTRA)
dv = np.bincount(vpg, J.pos_disc(va, vy, vgid, vstart, vp) - J.pos_disc(vb, vy, vgid, vstart, vp), len(vn)) / vid
vt = pq.read_table(str(J.VA), columns=["feed_id", "timestamp"]).to_pandas()
oo = np.argsort(vt.feed_id.values)
vts = vt.timestamp.values.astype(np.int64)[oo][np.searchsorted(vt.feed_id.values[oo], vfid[vstart])]
vday = (vts + 3 * 3600) // 86400 - 20702
vh = (((vday + 20702 + 1) * 86400 - 3 * 3600) - vts) / 3600.0
print("val «свой день», по окну h (до конца дня ленты):")
for lo, hi in ((0, 24.1), (0, 8), (8, 16), (16, 24.1)):
    m = (vh >= lo) & (vh < hi)
    print(f"  h {lo:g}–{hi:g} ч: {dv[m].mean():+.5f} ± {dv[m].std() / np.sqrt(m.sum()):.5f}  лент {m.sum()}")
