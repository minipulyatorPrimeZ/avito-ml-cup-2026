# -*- coding: utf-8 -*-
"""j_lib (Fable J): быстрый судья K/R/val для многих вариантов блендов на кэше судьи I."""
import os, sys, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i_judge as ij

C = ij.C; RUNS = ij.R
base = np.load(C / "i_base.npz")
y = base["y"]; pos = base["pos"].astype(int); n = base["n"]; q = base["q"]; ts = base["ts"]; uid = base["uid"]; e = base["e"]
F = len(n); start = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
day = (ts + 3 * 3600) // 86400 - 20702
pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npos = np.bincount(pg, minlength=F)
cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)
u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
_, cl = np.unique(u, return_inverse=True); ncl = cl.max() + 1
lbin = np.searchsorted(ij.LB, n, side="right") - 1
rkr = q < 0.5; rnd = q > 0.9
wc = 1.0 / e[np.searchsorted(ij.EDGES, pos[pidx], side="right") - 1]
_h = np.histogram(base["test_ln"], ij.LB)[0] / len(base["test_ln"])
_zc = {}

def raw(x):
    return ij.net_scores(x, base)

def z(x):
    if x not in _zc:
        _zc[x] = ij.feed_z(raw(x), gid, n).astype(np.float32)
    return _zc[x]

def disc(score):
    return ij.pos_disc(score, y, gid, start, pidx)

def bl(nets, w=None):
    s = np.zeros(len(y), np.float64)
    for i, x in enumerate(nets):
        s += (1.0 if w is None else w[i]) * z(x)
    return s

def K(dd, mask=None, lvl_of=None):
    mask = rkr if mask is None else (rkr & mask)
    hs = np.bincount(lbin[mask], minlength=len(ij.LB) - 1) / max(mask.sum(), 1)
    af = (_h / np.maximum(hs, 1e-9))[lbin] * mask
    num = np.bincount(pg, wc * dd, F) / idcg * af
    den = np.bincount(pg, wc, F) / np.maximum(npos, 1) * af
    est = num.sum() / den.sum()
    _, se = ij.clustered(num - est * den, cl, ncl, den.sum())
    return est, se

def Rj(dd, mask=None):
    mask = rnd if mask is None else (rnd & mask)
    r_f = np.bincount(pg, dd, F) / idcg
    return ij.clustered(r_f * mask, cl, ncl, mask.sum())

# ---- val
_v = {}
def _vinit(ref):
    v0 = pq.read_table(RUNS / ref / "val_pred.parquet").to_pandas()
    vk = v0.feed_id.values.astype(np.int64) * (1 << 32) + v0.item_id.values
    o = np.lexsort((v0.item_id.values, v0.feed_id.values)); vfid = v0.feed_id.values[o]; vy = v0.target.values[o]
    vstart = np.r_[0, np.flatnonzero(vfid[1:] != vfid[:-1]) + 1]; vn = np.diff(np.r_[vstart, len(vfid)]); vgid = np.repeat(np.arange(len(vstart)), vn)
    vp = np.flatnonzero(vy > 0); vpg = vgid[vp]; vnp = np.bincount(vpg, minlength=len(vn)); vid = np.maximum(cum[vnp], 1e-9)
    vt = pq.read_table(str(ij.VA), columns=["feed_id", "timestamp"]).to_pandas()
    vday = ((vt.timestamp.values.astype(np.int64) + 3 * 3600) // 86400 - 20702)
    oo = np.argsort(vt.feed_id.values); vday = vday[oo][np.searchsorted(vt.feed_id.values[oo], vfid[vstart])]
    _v.update(vk=vk, o=o, vy=vy, vstart=vstart, vn=vn, vgid=vgid, vp=vp, vpg=vpg, vid=vid, vday=vday, z={}, raw={})

def vraw(x):
    if not _v:
        _vinit(x)
    if x not in _v["raw"]:
        t = pq.read_table(RUNS / x / "val_pred.parquet").to_pandas()
        assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, _v["vk"]), x
        _v["raw"][x] = t.score.values[_v["o"]].astype(np.float64)
    return _v["raw"][x]

def vz(x):
    if x not in _v.get("z", {}):
        r = vraw(x)
        _v["z"][x] = ij.feed_z(r, _v["vgid"], _v["vn"])
    return _v["z"][x]

def vbl(nets, w=None):
    s = 0.0
    for i, x in enumerate(nets):
        s = s + (1.0 if w is None else w[i]) * vz(x)
    return s

def vdisc(score):
    return ij.pos_disc(score, _v["vy"], _v["vgid"], _v["vstart"], _v["vp"])

def V(dd, d=None):
    dv = np.bincount(_v["vpg"], dd, len(_v["vn"])) / _v["vid"]
    if d is not None:
        dv = dv[_v["vday"] == d]
    return dv.mean(), dv.std() / np.sqrt(len(dv))

def fmt(t):
    return f"{t[0]:+.5f} ± {t[1]:.5f}"
