# -*- coding: utf-8 -*-
"""j3: rel + lam * prod (голова ранкера на инференсе) — val и R (случайные ленты OOF). K здесь нечестен (prod предсказывает pos)."""
import numpy as np, time, pyarrow.parquet as pq
import j_lib as L, i_judge as ij
t0 = time.time()
NETS = ["nn_pair12_imlp_s45", "nn_cv_imlp_s46"]
def oof_prod(net):
    p = L.C / "j_prod" / (net + ".npy")
    if p.exists(): return np.load(p)
    a, b, c = [], [], []
    for fn in L.base["files"]:
        t = pq.read_table(L.RUNS / net / "oof_train" / str(fn), columns=["feed_id", "item_id", "prod"])
        a.append(t.column("feed_id").to_numpy()); b.append(t.column("item_id").to_numpy()); c.append(t.column("prod").to_numpy())
    keep, key = ij.key_order(np.concatenate(a), np.concatenate(b)); assert np.array_equal(key, L.base["key"])
    s = np.concatenate(c)[keep].astype(np.float32); p.parent.mkdir(exist_ok=True); np.save(p, s); return s
L.vraw(NETS[0])
def vprod(net):
    t = pq.read_table(L.RUNS / net / "prod" / "val_pred.parquet").to_pandas()
    assert np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, L._v["vk"])
    return ij.feed_z(t.score.values[L._v["o"]].astype(np.float64), L._v["vgid"], L._v["vn"])
for net in NETS:
    zo = L.z(net).astype(np.float64); zp = ij.feed_z(oof_prod(net), L.gid, L.n)
    vz = L.vz(net); vp = vprod(net)
    d0 = L.disc(zo); v0 = L.vdisc(vz)
    # корреляция rel и prod в ленте (z-score): среднее произведение
    print(net, "corr(rel, prod) в ленте: OOF случайные", float((zo * zp)[L.rnd[L.gid]].mean()), "val", float((vz * vp).mean()))
    dp = L.disc(zp); print("   prod один: R уровень", L.Rj(dp)[0], "rel:", L.Rj(d0)[0], "| val prod", L.V(L.vdisc(vp))[0], "rel", L.V(v0)[0])
    for lam in (-0.2, -0.1, 0.1, 0.2, 0.4):
        dd = L.disc(zo + lam * zp) - d0; dv = L.vdisc(vz + lam * vp) - v0
        print(f"   lam {lam:+.1f}: R {L.fmt(L.Rj(dd))} | val {L.fmt(L.V(dv))} (д16 {L.V(dv, 16)[0]:+.4f}, д18 {L.V(dv, 18)[0]:+.4f})  [{time.time() - t0:.0f}s]", flush=True)
