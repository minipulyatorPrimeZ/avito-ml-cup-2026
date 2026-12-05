# -*- coding: utf-8 -*-
"""Судья I (Fable, 16.11): разность двух наборов БЛИЖНИХ сетей (обученных с --exclude-dir) на всех лентах 32 OOF-файлов train.

    python3.10 i_judge.py A1,A2,... B1,B2,... [--gamma 1.0] [--tau 0.0003] [--no-val] [--w 2,2,1:1,1]

Набор из нескольких сетей = бленд (среднее z-score внутри ленты, как blend_eq.py); --w — веса сетей в блендах A:B.
Печатает разность A − B ± ошибка для трёх судей и их сведение:
  K — ленты с порядком боевого ранкера (q < 0.5, ~181 тыс.): NDCG с поправкой на просмотр (IPS: клик на позиции pos весит 1/e(pos),
      e(pos) — кривая просмотра случайных лент), ленты перевзвешены под длины test; ошибка — с кластером по пользователю.
      Годится для архитектуры / признаков / обучения. НЕ годится для канала будущего (--lead): там смотреть R.
  R — случайные ленты (q > 0.9, ~7.7 тыс.): обычный NDCG. Несмещённый, шумный; единственный судья для канала будущего.
  val — обычный парный val (runs/<имя>/val_pred.parquet), дни 16 и 18.
  K+val — взвешенное по точности сведение (к ошибке K добавлена неопределённость переноса tau).
Кэш: D:/avitoTech/tmp/fable/cache/i_base.npz (метки, pos, q, кривая просмотра) и cache/i_s/<сеть>.npy (скоры в порядке ключа);
новая сеть добавляется в кэш сама (runs/<имя>/oof_train/*.parquet). Эмбеддинги не нужны, GPU не нужен; ~1–2 мин.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

R = Path(r"D:/avitoTech/competition/runs")
TR = Path(r"D:/avitoTech/competition/competition/train/impressions")
VA = Path(r"D:/avitoTech/competition/competition/val/impressions")
TE = Path(r"D:/avitoTech/competition/competition/test/impressions")
C = Path(r"D:/avitoTech/tmp/fable/cache")
EDGES = np.r_[0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 113, 150, 200, 270, 100000]
LB = np.r_[0, 6, 11, 16, 22, 30, 40, 52, 67, 85, 105, 130, 160, 200, 250, 320, 100000]


def atomic_savez(path, **kw):
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def key_order(fid, iid):
    """порядок по ключу (лента, товар) без дублей ключа"""
    key = fid.astype(np.int64) * (1 << 32) + iid.astype(np.int64)
    o = np.argsort(key, kind="stable")
    ks = key[o]
    dup = np.zeros(len(ks), bool)
    e = ks[1:] == ks[:-1]
    dup[1:] |= e
    dup[:-1] |= e
    return o[~dup], ks[~dup]


def build_base(ref_net):
    files = sorted(os.listdir(R / ref_net / "oof_train"))
    fid, iid, y, pos, ffid, ts, uid = [], [], [], [], [], [], []
    for fn in files:
        t = pq.read_table(TR / fn, columns=["feed_id", "timestamp", "user_id", "item_id", "target", "pos"])
        it = t.column("item_id").combine_chunks()
        ln = np.diff(it.offsets.to_numpy())
        f = t.column("feed_id").to_numpy()
        fid.append(np.repeat(f, ln)); iid.append(it.flatten().to_numpy())
        y.append((t.column("target").combine_chunks().flatten().to_numpy() > 0).astype(np.int8))
        pos.append(t.column("pos").combine_chunks().flatten().to_numpy().astype(np.int16))
        ffid.append(f); ts.append(t.column("timestamp").to_numpy().astype(np.int64)); uid.append(t.column("user_id").to_numpy())
    fid = np.concatenate(fid); iid = np.concatenate(iid); y = np.concatenate(y); pos = np.concatenate(pos)
    ffid = np.concatenate(ffid); ts = np.concatenate(ts); uid = np.concatenate(uid)
    keep, key = key_order(fid, iid)
    fid, y, pos = fid[keep], y[keep], pos[keep]
    start = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1]
    n = np.diff(np.r_[start, len(fid)])
    gid = np.repeat(np.arange(len(start)), n)
    o = np.argsort(ffid); ix = o[np.searchsorted(ffid[o], fid[start])]
    z = np.load(r"D:/avitoTech/feats/rnd.npz"); oq = np.argsort(z["feed_id"])
    q = z["q"][oq][np.searchsorted(z["feed_id"][oq], fid[start])]
    maxpos = np.zeros(len(start), np.int32); np.maximum.at(maxpos, gid, pos)
    # кривая просмотра по случайным лентам: CTR = a(корзина pos) * c(место от конца ленты); берём a / a[0]
    m = (q > 0.9)[gid]
    pb = np.searchsorted(EDGES, pos[m].astype(int), side="right") - 1
    fe = np.minimum(maxpos[gid[m]] - pos[m], 6)
    yy = y[m].astype(float); nb = len(EDGES) - 1
    a = np.ones(nb); c = np.ones(7)
    for _ in range(50):
        a = np.bincount(pb, yy, nb) / np.bincount(pb, c[fe], nb)
        c = np.bincount(fe, yy, 7) / np.bincount(fe, a[pb], 7); c /= c[6]
    test_ln = np.diff(pq.read_table(str(TE), columns=["item_id"]).column("item_id").combine_chunks().offsets.to_numpy())
    atomic_savez(C / "i_base.npz", key=key, y=y, pos=pos, n=n, q=q, ts=ts[ix], uid=uid[ix], e=a / a[0], test_ln=test_ln, files=np.array(files))


def net_scores(net, base):
    p = C / "i_s" / (net + ".npy")
    if p.exists():
        return np.load(p)
    a, b, c = [], [], []
    for fn in base["files"]:
        t = pq.read_table(R / net / "oof_train" / str(fn), columns=["feed_id", "item_id", "score"])
        a.append(t.column("feed_id").to_numpy()); b.append(t.column("item_id").to_numpy()); c.append(t.column("score").to_numpy())
    keep, key = key_order(np.concatenate(a), np.concatenate(b))
    if not np.array_equal(key, base["key"]):
        raise SystemExit(f"{net}: строки oof_train не совпадают с 32 OOF-файлами train (сеть обучена с --exclude-dir?)")
    s = np.concatenate(c)[keep].astype(np.float32)
    (C / "i_s").mkdir(parents=True, exist_ok=True)
    tmp = str(p) + ".tmp.npy"; np.save(tmp, s); os.replace(tmp, p)
    return s


def feed_z(s, gid, n):
    s = s.astype(np.float64)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    return (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)


def pos_disc(score, y, gid, start, pidx):
    """дисконт 1/log2(ранг+2) каждого позитива; ничьи пессимистичные (как common.ndcg_per_feed)"""
    order = np.lexsort((y, -score, gid))
    r = np.empty(len(order), np.int64)
    r[order] = np.arange(len(order)) - start[gid[order]]
    return 1.0 / np.log2(r[pidx] + 2.0)


def blend(nets, w, getz):
    s = 0.0
    for x, wx in zip(nets, w):
        s = s + wx * getz(x)
    return s


def clustered(d, cl, ncl, total):
    """сумма d / total и ошибка с кластерами cl"""
    s = np.bincount(cl, d, ncl)
    return d.sum() / total, np.sqrt(max((s ** 2).sum() - s.sum() ** 2 / ncl, 0.0)) / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--gamma", type=float, default=1.0, help="степень поправки на просмотр (0 = без поправки)")
    ap.add_argument("--tau", type=float, default=0.0003, help="неопределённость переноса K -> val/test для сведения")
    ap.add_argument("--w", default="", help="веса блендов 'a1,a2:b1,b2'")
    ap.add_argument("--no-val", action="store_true")
    a = ap.parse_args()
    A = a.A.split(","); B = a.B.split(",")
    wA, wB = [1.0] * len(A), [1.0] * len(B)
    if a.w:
        x, y_ = a.w.split(":"); wA = [float(t) for t in x.split(",")]; wB = [float(t) for t in y_.split(",")]
    if not (C / "i_base.npz").exists():
        C.mkdir(parents=True, exist_ok=True); build_base(A[0])
    base = np.load(C / "i_base.npz")
    y = base["y"]; pos = base["pos"].astype(int); n = base["n"]; q = base["q"]; ts = base["ts"]; uid = base["uid"]; e = base["e"]
    F = len(n); start = np.r_[0, np.cumsum(n)[:-1]]; gid = np.repeat(np.arange(F), n)
    day = (ts + 3 * 3600) // 86400 - 20702
    pidx = np.flatnonzero(y > 0); pg = gid[pidx]; npos = np.bincount(pg, minlength=F)
    cum = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(n.max()) + 2.0))]; idcg = np.maximum(cum[npos], 1e-9)
    lead = [x for x in A + B if json.load(open(R / x / "config.json")).get("lead")]
    zc = {}

    def getz(x):
        if x not in zc:
            zc[x] = feed_z(net_scores(x, base), gid, n)
        return zc[x]

    dA = pos_disc(blend(A, wA, getz), y, gid, start, pidx)
    dB = pos_disc(blend(B, wB, getz), y, gid, start, pidx)
    zc.clear()
    dd = dA - dB
    u = uid.astype(np.int64).copy(); an = u == 0; u[an] = -np.arange(1, an.sum() + 1)
    _, cl = np.unique(u, return_inverse=True); ncl = cl.max() + 1
    lbin = np.searchsorted(LB, n, side="right") - 1
    print(f"A = {'+'.join(A)}\nB = {'+'.join(B)}\nлент {F}, позитивов {len(pidx)}")
    if lead:
        print("ВНИМАНИЕ: есть сети с каналом будущего (" + ", ".join(lead) + ") — для них честен только судья R (случайные ленты); K показан справочно.")

    # ---- K: ленты ранкера, IPS, длины test
    rkr = q < 0.5
    wc = 1.0 / e[np.searchsorted(EDGES, pos[pidx], side="right") - 1] ** a.gamma

    def K(mask):
        h = np.histogram(base["test_ln"], LB)[0] / len(base["test_ln"])
        hs = np.bincount(lbin[mask], minlength=len(LB) - 1) / max(mask.sum(), 1)
        af = (h / np.maximum(hs, 1e-9))[lbin] * mask
        num = np.bincount(pg, wc * dd, F) / idcg * af
        den = np.bincount(pg, wc, F) / np.maximum(npos, 1) * af
        lvl = (np.bincount(pg, wc * dB, F) / idcg * af).sum() / den.sum()
        est = num.sum() / den.sum()
        _, se = clustered(num - est * den, cl, ncl, den.sum())
        return est, se, lvl

    kd, ks, klvl = K(rkr)
    print(f"\nK  (ленты ранкера q<0.5, поправка на просмотр gamma={a.gamma:g}, длины test; уровень B {klvl:.4f}):  A − B = {kd:+.5f} ± {ks:.5f}  ({kd / ks:+.1f}σ)")
    for lo, hi, nm in ((0, 4, "дни 0–4 (без istat/covis у строки — «холодный» режим)"), (5, 8, "дни 5–8 (istat A, covis P1)"), (11, 13, "дни 11–13 (istat A+B, covis P2 — ближе всего к val/test)")):
        m = rkr & (day >= lo) & (day <= hi); x, s, _ = K(m)
        print(f"     {nm:58s} {x:+.5f} ± {s:.5f}  (лент {m.sum()})")
    for lo, hi in ((0, 30), (30, 85), (85, 100000)):
        m = rkr & (n >= lo) & (n < hi); x, s, _ = K(m)
        print(f"     длина ленты {lo}–{hi if hi < 99999 else '…'}: {x:+.5f} ± {s:.5f}")

    # ---- R: случайные ленты, обычный NDCG
    rnd = q > 0.9
    r_f = np.bincount(pg, dd, F) / idcg

    def Rj(mask):
        return clustered(r_f * mask, cl, ncl, mask.sum())

    rd, rs = Rj(rnd)
    print(f"\nR  (случайные ленты q>0.9, обычный NDCG; уровень B {(np.bincount(pg, dB, F) / idcg)[rnd].mean():.4f}):  A − B = {rd:+.5f} ± {rs:.5f}  ({rd / rs:+.1f}σ)")
    for lo, hi, nm in ((0, 5, "дни 0–5 (будущего ≥ 3 дн.)"), (6, 8, "дни 6–8 (будущего 0–3 дн.)"), (11, 11, "д11 ≈ 27.09"), (12, 12, "д12 ≈ 28.09"), (13, 13, "д13 ≈ 29.09")):
        m = rnd & (day >= lo) & (day <= hi); x, s = Rj(m)
        print(f"     {nm:28s} {x:+.5f} ± {s:.5f}  (лент {m.sum()})")

    # ---- val
    vd = vs = None
    if not a.no_val and all((R / x / "val_pred.parquet").exists() for x in A + B):
        v0 = pq.read_table(R / A[0] / "val_pred.parquet").to_pandas()
        vk = v0.feed_id.values.astype(np.int64) * (1 << 32) + v0.item_id.values
        o = np.lexsort((v0.item_id.values, v0.feed_id.values)); vfid = v0.feed_id.values[o]; vy = v0.target.values[o]
        vstart = np.r_[0, np.flatnonzero(vfid[1:] != vfid[:-1]) + 1]; vn = np.diff(np.r_[vstart, len(vfid)]); vgid = np.repeat(np.arange(len(vstart)), vn)

        def vz(x):
            t = pq.read_table(R / x / "val_pred.parquet").to_pandas()
            if not np.array_equal(t.feed_id.values.astype(np.int64) * (1 << 32) + t.item_id.values, vk):
                raise SystemExit("val_pred: порядок строк не совпал: " + x)
            return feed_z(t.score.values[o], vgid, vn)

        vp = np.flatnonzero(vy > 0); vpg = vgid[vp]; vnp = np.bincount(vpg, minlength=len(vn)); vid = np.maximum(cum[vnp], 1e-9)
        va = pos_disc(blend(A, wA, vz), vy, vgid, vstart, vp); vb = pos_disc(blend(B, wB, vz), vy, vgid, vstart, vp)
        dv = np.bincount(vpg, va - vb, len(vn)) / vid
        vt = pq.read_table(str(VA), columns=["feed_id", "timestamp"]).to_pandas()
        vday = ((vt.timestamp.values.astype(np.int64) + 3 * 3600) // 86400 - 20702)
        oo = np.argsort(vt.feed_id.values); vday = vday[oo][np.searchsorted(vt.feed_id.values[oo], vfid[vstart])]
        vd, vs = dv.mean(), dv.std() / np.sqrt(len(dv))
        print(f"\nval (уровень B {(np.bincount(vpg, vb, len(vn)) / vid).mean():.5f}):  A − B = {vd:+.5f} ± {vs:.5f}  ({vd / vs:+.1f}σ)   "
              + ", ".join(f"д{d} {dv[vday == d].mean():+.5f} ± {dv[vday == d].std() / np.sqrt((vday == d).sum()):.5f}" for d in (16, 18)))

    # ---- сведение
    print()
    if lead:
        if vd is not None:
            print("Канал будущего: вердикт — по R (и по дням R); val «свой день» почти не видит канал (покрытие мало); K не использовать.")
    else:
        est = [(kd, np.sqrt(ks ** 2 + a.tau ** 2), "K"), (rd, rs, "R")] + ([(vd, vs, "val")] if vd is not None else [])
        w = np.array([1 / s ** 2 for _, s, _ in est]); m = sum(wi * x for wi, (x, _, _) in zip(w, est)) / w.sum(); s = 1 / np.sqrt(w.sum())
        chi = sum(((x - m) / sx) ** 2 for x, sx, _ in est)
        print(f"СВЕДЕНИЕ {'+'.join(t for _, _, t in est)} (tau переноса K = {a.tau:g}):  A − B = {m:+.5f} ± {s:.5f}  ({m / s:+.1f}σ);  согласие судей chi2 = {chi:.1f} при {len(est) - 1} ст. св.")
        print("Помнить: это ошибка по лентам. Разброс сидов одной настройки на K — около 0.0002 на сеть (0.0003 на пару одиночных сетей);")
        print("для вывода «настройка лучше» по одному сиду на плечо нужна разность K ≥ 0.0008 (2σ с учётом сидов) либо 2 сида на плечо.")


if __name__ == "__main__":
    main()
