#!/usr/bin/env python3
"""GAZAVA Combat Slot Mix Builder v3 (manifest-driven, Linux & Windows compatible).

Strictly preserves the verified M_QWIN (g_dose=0.89) & P2a_sep formula:
  - Block H (SA):    Ah = sum_i w_i * fz(score_i, ddof=0)   (+ w_old * eq_kd7 if w_old > 0)
  - Block G (BiGRU): Ag = sum_j u_j * fz(score_j, ddof=0)
  - P1 (beta == 0):
        WA = wzp(fz(Ah, ddof=1) + g_dose * g * sel)
  - P2a_sep (beta > 0):
        WA = (1 - beta) * wzp(fz(Ah, ddof=1) + g_dose * g * sel)
           + beta       * wzp(fz(Ag, ddof=1) + g_dose * g * sel)
  - Single WZP per block strictly after adding g_dose * g * sel.
  - Final blend:
        M = (1 - w_a) * wzp(Efresh) + w_a * WA
  - Mandatory safety checks:
        1) exact key alignment & finite checks on every input parquet
        2) bit-exact M_QWIN self-check when reference parquet is available (assert diff_ranks == 0)
        3) float32 tie-breaking via ULP nudge (assert float32 order == float64 order)
        4) sha256 manifest + optional --check verification against sample_submission.parquet
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl
from scipy.special import ndtri


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def struct_from_sorted_feed(f):
    """f: feed ids in canonical (sorted) order -> start, counts, feed index per row, unique feeds."""
    brk = np.flatnonzero(np.diff(f)) + 1
    st = np.concatenate([[0], brk]).astype(np.int64)
    ct = np.diff(np.concatenate([st, [len(f)]])).astype(np.int64)
    fi = np.repeat(np.arange(len(st), dtype=np.int32), ct)
    return st, ct, fi, f[st]


def wzp(v, st, ct, fi):
    """Within-feed WZP: 0.5*clip(z_ddof1, -3, 3) + 0.5*ndtri((r + 0.5) / n).

    r is 0-based ordinal rank by np.lexsort((v, fi)) in canonical key order (ties -> item_id asc).
    """
    v = v.astype(np.float64)
    mu = np.add.reduceat(v, st) / ct
    dd = v - mu[fi]
    sd = np.maximum(np.sqrt(np.add.reduceat(dd * dd, st) / np.maximum(ct - 1, 1)), 1e-9)
    z = np.clip(dd / sd[fi], -3.0, 3.0)
    del dd
    o = np.lexsort((v, fi))
    r = np.empty(len(v), dtype=np.float64)
    r[o] = np.arange(len(v)) - np.repeat(st, ct)
    del o
    return 0.5 * z + 0.5 * ndtri((r + 0.5) / ct[fi])


def resolve_pred_path(raw_path, base_dir):
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    cand = base_dir / p
    return cand if cand.exists() else p


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="GAZAVA combat slot mix builder v3 (manifest-driven)")
    ap.add_argument("--manifest", required=True, help="JSON manifest describing block_H, block_G, beta, w_a, g_dose")
    ap.add_argument("--base-dir", default="./assembly", help="Assembly root dir containing cache/, bigbet/, test_preds/")
    ap.add_argument("--sample", default="./competition/sample_submission.parquet", help="sample_submission.parquet path")
    ap.add_argument("--out", default="", help="output parquet path (required unless --dry)")
    ap.add_argument("--summary-json", default="", help="optional JSON audit output path")
    ap.add_argument("--dry", action="store_true", help="run checks & stats without writing parquet")
    ap.add_argument("--check", action="store_true", help="run built-in schema/key/tie verification after writing")
    args = ap.parse_args()

    if not args.dry and not args.out:
        ap.error("--out is required unless --dry is set")

    base = Path(args.base_dir)
    cache = base / "cache"
    bigbet = base / "bigbet"

    mf = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    block_h = mf["block_H"]  # list of {"name": ..., "path": ..., "weight": float}
    block_g = mf.get("block_G", [])
    beta = float(mf.get("beta", 0.0))
    w_a = float(mf.get("w_a", 0.65))
    g_dose = float(mf.get("g_dose", 0.89))
    w_old = float(mf.get("w_old", 0.0))
    anchor_kd7 = float(mf.get("anchor_kd7", 0.0))

    assert len(block_h) >= 1, "block_H must be non-empty"
    assert 0.0 <= beta <= 1.0, f"bad beta={beta}"
    assert 0.0 < w_a <= 1.0, f"bad w_a={w_a}"
    assert not (beta > 0.0 and len(block_g) == 0), "beta > 0 requires block_G"
    assert not (anchor_kd7 > 0.0 and w_old > 0.0), "do not double-count kd7"

    key = np.load(cache / "key.npy")
    feed = (key >> 32).astype(np.int32)
    item = (key & 0xFFFFFFFF).astype(np.int32)
    st, ct, fi, feeds = struct_from_sorted_feed(feed)
    W = lambda v: wzp(v, st, ct, fi)
    A7 = np.load(cache / "eq_kd7.npy").astype(np.float64)
    B = np.load(cache / "Efresh.npy").astype(np.float64)

    def rd(p, c="score"):
        t = pl.read_parquet(str(p), columns=["feed_id", "item_id", c]).with_columns(
            ((pl.col("feed_id").cast(pl.Int64) * (1 << 32)) + pl.col("item_id").cast(pl.Int64)).alias("key")
        ).sort("key")
        assert np.array_equal(t["key"].to_numpy(), key), f"key mismatch: {p}"
        v = t[c].to_numpy().astype(np.float64)
        assert np.isfinite(v).all(), f"non-finite values: {p}"
        return v

    def fz(x, ddof):
        mu = np.add.reduceat(x, st) / ct
        d = x - mu[fi]
        sd = np.maximum(np.sqrt(np.add.reduceat(d * d, st) / np.maximum(ct - ddof, 1)), 1e-9)
        return d / sd[fi]

    def wcorr(a, b):
        return float((fz(a, 0) * fz(b, 0)).mean())

    def ranks(s):
        o = np.lexsort((-s, fi))
        r = np.empty(len(s), np.int64)
        r[o] = np.arange(len(s))
        return r - st[fi]

    summary = {
        "slot": mf.get("slot", mf.get("name", "")),
        "mode": "P2a_sep" if (block_g and beta > 0.0) else "P1",
        "w_old": w_old,
        "anchor_kd7": anchor_kd7,
        "beta": beta,
        "w_a": w_a,
        "g_dose": g_dose,
        "block_H": [],
        "block_G": [],
    }

    Ah = w_old * A7
    sum_wh = w_old
    for idx, rec in enumerate(block_h):
        p = resolve_pred_path(rec["path"], base)
        wt = float(rec["weight"])
        assert wt > 0.0, f"non-positive weight in block_H: {rec}"
        z = fz(rd(p), 0)
        Ah = Ah + wt * z
        sum_wh += wt
        sha = sha256_file(p)
        c_old = wcorr(A7, z)
        print(f"H[{idx:02d}] {rec.get('name', p.name):16s} w={wt:.6f} sha={sha[:12]} corr_kd7={c_old:.4f}", flush=True)
        summary["block_H"].append({
            "name": rec.get("name", p.name),
            "path": str(p),
            "weight": wt,
            "sha256": sha,
            "corr_kd7": round(c_old, 6),
        })
    print(f"Block H total weight = {sum_wh:.6f} ({len(block_h)} models)", flush=True)

    Ag = None
    sum_wg = 0.0
    if block_g:
        Ag = np.zeros_like(Ah)
        for idx, rec in enumerate(block_g):
            p = resolve_pred_path(rec["path"], base)
            wt = float(rec["weight"])
            assert wt > 0.0, f"non-positive weight in block_G: {rec}"
            z = fz(rd(p), 0)
            Ag = Ag + wt * z
            sum_wg += wt
            sha = sha256_file(p)
            c_old = wcorr(A7, z)
            c_h = wcorr(Ah, z)
            print(f"G[{idx:02d}] {rec.get('name', p.name):16s} w={wt:.6f} sha={sha[:12]} corr_kd7={c_old:.4f} corr_H={c_h:.4f}", flush=True)
            summary["block_G"].append({
                "name": rec.get("name", p.name),
                "path": str(p),
                "weight": wt,
                "sha256": sha,
                "corr_kd7": round(c_old, 6),
                "corr_H": round(c_h, 6),
            })
        print(f"Block G total weight = {sum_wg:.6f} ({len(block_g)} models)", flush=True)

    c_H_kd7 = wcorr(Ah, A7)
    c_G_kd7 = wcorr(Ag, A7) if Ag is not None else None
    c_H_G = wcorr(Ah, Ag) if Ag is not None else None
    print(
        f"MODE={summary['mode']} | nH={len(block_h)} nG={len(block_g)} "
        f"| beta={beta:.3f} w_a={w_a:.3f} g_dose={g_dose:.3f} "
        f"| corr(H,kd7)={c_H_kd7:.4f}"
        + (f" corr(G,kd7)={c_G_kd7:.4f} corr(H,G)={c_H_G:.4f}" if Ag is not None else ""),
        flush=True,
    )

    g = rd(bigbet / "g_test.parquet", "g")
    sel = np.load(bigbet / "qwin_lost_test.npy")
    assert len(sel) == len(key)

    WB = W(B)
    M_main = 0.5 * WB + 0.5 * W(A7)
    M_q7 = 0.5 * WB + 0.5 * W(fz(A7, 1) + 0.89 * g * sel)

    WA_H = W(fz(Ah, 1) + g_dose * g * sel)
    if Ag is not None and beta > 0.0:
        WA_G = W(fz(Ag, 1) + g_dose * g * sel)
        WA_new = (1.0 - beta) * WA_H + beta * WA_G
        del WA_G
    else:
        WA_new = WA_H
    del WA_H

    if anchor_kd7 > 0.0:
        WA_kd7 = W(fz(A7, 1) + g_dose * g * sel)
        WA = anchor_kd7 * WA_kd7 + (1.0 - anchor_kd7) * WA_new
        del WA_kd7, WA_new
    else:
        WA = WA_new

    c_WA_WB = wcorr(WA, WB)
    print(f"corr(WA, WB)={c_WA_WB:.4f}", flush=True)
    M_h = (1.0 - w_a) * WB + w_a * WA
    del WA

    r7, rh, r0 = ranks(M_q7), ranks(M_h), ranks(M_main)
    nd, mad = None, None
    ref_mqwin = bigbet / "FD_M_QWIN_wzp50_Efresh631_kd7_glost.parquet"
    if ref_mqwin.is_file():
        old = rd(ref_mqwin)
        r_old = ranks(old)
        nd = int((r_old != r7).sum())
        mad = float(np.abs(old - M_q7).max())
        print(f"self-check M_QWIN: diff_ranks={nd}, max_abs_diff={mad:.2e}", flush=True)
        assert nd == 0, "self-check failed: M_QWIN not reproduced"

    split_stats = {}
    pub_path = cache / "pub_canon_feed.npy"
    scd_path = cache / "scored_canon_feed.npy"
    feeds_path = cache / "feeds.npy"
    if pub_path.is_file() and scd_path.is_file() and feeds_path.is_file():
        pub = np.load(pub_path).astype(bool)
        scd = np.load(scd_path).astype(bool)
        assert np.array_equal(np.load(feeds_path), feeds)
        top = lambda r: np.add.reduceat(np.where(r == 0, np.arange(len(r)), 0), st)
        t0_, t7_, th_ = top(r0), top(r7), top(rh)
        disc = lambda r: np.where(r < 30, 1.0 / np.log2(r + 2.0), 0.0)

        def model_se(s0, ra, rb, alpha, m):
            z = alpha * s0
            mx = np.maximum.reduceat(z, st)[fi]
            e = np.exp(z - mx)
            p = e / np.add.reduceat(e, st)[fi]
            dd = disc(rb) - disc(ra)
            m1 = np.add.reduceat(p * dd, st)
            m2 = np.add.reduceat(p * dd * dd, st)
            var = np.maximum(m2 - m1 * m1, 0)
            n = m.sum()
            return m1[m].sum() / n, np.sqrt(var[m].sum()) / n

        ALPHA, RATIO = 0.924, 0.802
        for nm, m in (("Public", scd & pub), ("Private", scd & ~pub)):
            _, s7h = model_se(M_q7, r7, rh, ALPHA, m)
            _, s0h = model_se(M_main, r0, rh, ALPHA, m)
            top1_q = float(100 * (t7_ != th_)[m].mean())
            top1_m = float(100 * (t0_ != th_)[m].mean())
            rr_q = float(100 * (r7 != rh)[m[fi]].mean())
            se_q = float(1e3 * s7h * RATIO)
            se_m = float(1e3 * s0h * RATIO)
            print(
                f"{nm}: feeds={m.sum()} | top1_diff vs M_QWIN={top1_q:.2f}% vs main={top1_m:.2f}% | "
                f"row_rank_diff={rr_q:.1f}% | SE vs M_QWIN={se_q:.3f}e-3 vs main={se_m:.3f}e-3",
                flush=True,
            )
            split_stats[nm] = {
                "feeds": int(m.sum()),
                "top1_diff_mqwin_pct": round(top1_q, 4),
                "row_rank_diff_mqwin_pct": round(rr_q, 4),
                "se_vs_mqwin_e3": round(se_q, 4),
            }

    s32 = M_h.astype(np.float32)
    o = np.lexsort((-rh, fi))
    so, fo = s32[o], fi[o]
    ties = int(((so[1:] == so[:-1]) & (fo[1:] == fo[:-1])).sum())
    print(f"float32 ties before untie: {ties}", flush=True)
    if ties:
        for i in range(1, len(so)):
            if fo[i] == fo[i - 1] and so[i] <= so[i - 1]:
                so[i] = np.nextafter(so[i - 1], np.float32(np.inf))
        s32[o] = so
    assert np.array_equal(ranks(s32.astype(np.float64)), rh), "float32 order differs from float64"

    summary["correlations"] = {
        "H_kd7": round(c_H_kd7, 6),
        "G_kd7": round(c_G_kd7, 6) if c_G_kd7 is not None else None,
        "H_G": round(c_H_G, 6) if c_H_G is not None else None,
        "WA_WB": round(c_WA_WB, 6),
    }
    summary["self_check"] = {"diff_ranks": nd, "max_abs_diff": mad, "float32_ties": ties}
    summary["splits"] = split_stats

    if args.dry:
        print(f"DRY RUN OK ({time.time() - t0:.1f}s)", flush=True)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        pl.DataFrame({"feed_id": feed, "item_id": item, "score": s32}).write_parquet(args.out, compression="zstd")
        sha_out = sha256_file(args.out)
        nbytes = os.path.getsize(args.out)
        print(f"WRITTEN {args.out} bytes={nbytes} sha256={sha_out} ({time.time() - t0:.1f}s)", flush=True)
        summary["output"] = {"path": str(args.out), "bytes": nbytes, "sha256": sha_out}
        if args.check:
            K = ["feed_id", "item_id"]
            smp_raw = pl.read_parquet(args.sample)
            c_raw = pl.read_parquet(args.out)
            assert c_raw.schema == smp_raw.schema, f"schema mismatch: {c_raw.schema} vs {smp_raw.schema}"
            assert c_raw.height == smp_raw.height, f"height mismatch: {c_raw.height} vs {smp_raw.height}"
            c_s = c_raw.sort(K, maintain_order=True)
            smp_s = smp_raw.sort(K, maintain_order=True)
            assert c_s.select(K).equals(smp_s.select(K)), "keys mismatch vs sample_submission"
            sc = c_s["score"].to_numpy()
            assert c_s["score"].null_count() == 0 and np.isfinite(sc).all(), "non-finite scores"
            oo = np.lexsort((sc, fi))
            ss = sc[oo]
            ties_after = int(((ss[1:] == ss[:-1]) & (fi[oo][1:] == fi[oo][:-1])).sum())
            assert ties_after == 0, f"ties after write: {ties_after}"
            print(f"[CHECK_FINAL_V3 PASS] rows={c_raw.height} ties=0 range=[{sc.min():.4f}, {sc.max():.4f}]", flush=True)

    if args.summary_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"SUMMARY JSON -> {args.summary_json}", flush=True)


if __name__ == "__main__":
    main()
