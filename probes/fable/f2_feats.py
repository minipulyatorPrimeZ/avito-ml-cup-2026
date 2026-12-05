"""F2: признаки каналов будущего (кроме Δf5) для строк val2 по потоку train (дни 11-13, плотность test) и для val по потоку val∪test.
Поток без лент тех же пользователей (user != 0) и без самих оцениваемых лент. Выход: cache\f2_<tag>.npz"""
import os, sys, ctypes, time
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np
C = r"D:\avitoTech\tmp\fable\cache"
T0 = time.time()
L = lambda n: dict(np.load(os.path.join(C, f"f_{n}.npz")))
def log(*a): print(f"[{time.time()-T0:.0f}s]", *a, flush=True)

def cat(zs):
    return {k: np.concatenate([z[k] for z in zs]) for k in zs[0]}

def sub_feeds(z, keep):
    o = {k: z[k][keep] for k in ("feed", "ts", "user", "nc", "nh")}
    kc = np.repeat(keep, z["nc"]); kh = np.repeat(keep, z["nh"])
    for k in ("item", "cat", "f5", "f4", "target"): o[k] = z[k][kc]
    for k in ("hi", "het", "hsrc"): o[k] = z[k][kh]
    return o

def rsum(cs, lo, hi):  # сумма по [lo, hi) через префиксные суммы
    return cs[hi] - cs[lo]

def build(E, S, tag, t_end):
    """E — оцениваемые ленты, S — поток. t_end(ts) -> конец непрерывного куска (сек)."""
    n = len(E["item"])
    ts = np.repeat(E["ts"], E["nc"]); it = E["item"]
    base = (it << 32) + ts
    F = {}
    te = t_end(ts)
    F["h_end"] = ((te - ts) / 3600.0).astype(np.float32)
    # ---------- показы (B, C) ----------
    sts = np.repeat(S["ts"], S["nc"]); key = (S["item"] << 32) + sts
    o = np.argsort(key, kind="stable"); key = key[o]; sts_o = sts[o]; sf5 = S["f5"][o]
    lo = np.searchsorted(key, base, "left"); hi = np.searchsorted(key, base, "right")
    i0 = np.searchsorted(key, it << 32, "left"); i1 = np.searchsorted(key, (it + 1) << 32, "left")
    endk = np.searchsorted(key, (it << 32) + te, "right")
    F["n_fut"] = (endk - hi).astype(np.float32); F["n_past"] = (lo - i0).astype(np.float32)
    for w in (6, 24):
        F[f"n_fut{w}"] = (np.minimum(np.searchsorted(key, base + w * 3600, "right"), endk) - hi).astype(np.float32)
        F[f"n_past{w}"] = (lo - np.maximum(np.searchsorted(key, base - w * 3600, "left"), i0)).astype(np.float32)
    N = len(key)
    hf = F["n_fut"] > 0; hp = F["n_past"] > 0
    j = np.minimum(hi, N - 1)
    F["dt_next"] = np.where(hf, (sts_o[j] - ts) / 3600.0, np.nan).astype(np.float32)
    F["d5_next"] = np.where(hf, sf5[j] - E["f5"], np.nan).astype(np.float32)
    jl = np.maximum(endk - 1, 0)
    F["dt_last"] = np.where(hf, (sts_o[jl] - ts) / 3600.0, np.nan).astype(np.float32)   # последний показ в куске: «исчезновение» = te - это
    F["d5_last"] = np.where(hf, sf5[jl] - E["f5"], np.nan).astype(np.float32)
    jp = np.maximum(lo - 1, 0)
    F["dt_prev"] = np.where(hp, (ts - sts_o[jp]) / 3600.0, np.nan).astype(np.float32)
    F["d5_prev"] = np.where(hp, E["f5"] - sf5[jp], np.nan).astype(np.float32)
    log(tag, "показы: покрытие будущим", hf.mean(), "прошлым", hp.mean())
    # ---------- истории (A) ----------
    hfeed = np.repeat(np.arange(len(S["ts"])), S["nh"])
    off = np.r_[0, np.cumsum(S["nh"])]
    pos = np.arange(len(hfeed)) - off[hfeed]
    hts = S["ts"][hfeed]; hit = S["hi"]
    et, sr = S["het"], S["hsrc"]
    # одна запись на (товар, лента потока): первая (самая свежая) позиция, флаги типов по всем вхождениям
    k2 = hit * (len(S["ts"]) + 1) + hfeed
    o2 = np.lexsort((pos, k2)); k2s = k2[o2]
    first = np.r_[True, k2s[1:] != k2s[:-1]]
    gid = np.cumsum(first) - 1; ng = gid[-1] + 1
    cnt = np.bincount(gid, minlength=ng)
    fl = lambda m: np.bincount(gid, weights=m[o2].astype(np.float64), minlength=ng) > 0
    g_item = hit[o2][first]; g_ts = hts[o2][first]; g_pos = pos[o2][first]; g_nh = S["nh"][hfeed[o2][first]]
    g_et = et[o2][first]; g_sr = sr[o2][first]
    cols = {"all": np.ones(ng), "c11": fl((et == 1) & (sr == 1)), "c1x": fl((et == 1) & (sr != 1)), "e2": fl(et == 2), "e3": fl(et == 3),
            "e4": fl(et == 4), "e56": fl((et == 5) | (et == 6)), "e789": fl(et >= 7), "rep": cnt > 1,
            "p8": g_pos < 8, "p32": g_pos < 32, "p8c11": (g_pos < 8) & (g_et == 1) & (g_sr == 1), "p32c11": (g_pos < 32) & (g_et == 1) & (g_sr == 1),
            "ipos": 1.0 / (1.0 + g_pos), "rpos": 1.0 - g_pos / np.maximum(g_nh, 1)}
    gk = (g_item << 32) + g_ts
    o3 = np.argsort(gk, kind="stable"); gk = gk[o3]; g_ts3 = g_ts[o3]
    lo = np.searchsorted(gk, base, "left"); hi = np.searchsorted(gk, base, "right")
    i0 = np.searchsorted(gk, it << 32, "left"); endk = np.searchsorted(gk, (it << 32) + te, "right")
    w24 = np.minimum(np.searchsorted(gk, base + 24 * 3600, "right"), endk)
    for nm, c in cols.items():
        cs = np.r_[0.0, np.cumsum(np.asarray(c, np.float64)[o3])]
        F[f"hf_{nm}"] = rsum(cs, hi, endk).astype(np.float32)
        F[f"hp_{nm}"] = rsum(cs, i0, lo).astype(np.float32)
        if nm in ("all", "c11", "p8", "p8c11"):
            F[f"hf24_{nm}"] = rsum(cs, hi, w24).astype(np.float32)
    NG = len(gk)
    hf = F["hf_all"] > 0
    F["hf_dt1"] = np.where(hf, (g_ts3[np.minimum(hi, NG - 1)] - ts) / 3600.0, np.nan).astype(np.float32)
    log(tag, "истории: покрытие будущими", hf.mean(), "прошлыми", (F["hp_all"] > 0).mean(), "c11 буд", (F["hf_c11"] > 0).mean(), "p8 буд", (F["hf_p8"] > 0).mean())
    y = E["target"]
    if (y >= 0).all():
        b = y.mean()
        for nm in ("hf_all", "hp_all", "hf_c11", "hp_c11", "hf_p8", "hf_p8c11", "hf_e2", "hf_e3", "hf_e4", "hf_e56", "n_fut", "n_past"):
            m = F[nm] > 0
            log(f"   {nm}>0: доля строк {m.mean():.4f}, доля позитивов {m[y == 1].mean():.4f}, CTR/база {y[m].mean() / b:.2f}")
    F["feed"] = np.repeat(E["feed"], E["nc"]); F["item"] = it; F["target"] = y; F["ts"] = ts
    F["f5"] = E["f5"]; F["f4"] = E["f4"]; F["cat"] = E["cat"]
    np.savez(os.path.join(C, f"f2_{tag}.tmp.npz"), **F); os.replace(os.path.join(C, f"f2_{tag}.tmp.npz"), os.path.join(C, f"f2_{tag}.npz"))
    log(tag, "сохранено", n)

def clean_stream(S, E):
    us = np.unique(E["user"]); us = us[us != 0]
    keep = ~(np.isin(S["user"], us)) & ~np.isin(S["feed"], E["feed"])
    log("поток: лент", len(keep), "после удаления пользователей оцениваемых лент", keep.sum())
    return sub_feeds(S, keep)

day_end = lambda d: (d + 20702 + 1) * 86400 - 3 * 3600
which = sys.argv[1:] or ["v2A", "v2AB", "val"]
if "v2A" in which or "v2AB" in which:
    E = L("v2"); A = L("strA"); B = L("strB")
    te = lambda ts: np.full(len(ts), day_end(13), np.int64)
    if "v2A" in which: build(E, clean_stream(A, E), "v2A", te)
    if "v2AB" in which: build(E, clean_stream(cat([A, B]), E), "v2AB", te)
if "val" in which:
    V = L("val"); T = L("test")
    VT = cat([V, T]); u, c = np.unique(VT["user"], return_counts=True)
    S = clean_stream(VT, {"user": u[(c > 1) & (u != 0)], "feed": np.array([-1])})   # без лент пользователей с 2+ лентами в val∪test (поздняя история того же пользователя)
    # val: окно 96 ч (как *_vfull)
    build(V, S, "val96", lambda ts: ts + 96 * 3600)
    build(V, S, "valall", lambda ts: np.full(len(ts), day_end(23), np.int64))
