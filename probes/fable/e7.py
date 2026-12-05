"""E7: эффект fp32-инференса в бленде (pair s36 + trans e12s4), z-score в ленте."""
import fb, numpy as np
def z(feed, s):
    o = np.argsort(feed, kind="stable"); f = feed[o]; x = s[o].astype(np.float64)
    st = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]; n = np.diff(np.r_[st, len(f)]); g = np.repeat(np.arange(len(st)), n)
    mu = np.bincount(g, x) / n; sd = np.sqrt(np.maximum(np.bincount(g, x * x) / n - mu ** 2, 1e-12))
    out = np.empty(len(s)); out[o] = (x - mu[g]) / sd[g]; return out
ref = None; zc = 0; zs = 0
for run in ["nn_pair12_s36", "nn_cv_e12s4"]:
    fb.nr.ISTAT = fb.nr.ISTAT  # окно одно и то же (3)
    model, cfg, _ = fb.load_model(run)
    E = fb.setup(cfg)
    fb.nr.COVIS_PAIR = bool(cfg.get("pair_cv"))
    r = fb.predict(model, fb.val_batches(E, cfg["hmax"]))
    if ref is None:
        ref = r
        s = r["score"]
    else:
        s = fb.align(r, ref)
    st = fb.stored(run)
    zc = zc + z(ref["feed_id"], s); zs = zs + z(ref["feed_id"], fb.align(st, ref))
fb.paired("E7 бленд fp32 (CPU) против бленда сохранённых (GPU bf16)", ref["feed_id"], zc, zs, ref["target"])
