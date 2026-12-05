"""E1–E4: CPU fp32 против сохранённых предсказаний (GPU bf16); эмуляция bf16; инвариантность к батчу, перестановке, fast path."""
import sys, time
import fb
import numpy as np, torch

run = sys.argv[1]
nfiles = int(sys.argv[2]) if len(sys.argv) > 2 else None
t0 = time.time()
model, cfg, _ = fb.load_model(run)
E = fb.setup(cfg)
B = fb.val_batches(E, cfg["hmax"], files=nfiles)
print(f"{run}: батчей {len(B)}, подготовка {time.time() - t0:.0f}s", flush=True)
t0 = time.time()
ref = fb.predict(model, B)
print(f"CPU fp32: {time.time() - t0:.0f}s", flush=True)
feed, tgt = ref["feed_id"], ref["target"]
st = fb.stored(run)
sel = np.isin(st["feed_id"], np.unique(feed))
st = {k: v[sel] for k, v in st.items()}
s_st = fb.align(st, ref)
print(f"ничьи: сохранённые (GPU bf16) {fb.ties(feed, s_st):.5f}, CPU fp32 {fb.ties(feed, ref['score']):.5f}")
print(f"|разность скоров| CPU fp32 - GPU bf16: среднее {np.abs(ref['score'] - s_st).mean():.4f}, 99% {np.quantile(np.abs(ref['score'] - s_st), 0.99):.4f}; std скора в ленте ~{np.std(ref['score']):.3f}")
fb.paired("E1 CPU fp32 против сохранённого GPU bf16", feed, ref["score"], s_st, tgt)

# E1b: эмуляция bf16 только для матрицы cos (einsum под autocast на GPU считается в bf16)
_ein = torch.einsum
def q(x):
    return x.to(torch.bfloat16).float()
for nm, f in [("выход einsum округлён до bf16", lambda eq, a_, b_: q(_ein(eq, a_, b_))),
              ("входы и выход einsum в bf16", lambda eq, a_, b_: q(_ein(eq, q(a_), q(b_))))]:
    torch.einsum = f
    r = fb.predict(model, B)
    torch.einsum = _ein
    print(f"[{nm}] ничьи {fb.ties(feed, r['score']):.5f}; |разность| с fp32: среднее {np.abs(r['score'] - ref['score']).mean():.4f}; с GPU: {np.abs(r['score'] - s_st).mean():.4f}")
    fb.paired(f"E1b CPU fp32 против CPU с cos в bf16 ({nm})", feed, ref["score"], r["score"], tgt)
    fb.paired(f"E1c CPU с cos в bf16 против сохранённого GPU", feed, r["score"], s_st, tgt)

# E4: fast path выключен
torch.backends.mha.set_fastpath_enabled(False)
r = fb.predict(model, B)
torch.backends.mha.set_fastpath_enabled(True)
print(f"E4 fast path выкл: max|разность| {np.abs(r['score'] - ref['score']).max():.2e}")
fb.paired("E4 без fast path против с ним", feed, r["score"], ref["score"], tgt)

# E3: перестановка кандидатов внутри ленты (обратный порядок)
def rev(b):
    b = dict(b)
    m = b["c_mask"]
    Bn, M = m.shape
    n = m.sum(1)
    idx = np.tile(np.arange(M), (Bn, 1))
    for i in range(Bn):
        idx[i, :n[i]] = np.arange(n[i])[::-1]
    for k, v in list(b.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[:2] == (Bn, M) and k not in ("h_mask", "h_emb", "h_cat", "h_et", "h_src", "user"):
            b[k] = np.take_along_axis(v, idx.reshape(Bn, M, *([1] * (v.ndim - 2))), 1)
    return b

r = fb.predict(model, B, hook=rev)
s = fb.align(r, ref)
print(f"E3 перестановка кандидатов: max|разность| {np.abs(s - ref['score']).max():.2e}, среднее {np.abs(s - ref['score']).mean():.2e}")
fb.paired("E3 перестановка против исходного", feed, s, ref["score"], tgt)

# E2: другая упаковка батчей (каждая лента отдельно = без паддинга; и мелкие батчи)
for tok, mbs in [(12000, 256), (10 ** 9, 1)]:
    t0 = time.time()
    B2 = fb.val_batches(E, cfg["hmax"], tokens=tok, max_bs=mbs, files=nfiles)
    r = fb.predict(model, B2)
    s = fb.align(r, ref)
    dd = np.abs(s - ref["score"])
    print(f"E2 tokens={tok} max_bs={mbs}: батчей {len(B2)}, {time.time() - t0:.0f}s, max|разность| {dd.max():.2e}, среднее {dd.mean():.2e}, доля > 1e-3: {(dd > 1e-3).mean():.5f}")
    d = fb.paired(f"E2 max_bs={mbs} против базовой упаковки", feed, s, ref["score"], tgt)
    if mbs == 1:
        # какие ленты изменились
        fmax = {}
        o = np.argsort(feed, kind="stable")
        uf, st_ = np.unique(feed[o], return_index=True)
        mx = np.maximum.reduceat(dd[o], st_)
        nh = {int(b["feed_id"][0]): int(b["h_mask"].sum()) for b in B2}
        h = np.array([nh[int(x)] for x in uf])
        for lo, hi in [(0, 0), (1, 12), (13, 10 ** 6)]:
            k = (h >= lo) & (h <= hi)
            print(f"   событий истории {lo}..{hi}: лент {k.sum()}, лент с max|разность| > 1e-3: {(mx[k] > 1e-3).sum()}, медиана max {np.median(mx[k]) if k.any() else 0:.2e}")
print("готово", flush=True)
