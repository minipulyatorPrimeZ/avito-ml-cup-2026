# G5: аудит согласованности канала train/test
import glob, os, sys, numpy as np, pyarrow.parquet as pq, filecmp
D = r"D:\avitoTech\competition\competition"; W = np.array([2., 6, 24, 48, 96])
def dayh(ts): return (ts + 3*3600)//86400 - 20702, ((ts + 3*3600) % 86400)/3600.0
# 1. границы времени
C = np.load(r"D:\avitoTech\tmp\fable\cache\g\oof_rows.npz")
ts = C["ts"]; feed = C["feed"]; st = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]; fts = ts[st]; d, h = dayh(fts)
print("train (32 файла): день: лент, мин. час, макс. час")
for k in np.unique(d): print(f"  д{k}: {np.sum(d==k)}  {h[d==k].min():.2f}  {h[d==k].max():.2f}", end=";")
print()
def split_rows(sp):
    out = []
    for f in sorted(glob.glob(os.path.join(D, sp, "impressions", "*.parquet"))):
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "item_id"]); ln = np.diff(t.column("item_id").combine_chunks().offsets.to_numpy())
        z = np.load(os.path.join(r"D:\avitoTech\feats\lead_rnd", sp, os.path.basename(f) + ".npz")); nr = int(ln.sum()); assert int(z["nrows"][0]) == nr
        n = np.zeros((nr, 5), np.float32); n[z["idx"]] = z["n"]
        out.append((t.column("timestamp").to_numpy().astype(np.int64), ln, n, t.column("user_id").to_numpy()))
        a = os.path.join(r"D:\avitoTech\feats\lead", sp, os.path.basename(f) + ".npz"); b = os.path.join(r"D:\avitoTech\feats\lead_rnd", sp, os.path.basename(f) + ".npz")
        assert filecmp.cmp(a, b, shallow=False), "lead_rnd != lead: " + f
    return out
for sp in ("test", "val"):
    R = split_rows(sp); fts = np.concatenate([r[0] for r in R]); ln = np.concatenate([r[1] for r in R]); n = np.concatenate([r[2] for r in R]); us = np.concatenate([r[3] for r in R])
    d, h = dayh(fts)
    print(f"{sp}: lead_rnd == lead побайтно; лент {len(fts)}, показов {ln.sum():,}")
    for k in np.unique(d): print(f"  д{k}: лент {np.sum(d==k)}, показов {ln[d==k].sum():,}, часы {h[d==k].min():.2f}–{h[d==k].max():.2f}")
    if sp == "test":
        end = (23 + 20702 + 1)*86400 - 3*3600; av = (end - fts)/3600.0
        j = np.searchsorted(W, np.minimum(av, 96), side="right") - 1
        o = np.argsort(fts); npub = int(0.3*len(fts)); priv = np.zeros(len(fts), bool); priv[o[npub:]] = True   # грубо: приват = поздние 70% лент
        rj = np.repeat(j, ln); rp = np.repeat(priv, ln); rd = np.repeat(d, ln)
        has = np.where(rj >= 0, n[np.arange(len(n)), np.maximum(rj, 0)], 0) > 0
        print("  окно ленты test (все / приват≈поздние 70%):", {("нет" if k < 0 else int(W[k])): (round(float(np.mean(j == k)), 3), round(float(np.mean(j[priv] == k)), 3)) for k in range(-1, 5)})
        print("  покрытие (есть показ в окне сети): все %.3f, паблик %.3f, приват %.3f; по дням: " % (has.mean(), has[~rp].mean(), has[rp].mean()) + ", ".join(f"д{k} {has[rd==k].mean():.3f}" for k in np.unique(d)))
        print("  покрытие test по окнам (все строки, окно фикс.):", [round(float((n[:, k] > 0)[np.repeat(av >= W[k], ln)].mean()), 3) for k in range(5)])
        ul, uc = np.unique(us[us != 0], return_counts=True); print(f"  пользователей с 2+ лентами в test: {np.mean(uc > 1):.4f}; лент у них {uc[uc > 1].sum()}; анонимов {np.sum(us == 0)}")
# 2. train-строки: покрытие по окнам при том же правиле, случайные ленты и все
ts = C["ts"]; q = C["q"]; n = C["n"]; d, _ = dayh(ts); end_day = np.where(d <= 8, 8, 13); av = ((end_day + 20702 + 1)*86400 - 3*3600 - ts)/3600.0
for nm, m in (("train OOF все ленты", np.ones(len(ts), bool)), ("train OOF q>0.9", q > 0.9), ("train OOF q<0.5", q < 0.5)):
    print(f"{nm}: покрытие по окнам (строки с av ≥ окна):", [round(float((n[:, k] > 0)[m & (av >= W[k])].mean()), 3) for k in range(5)],
          " n при показе, 48 ч: %.2f" % n[:, 3][m & (av >= 48) & (n[:, 3] > 0)].mean())
# 3. какое окно получает OOF-предсказание (всё доступное): доля строк с мёртвым окном 96 ч
j = np.searchsorted(W, np.minimum(av, 96), side="right") - 1
print("окно при OOF-предсказании (доля строк):", {("нет" if k < 0 else int(W[k])): round(float(np.mean(j == k)), 3) for k in range(-1, 5)}, "| по q>0.9:", {("нет" if k < 0 else int(W[k])): round(float(np.mean(j[q > 0.9] == k)), 3) for k in range(-1, 5)})
# 4. float16: точность d51
z = np.load(glob.glob(r"D:\avitoTech\feats\lead_rnd\test\*.npz")[0]); d51 = z["d51"].astype(np.float32)
print("test d51: доля точных нулей %.3f; |d|<1e-3 и ≠0: %.4f; квантиль |d| 50/90: %.4f/%.4f; dt1 макс %.1f" % ((d51 == 0).mean(), ((np.abs(d51) < 1e-3) & (d51 != 0)).mean(), *np.percentile(np.abs(d51), [50, 90]), z["dt1"].astype(np.float32).max()))
