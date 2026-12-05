"""Нечисловые значения во входах сети: f1..f5, istat, covis, covis_pair, past, эмбеддинг пользователя."""
import os, sys, glob
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, r"D:\avitoTech\competition")
import numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
from common import parts, L
D = Path(r"D:\avitoTech\competition\competition"); F = Path(r"D:\avitoTech\feats")
def bad(x):
    x = np.asarray(x)
    return int((~np.isfinite(x.astype(np.float64))).sum()) if x.dtype.kind == "f" else 0
for split, fs in [("val", parts(D, "val")), ("test", parts(D, "test")), ("train", parts(D, "train")[::64])]:
    nb = {k: 0 for k in ["f1", "f2", "f3", "f4", "f5"]}; nulls = 0; rng = [1e9, -1e9]; n = 0; cat = [10**9, -10**9]; hc = [10**9, -10**9]; et = [10**9, -10**9]
    for f in fs:
        t = pq.read_table(f, columns=["f1", "f2", "f3", "f4", "f5", "category_id", "history__category_id", "history__event_type", "user_embedding"])
        for k in nb:
            c = t.column(k); nulls += c.null_count
            v = L(c).flat(); nulls += int(pc.sum(pc.is_null(pc.list_flatten(c.combine_chunks()))).as_py() or 0)
            nb[k] += bad(v); rng = [min(rng[0], np.nanmin(v)), max(rng[1], np.nanmax(v))]; n += len(v)
        for nm, acc in [("category_id", cat), ("history__category_id", hc), ("history__event_type", et)]:
            v = L(t.column(nm)).flat()
            if len(v): acc[0], acc[1] = min(acc[0], int(v.min())), max(acc[1], int(v.max()))
        nulls += t.column("user_embedding").null_count
    print(f"{split}: файлов {len(fs)}, значений f {n}, нечисловых {nb}, null {nulls}, диапазон f {rng}, category {cat}, hist cat {hc}, event_type {et}")
z = np.load(F / "istats.npz")
print("istats:", {k: bad(z[k]) for k in z.files if bad(z[k])} or "нечисловых нет", "| min e:", min(float(z[f"{a}_e_{b}"].min()) for a in ("item", "user") for b in "ABC"), "min n:", min(float(z[f"{a}_n_{b}"].min()) for a in ("item", "user") for b in "ABC"))
for name in ["covis_nn", "covis_pair", "past_nn"]:
    for split in ["val", "test", "train"]:
        fs = sorted(glob.glob(str(F / name / split / "*.npz")))
        fs = fs if split != "train" else fs[::64]
        tot = {}; mx = {}
        for f in fs:
            zz = np.load(f)
            for k in zz.files:
                a = zz[k]
                if a.dtype.kind == "f":
                    tot[k] = tot.get(k, 0) + bad(a)
                    if a.size: mx[k] = max(mx.get(k, 0.0), float(np.nanmax(np.abs(np.where(np.isfinite(a), a, 0)))))
        print(f"{name}/{split}: файлов {len(fs)}, нечисловых {tot}, max|x| { {k: round(v, 2) for k, v in mx.items()} }")
