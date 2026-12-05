"""F1: кэши для задачи F. Строки и истории: val, test, поток train (14 файлов, i%37==3, дни 11-13), val2."""
import os, sys, ctypes, time
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
D = r"D:\avitoTech\competition\competition"; V2 = r"D:\avitoTech\val2"
C = r"D:\avitoTech\tmp\fable\cache"
T0 = time.time()

def load(files, dmin=None, tgt=True):
    R = {k: [] for k in ["feed", "ts", "user", "nc", "nh", "item", "cat", "f5", "f4", "target", "hi", "het", "hsrc"]}
    for f in files:
        cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", "f4", "f5", "history__item_id", "history__event_type", "history__event_source"]
        names = pq.ParquetFile(f).schema_arrow.names
        ht = "target" in names and tgt
        t = pq.read_table(f, columns=cols + (["target"] if ht else []))
        ts = t["timestamp"].to_numpy().astype(np.int64)
        day = (ts + 3 * 3600) // 86400 - 20702
        keep = np.ones(len(ts), bool) if dmin is None else day >= dmin
        def lst(c, dt):
            a = t[c].combine_chunks(); off = a.offsets.to_numpy(); ln = np.diff(off)
            v = a.values.to_numpy(zero_copy_only=False)[off[0]:off[-1]]
            return v[np.repeat(keep, ln)].astype(dt), ln[keep]
        it, nc = lst("item_id", np.int64)
        hi, nh = lst("history__item_id", np.int64)
        R["feed"].append(t["feed_id"].to_numpy()[keep].astype(np.int64)); R["ts"].append(ts[keep]); R["user"].append(t["user_id"].to_numpy()[keep].astype(np.int64))
        R["nc"].append(nc); R["nh"].append(nh); R["item"].append(it); R["hi"].append(hi)
        R["cat"].append(lst("category_id", np.int32)[0]); R["f5"].append(lst("f5", np.float32)[0]); R["f4"].append(lst("f4", np.float32)[0])
        R["target"].append(lst("target", np.int8)[0] if ht else np.full(len(it), -1, np.int8))
        R["het"].append(lst("history__event_type", np.int8)[0]); R["hsrc"].append(lst("history__event_source", np.int8)[0])
    return {k: np.concatenate(v) for k, v in R.items()}

tr = parts(D, "train")
jobs = {"val": (parts(D, "val"), None), "test": (parts(D, "test"), None), "v2": (parts(V2, "train"), None),
        "strA": ([f for i, f in enumerate(tr) if i % 37 == 3], 11), "strB": ([f for i, f in enumerate(tr) if i % 37 == 5], 11)}
for nm, (files, dmin) in jobs.items():
    p = os.path.join(C, f"f_{nm}.npz")
    if os.path.exists(p): continue
    z = load(files, dmin)
    np.savez(p + ".tmp.npz", **z); os.replace(p + ".tmp.npz", p)
    print(f"[{time.time()-T0:.0f}s] {nm}: лент {len(z['feed'])}, строк {len(z['item'])}, событий {len(z['hi'])}", flush=True)
    if nm == "val":
        et, sr = z["het"], z["hsrc"]
        import collections
        c = collections.Counter(zip(et.tolist(), sr.tolist()))
        print("типы событий (et,src): доля", {k: round(v / len(et), 4) for k, v in sorted(c.items(), key=lambda x: -x[1])[:15]})
