"""Почему новые ансамбли переносятся на паблик лучше: где на val сосредоточен их выигрыш над старыми.
Пары: eq_n4 − eq_v5 (паблик +0.0015, val +0.0004), eq6_f32 − eq_v6s2 (паблик +0.0014, val −0.0004). Срезы: доля холодных кандидатов ленты
(товара нет в индексе covis P3 = ни в одной истории train), дни 16/18. Затем перевзвешивание val под долю холодных в test."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed, parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
R = Path(r"D:\avitoTech\competition\runs")
CV = Path(r"D:\avitoTech\feats\covis_nn")


def cold_share(split, key):
    out = {}
    for f in parts(D, split):
        t = pq.read_table(f, columns=["feed_id", "item_id"])
        off = t.column("item_id").combine_chunks().offsets.to_numpy()
        x = np.load(CV / split / (Path(f).name + ".npz"))[key]
        cold = (x[:, 2].astype(np.float32) == 0)
        for r, fid in enumerate(t.column("feed_id").to_numpy()):
            out[int(fid)] = float(cold[off[r]:off[r + 1]].mean())
    return out


cs_val = cold_share("val", "x3")
cs_test = cold_share("test", "x3")
print(f"доля холодных кандидатов по лентам: val среднее {np.mean(list(cs_val.values())):.3f}, test {np.mean(list(cs_test.values())):.3f}")
tt = pa.concat_tables([pq.read_table(p, columns=["feed_id", "timestamp"]) for p in parts(D, "val")])
dmap = dict(zip(tt.column("feed_id").to_numpy().tolist(), ((tt.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702).tolist()))
cache = {}


def zrun(run):
    if run not in cache:
        t = pq.read_table(R / run / "val_pred.parquet").to_pandas().sort_values(["feed_id", "item_id"]).reset_index(drop=True)
        g = t.groupby("feed_id").score
        t["z"] = (t.score - g.transform("mean")) / (g.transform("std") + 1e-9)
        cache[run] = t
    return cache[run]


def nd(spec):
    parts_ = spec.split("+")
    t = zrun(parts_[0])
    s = t.z.values.copy()
    for r in parts_[1:]:
        s += zrun(r).z.values
    f, v = ndcg_per_feed(t.feed_id.values, s, t.target.values)
    return f, v


EQN4 = "nn_cv_e12s3+nn_cv_e12s4+nn_pair12_s36+nn_pair12_s37"
EQV5 = "nn_cv_e12+nn_cv_e16+nn_pair24_e12+nn_pair12_e12"
EQ6 = "nn_cv_e12s3_f32+nn_cv_e12s3_f32+nn_cv_e12s4_f32+nn_cv_e12s4_f32+nn_pair12_s36_f32+nn_pair12_s37_f32+nn_pair24_s38_f32+nn_pair12_s39_f32"
EQV6S2 = "nn_cv_e12+nn_cv_e16+nn_pair24_e12+nn_pair12_e12+nn_pair12_s33+tr_stack5+tr_stack5"
# веса под test: доля холодных ленты test по корзинам / то же в val
cv_ = np.array(list(cs_val.values()))
ct_ = np.array(list(cs_test.values()))
edges = np.quantile(np.r_[cv_, ct_], np.linspace(0, 1, 11))
edges[-1] += 1e-9
hv = np.histogram(cv_, edges)[0] / len(cv_)
ht = np.histogram(ct_, edges)[0] / len(ct_)
for nm, a, b, pub in (("eq_n4 − eq_v5", EQN4, EQV5, 0.0015), ("eq6_f32 − eq_v6s2", EQ6, EQV6S2, 0.0014)):
    f, va = nd(a)
    _, vb = nd(b)
    d = va - vb
    cs = np.array([cs_val[int(x)] for x in f])
    day = np.array([dmap[int(x)] for x in f])
    q = np.quantile(cs, [1 / 3, 2 / 3])
    out = []
    for lo, hi, lab in ((-1, q[0], "мало холодных"), (q[0], q[1], "средне"), (q[1], 2, "много холодных")):
        m = (cs > lo) & (cs <= hi)
        out.append(f"{lab} ({cs[m].mean():.2f}): {d[m].mean():+.4f} ± {d[m].std() / np.sqrt(m.sum()):.4f}")
    b_ = np.clip(np.digitize(cs, edges) - 1, 0, len(hv) - 1)
    w = (ht / np.maximum(hv, 1e-9))[b_]
    dw = (d * w).sum() / w.sum()
    print(f"\n{nm}: паблик {pub:+.4f}; val {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f})")
    print("  по доле холодных: " + "; ".join(out))
    print(f"  val, перевзвешенный под долю холодных в test: {dw:+.4f}", flush=True)
