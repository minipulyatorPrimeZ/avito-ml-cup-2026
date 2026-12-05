"""Разрыв val → паблик (−0.0063): форма лент. Паблик = первые 30% test по времени (сб 26.09 + утро вс), val — вт 22.09 и чт 24.09.
Сравнить распределения числа кандидатов, длины истории, доли кликов из ленты в истории между val, паблик- и приват-частью test (только последние ленты
пользователей — как в метрике), затем перевзвесить val (eq6_f32) под паблик и приват по числу кандидатов (и длине истории) — сколько разрыва объясняет форма."""
import runpy
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

g = runpy.run_path(r"D:\avitoTech\tmp\gap_probe.py", run_name="lib")
nd = g["nd"]
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"


def shape(split):
    rows = []
    for f in parts(D, split):
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id", "history__event_type", "history__event_source"])
        nc = np.diff(t.column("item_id").combine_chunks().offsets.to_numpy())
        hc = t.column("history__item_id").combine_chunks()
        ho = hc.offsets.to_numpy()
        et = t.column("history__event_type").combine_chunks().flatten().to_numpy()
        es = t.column("history__event_source").combine_chunks().flatten().to_numpy()
        clk = ((et == 1) & (es == 1)).astype(np.float64)
        cs = np.concatenate([[0], np.cumsum(clk)])
        nh = np.diff(ho)
        rows.append(pd.DataFrame({"feed_id": t.column("feed_id").to_numpy(), "ts": t.column("timestamp").to_numpy(),
                                  "user_id": t.column("user_id").to_numpy(), "nc": nc, "nh": nh,
                                  "clk": (cs[ho[1:]] - cs[ho[:-1]]) / np.maximum(nh, 1)}))
    d = pd.concat(rows, ignore_index=True)
    d["day"] = (d.ts + 3 * 3600) // 86400 - 20702
    d["hour"] = ((d.ts + 3 * 3600) % 86400) // 3600
    return d


v = shape("val")
te = shape("test")
te = te.sort_values("ts")
last = te[te.user_id != 0].groupby("user_id").ts.transform("max") == te[te.user_id != 0].ts
te_s = pd.concat([te[te.user_id != 0][last.values], te[te.user_id == 0]]).sort_values("ts")  # анонимы почти все уйдут; оставлю для формы
te_s = te[te.user_id != 0][last.values].sort_values("ts")
cut = te.ts.quantile(0.3)
pub, prv = te_s[te_s.ts <= cut], te_s[te_s.ts > cut]
print(f"val лент {len(v)}; test последних лент {len(te_s)}: паблик {len(pub)}, приват {len(prv)}; граница {pd.to_datetime(cut + 3 * 3600, unit='s')}", flush=True)
for nm, d in (("val д16", v[v.day == 16]), ("val д18", v[v.day == 18]), ("паблик", pub), ("приват", prv)):
    print(f"  {nm:8s} кандидатов ср {d.nc.mean():6.1f} мед {d.nc.median():5.0f} | история ср {d.nh.mean():5.1f}, доля 256 {np.mean(d.nh >= 256):.3f} | "
          f"кликов из ленты в истории {d.clk.mean():.3f} | час (МСК) ср {d.hour.mean():.1f}", flush=True)
for dd in sorted(te_s.day.unique()):
    d = te_s[te_s.day == dd]
    print(f"  test день {dd}: лент {len(d)}, кандидатов ср {d.nc.mean():.1f}, история {d.nh.mean():.1f}", flush=True)

f, s = nd("+".join(["nn_cv_e12s3_f32"] * 2 + ["nn_cv_e12s4_f32"] * 2 + ["nn_pair12_s36_f32", "nn_pair12_s37_f32", "nn_pair24_s38_f32", "nn_pair12_s39_f32"]))
e = pd.Series(s, index=f)
vv = v.set_index("feed_id").reindex(e.index)
vv["nd"] = e.values
print(f"\neq6_f32 val {e.mean():.5f}", flush=True)
# зависимость NDCG от числа кандидатов на val
qb = np.quantile(vv.nc, np.linspace(0, 1, 11))
qb[0], qb[-1] = -1, 1e9
vv["b"] = np.clip(np.digitize(vv.nc, qb) - 1, 0, 9)
print("  NDCG по децилям числа кандидатов: " + " ".join(f"{vv.nc[vv.b == k].median():.0f}:{vv.nd[vv.b == k].mean():.3f}" for k in range(10)), flush=True)
hb = np.quantile(vv.nh, np.linspace(0, 1, 6))
hb[0], hb[-1] = -1, 1e9
vv["hb"] = np.clip(np.digitize(vv.nh, hb) - 1, 0, 4)
for nm, d in (("паблик", pub), ("приват", prv)):
    for cols, lab in ((["b"], "кандидаты"), (["b", "hb"], "кандидаты × история")):
        d = d.copy()
        d["b"] = np.clip(np.digitize(d.nc, qb) - 1, 0, 9)
        d["hb"] = np.clip(np.digitize(d.nh, hb) - 1, 0, 4)
        pt = d.groupby(cols).size() / len(d)
        pv = vv.groupby(cols).size() / len(vv)
        w = (pt / pv).reindex(pd.MultiIndex.from_frame(vv[cols]) if len(cols) > 1 else vv[cols[0]]).fillna(0).values
        print(f"  val перевзвешенный под {nm} ({lab}): {np.average(vv.nd, weights=w):.5f} ({np.average(vv.nd, weights=w) - e.mean():+.4f})", flush=True)
