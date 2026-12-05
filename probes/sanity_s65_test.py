"""20.11: паблик eq_L8g (L8b − s54 + s65) −0.0008 к eq_L8b при val +0.0007. Проверка: не испорчены ли тестовые предсказания s65.
Для каждой сети L8b + s65: корреляция внутрилентовых z-скоров с z-суммой остальных членов L8b (без самой сети) — на val и на test
(test по дням 20–23 и паблик-доля = первые 30% лент по времени)."""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"D:\avitoTech\competition\runs"
D = r"D:\avitoTech\competition\competition"
NETS = ["nn_pair12_lead_e12_s55", "nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e16_s64",
        "nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62", "nn_cv_lead_gelu_s65"]
L8B = NETS[:8]


def load(split):
    fn = "val_pred.parquet" if split == "val" else "submission.parquet"
    base = None
    Z = {}
    for n in NETS:
        df = pd.read_parquet(os.path.join(R, n, fn), columns=["feed_id", "item_id", "score"])
        df = df.sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
        if base is None:
            base = df[["feed_id", "item_id"]]
        else:
            assert (base.feed_id.values == df.feed_id.values).all() and (base.item_id.values == df.item_id.values).all()
        s = df.score.astype(np.float64)
        assert np.isfinite(s).all(), n
        g = s.groupby(df.feed_id)
        z = ((s - g.transform("mean")) / (g.transform("std").fillna(1.0) + 1e-9)).values
        Z[n] = z
        print(f"  {split} {n:28s} raw mean {s.mean():9.4f} std {s.std():8.4f}", flush=True)
    return base, Z


def corr(a, b, m=None):
    if m is not None:
        a, b = a[m], b[m]
    return np.corrcoef(a, b)[0, 1]


def test_days():
    parts = []
    for f in sorted(glob.glob(os.path.join(D, "test", "impressions", "*.parquet"))):
        parts.append(pq.read_table(f, columns=["feed_id", "timestamp"]).to_pandas())
    t = pd.concat(parts).drop_duplicates("feed_id")
    t["day"] = (t.timestamp.astype(np.int64) + 3 * 3600) // 86400 - 20702
    q = t.timestamp.quantile(0.30)
    t["pub"] = t.timestamp <= q
    return t.set_index("feed_id")


for split in ["val", "test"]:
    base, Z = load(split)
    masks = {"все": None}
    if split == "test":
        t = test_days()
        fid = base.feed_id.values
        day = t.day.reindex(fid).values
        pub = t.pub.reindex(fid).values.astype(bool)
        masks.update({"паблик": pub, "д20": day == 20, "д21": day == 21, "д22": day == 22, "д23": day == 23})
    for n in NETS:
        others = [m for m in L8B if m != n]
        S = np.sum([Z[m] for m in others], axis=0)
        same = [m for m in others if (("cv" in m) == ("cv" in n))]
        Sf = np.sum([Z[m] for m in same], axis=0)
        line = "  ".join(f"{k} {corr(Z[n], S, mk):.4f}/{corr(Z[n], Sf, mk):.4f}" for k, mk in masks.items())
        print(f"{split} {n:28s} corr с остальными L8b (все/своё семейство): {line}", flush=True)
