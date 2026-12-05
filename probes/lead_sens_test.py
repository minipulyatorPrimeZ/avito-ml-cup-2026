"""20.11: чувствительность сетей к длине окна будущего на test: 1 − corr(z полного окна, z окна tc0/tc1) по сети (паблик-доля отдельно).
Вопрос: реагирует ли s65 (GELU) на длинное окно сильнее/иначе, чем трансформеры ReLU (s50, s54, s56, s62)."""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R = r"D:\avitoTech\competition\runs"
D = r"D:\avitoTech\competition\competition"
NETS = ["nn_cv_lead_s50", "nn_cv_lead_s54", "nn_cv_lead_do05_s56", "nn_cv_lead_all_s62", "nn_cv_lead_gelu_s65",
        "nn_pair12_lead_e12_s55", "nn_pair12_lead_e16_s64"]

parts = [pq.read_table(f, columns=["feed_id", "timestamp"]).to_pandas() for f in sorted(glob.glob(os.path.join(D, "test", "impressions", "*.parquet")))]
t = pd.concat(parts).drop_duplicates("feed_id").set_index("feed_id")
pubq = t.timestamp.quantile(0.30)


def z(path):
    df = pd.read_parquet(path, columns=["feed_id", "item_id", "score"]).sort_values(["feed_id", "item_id"], kind="stable").reset_index(drop=True)
    s = df.score.astype(np.float64)
    g = s.groupby(df.feed_id)
    return df.feed_id.values, ((s - g.transform("mean")) / (g.transform("std").fillna(1.0) + 1e-9)).values


Z = {}
for n in NETS:
    fid, zf = z(os.path.join(R, n, "submission.parquet"))
    _, z0 = z(os.path.join(R, n + "_tc0", "submission.parquet"))
    _, z1 = z(os.path.join(R, n + "_tc1", "submission.parquet"))
    pub = (t.timestamp.reindex(fid).values <= pubq)
    Z[n] = (zf, z0, z1)
    r0 = 1 - np.corrcoef(zf[pub], z0[pub])[0, 1]
    r1 = 1 - np.corrcoef(zf[pub], z1[pub])[0, 1]
    print(f"{n:26s} паблик-доля: 1−corr(полное, tc0) {r0:.4f}   1−corr(полное, tc1) {r1:.4f}", flush=True)

# сдвиг, который даёт длинное окно (полное − tc0), у s65 и у s54: совпадает ли направление
for a, b in [("nn_cv_lead_gelu_s65", "nn_cv_lead_s54"), ("nn_cv_lead_gelu_s65", "nn_cv_lead_s50"), ("nn_cv_lead_s54", "nn_cv_lead_s50"), ("nn_cv_lead_do05_s56", "nn_cv_lead_s50")]:
    da = Z[a][0] - Z[a][1]
    db = Z[b][0] - Z[b][1]
    print(f"сдвиг длинного окна: corr({a}, {b}) = {np.corrcoef(da[pub], db[pub])[0, 1]:.3f}, |сдвиг| {np.abs(da[pub]).mean():.4f} / {np.abs(db[pub]).mean():.4f}", flush=True)
