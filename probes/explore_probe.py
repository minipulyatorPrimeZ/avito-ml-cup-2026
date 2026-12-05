"""«Исследовательские» кандидаты (категории нет во всей истории ленты) против знакомых: калибровка факт/ожидание сети nn_pair12_s36 по квантилям f3
(интерес к категории по оценке Авито) и f1 − f3 (поправка Авито для товара). Ровно ≈ 1 — сеть использует f3 и там; рост с f3 — недоиспользует."""
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
p = pq.read_table(r"D:\avitoTech\competition\runs\nn_pair12_s36\val_pred.parquet").to_pandas()
sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))
EX, F3, F13, Y, X = [], [], [], [], []
for f in parts(D, "val"):
    t = pq.read_table(f, columns=["feed_id", "item_id", "category_id", "f1", "f3", "target", "history__category_id"])
    for fid, items, cats, f1, f3, y, hc in zip(*(t.column(c).to_pylist() for c in t.column_names)):
        y = np.asarray(y, np.float64)
        if y.sum() == 0:
            continue
        s = np.array([sc[(fid, x)] for x in items])
        pr = np.exp(s - s.max())
        pr /= pr.sum()
        hs = set(hc or [])
        EX.append(np.array([c not in hs for c in cats]))
        F3.append(np.asarray(f3, np.float64))
        F13.append(np.asarray(f1, np.float64) - np.asarray(f3, np.float64))
        Y.append(y)
        X.append(pr * y.sum())
EX, F3, F13, Y, X = map(np.concatenate, (EX, F3, F13, Y, X))
print(f"кандидатов {len(Y):,}; исследовательских {EX.mean():.3f}; их доля среди кликов {Y[EX].sum() / Y.sum():.3f}; O/E {Y[EX].sum() / X[EX].sum():.3f} "
      f"(знакомые {Y[~EX].sum() / X[~EX].sum():.3f})")
for nm, v in (("f3", F3), ("f1−f3", F13)):
    for grp, m0 in (("исследовательские", EX), ("знакомые", ~EX)):
        qs = np.quantile(v[m0], [0.2, 0.4, 0.6, 0.8])
        out = []
        for a, b in zip(np.r_[-9, qs], np.r_[qs, 9]):
            m = m0 & (v >= a) & (v < b)
            out.append(f"{Y[m].sum() / X[m].sum():.2f}±{np.sqrt(Y[m].sum()) / X[m].sum():.2f}")
        print(f"{nm:6s} {grp:17s} по квинтилям (низ → верх): " + ", ".join(out), flush=True)
