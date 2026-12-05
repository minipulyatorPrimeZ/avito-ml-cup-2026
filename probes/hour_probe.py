"""Время суток × категория: сеть не видит времени. Если предпочтение категорий зависит от часа, то факт/ожидание (ожидание = softmax сети × число
кликов ленты) по ячейкам (категория, часовая корзина) будет разбросан сильнее, чем шум. Сеть: nn_pair12_s36 (val) и OOF на 32 не виденных файлах train
(только случайные ленты q > 0.9 — без позиционного сдвига). Мера: избыточная дисперсия log(O/E) по ячейкам сверх пуассоновской."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
R = Path(r"D:\avitoTech\competition\runs\nn_pair12_s36")
HB = np.array([0, 6, 10, 14, 18, 22, 24])


def collect(files, preds, keep=None):
    p = pa.concat_tables([pq.read_table(f) for f in preds]).to_pandas()
    sc = dict(zip(zip(p.feed_id.values.tolist(), p.item_id.values.tolist()), p.score.values.tolist()))
    C, H, Y, X = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "category_id", "target"])
        for fid, ts, items, cats, y in zip(*(t.column(c).to_pylist() for c in t.column_names)):
            if keep is not None and fid not in keep:
                continue
            y = np.asarray(y, np.float64)
            k = y.sum()
            if k == 0:
                continue
            s = np.array([sc[(fid, x)] for x in items])
            pr = np.exp(s - s.max())
            pr /= pr.sum()
            hour = ((ts + 3 * 3600) % 86400) // 3600
            C.append(np.asarray(cats))
            H.append(np.full(len(items), np.digitize(hour, HB) - 1))
            Y.append(y)
            X.append(pr * k)
    return np.concatenate(C), np.concatenate(H), np.concatenate(Y), np.concatenate(X)


def report(name, C, H, Y, X):
    top = [c for c, _ in sorted(((c, Y[C == c].sum()) for c in np.unique(C)), key=lambda z: -z[1])[:15]]
    chi, dof, rows = 0.0, 0, []
    for c in top:
        cm = C == c
        oc, ec = Y[cm].sum(), X[cm].sum()
        line = []
        for h in range(len(HB) - 1):
            m = cm & (H == h)
            o, e = Y[m].sum(), X[m].sum()
            if e < 15:
                line.append("   —  ")
                continue
            # ожидание внутри категории перенормировано: смотрим только сдвиг по часам относительно своей категории
            e2 = e * oc / ec
            chi += (o - e2) ** 2 / e2
            dof += 1
            line.append(f"{o / e2:5.2f}")
        dof -= 1
        rows.append(f"  кат {c:3d} (кликов {int(oc):5d}, O/E {oc / ec:.2f}): " + " ".join(line))
    print(f"\n== {name}: часы {list(zip(HB[:-1], HB[1:]))}")
    print("\n".join(rows))
    print(f"  хи-квадрат сдвига по часам внутри категорий: {chi:.1f} на {dof} ст. св. (≈ {dof} ± {np.sqrt(2 * dof):.1f}, если сигнала нет)", flush=True)


report("val, nn_pair12_s36", *collect(parts(D, "val"), [R / "val_pred.parquet"]))
z = np.load(r"D:\avitoTech\feats\rnd.npz")
keep = set(z["feed_id"][z["q"] > 0.9].tolist())
oof = sorted((R / "oof_train").glob("*.parquet"))
trf = [f for f in parts(D, "train") if (R / "oof_train" / Path(f).name).exists()]
report("train OOF, случайные ленты q > 0.9", *collect(trf, oof, keep))
