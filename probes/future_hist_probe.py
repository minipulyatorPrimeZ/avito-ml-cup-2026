# -*- coding: utf-8 -*-
"""02.12: «будущая популярность из чужих историй» (идея из hivaze: leave-user-out-счётчики со снимками других, в т. ч. более поздними;
у них удаление семьи популярности −0.0023 / −0.0074; у нас закрыто только post-hoc, +0.0004 ± 0.0004).
Вопросы: (1) покрытие — у какой доли кандидатов val / test товар встречается в БОЛЕЕ ПОЗДНИХ историях других пользователей (val + test),
и сколько из них НЕ покрыто каналом f5 (товар не встречается кандидатом в более поздних лентах других); отдельно холодные;
(2) сигнал на val — AUC внутри ленты (позитив против негативов) по числу таких вхождений, всего и там, где канала нет;
(3) post-hoc поверх eq_hz7: z + a·log1p(c), a подбирается на одном дне, проверка на другом."""
import glob
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D = Path(r"D:/avitoTech/competition/competition")
RUNS = Path(r"D:/avitoTech/competition/runs")
CV = Path(r"D:/avitoTech/feats/covis_nn")


def load(split):
    R = {k: [] for k in ("hf", "hi", "hu", "ht", "cf", "ci", "cu", "ct", "cold")}
    base = 0
    for f in sorted(glob.glob(str(D / split / "impressions" / "*.parquet"))):
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id"])
        fid = t.column("feed_id").to_numpy().astype(np.int64); ts = t.column("timestamp").to_numpy().astype(np.int64)
        u = t.column("user_id").to_numpy().astype(np.int64).copy()
        an = u == 0; u[an] = -(np.flatnonzero(an) + base + 1 + (10 ** 9 if split == "test" else 0))  # аноним — каждая лента свой человек
        base += len(u)
        h = t.column("history__item_id").combine_chunks(); hl = np.diff(h.offsets.to_numpy())
        c = t.column("item_id").combine_chunks(); cl = np.diff(c.offsets.to_numpy())
        R["hf"].append(np.repeat(fid, hl)); R["hi"].append(h.flatten().to_numpy()); R["hu"].append(np.repeat(u, hl)); R["ht"].append(np.repeat(ts, hl))
        R["cf"].append(np.repeat(fid, cl)); R["ci"].append(c.flatten().to_numpy()); R["cu"].append(np.repeat(u, cl)); R["ct"].append(np.repeat(ts, cl))
        R["cold"].append(np.load(CV / split / (Path(f).name + ".npz"))["x3"][:, 2] == 0)
    return {k: np.concatenate(v) for k, v in R.items()}


V, T = load("val"), load("test")
print("val: кандидатов", len(V["ci"]), "событий истории", len(V["hi"]), "| test:", len(T["ci"]), len(T["hi"]), flush=True)
items = np.unique(np.concatenate([V["hi"], T["hi"], V["ci"], T["ci"]]))
dense = lambda x: np.searchsorted(items, x).astype(np.int64)
SH = np.int64(1) << 31


def later_index(fs, its, us, tss):
    """уникальные (лента, товар) → отсортированный ключ (товар, время) и (товар, пользователь, время) для вычитания своего"""
    k = np.unique(np.stack([fs, dense(its)], 1), axis=0)
    # время и пользователь ленты
    return k


def build(parts, kind):
    fs = np.concatenate([p[kind + "f"] for p in parts]); it = np.concatenate([p[kind + "i"] for p in parts])
    us = np.concatenate([p[kind + "u"] for p in parts]); tt = np.concatenate([p[kind + "t"] for p in parts])
    di = dense(it)
    key_f = fs * np.int64(50_000_000) + di            # дедуп (лента, товар)
    _, first = np.unique(key_f, return_index=True)
    di, us, tt = di[first], us[first], tt[first]
    k1 = np.sort(di * SH + tt)
    # свой пользователь: (товар, пользователь) → отсортированные времена
    o = np.lexsort((tt, us, di))
    return k1, (di[o], us[o], tt[o])


def count_later(idx, qi, qu, qt):
    k1, (di, us, tt) = idx
    d = dense(qi)
    tot = np.searchsorted(k1, d * SH + SH - 1, "right") - np.searchsorted(k1, d * SH + qt, "right")
    # вычесть свои более поздние: поиск по (товар, пользователь) — через лексикографический ключ на структурах
    rec = np.rec.fromarrays([di, us, tt]); q_hi = np.rec.fromarrays([d, qu, np.full(len(d), 2 ** 62)]); q_lo = np.rec.fromarrays([d, qu, qt])
    own = np.searchsorted(rec, q_hi, "right") - np.searchsorted(rec, q_lo, "right")
    return tot - own


HI = build([V, T], "h")   # истории val + test
CI = build([V, T], "c")   # кандидаты val + test (канал f5 есть, если товар — кандидат в более поздней ленте)
res = {}
for nm, P in (("val", V), ("test", T)):
    ch = count_later(HI, P["ci"], P["cu"], P["ct"]); cc = count_later(CI, P["ci"], P["cu"], P["ct"])
    res[nm] = (ch, cc)
    cold = P["cold"]
    print(f"\n{nm}: доля кандидатов с будущими чужими историями {np.mean(ch > 0):.3f} (холодные {np.mean(ch[cold] > 0):.3f}); "
          f"с каналом (будущие показы) {np.mean(cc > 0):.3f} (холодные {np.mean(cc[cold] > 0):.3f}); "
          f"истории есть, канала нет {np.mean((ch > 0) & (cc == 0)):.3f} (холодные {np.mean((ch[cold] > 0) & (cc[cold] == 0)):.3f})", flush=True)

# сигнал на val: метки из val_pred
t0 = pq.read_table(RUNS / "nn_hz_lead_e10_s86" / "val_pred.parquet", columns=["feed_id", "item_id", "target"]).to_pandas()
key = V["cf"] * np.int64(1 << 32) + V["ci"]; kp = t0.feed_id.values.astype(np.int64) * (1 << 32) + t0.item_id.values
o = np.argsort(key); pos = o[np.searchsorted(key[o], kp)]; assert np.array_equal(key[pos], kp)
ch, cc = res["val"][0][pos], res["val"][1][pos]; y = t0.target.values > 0; f = t0.feed_id.values
cold = V["cold"][pos]; day = (V["ct"][pos] + 3 * 3600) // 86400 - 20702


def auc_in_feed(x, m):
    """средняя по лентам вероятность, что позитив выше случайного негатива той же ленты (ничьи — 0.5), только строки m"""
    import pandas as pd
    d = pd.DataFrame({"f": f[m], "x": x[m], "y": y[m]})
    d["r"] = d.groupby("f").x.rank(method="average")
    g = d.groupby("f").agg(n=("y", "size"), p=("y", "sum"))
    sp = d[d.y].groupby("f").r.sum()
    g = g.join(sp.rename("sr")).dropna()
    g = g[(g.p > 0) & (g.n > g.p)]
    a = (g.sr - g.p * (g.p + 1) / 2) / (g.p * (g.n - g.p))
    return a.mean(), len(g)


for nm, m in (("все", np.ones(len(y), bool)), ("нет канала", cc == 0), ("холодные", cold), ("холодные без канала", cold & (cc == 0))):
    a, k = auc_in_feed(np.log1p(ch), m)
    print(f"AUC внутри ленты log1p(будущие чужие истории), {nm}: {a:.4f} (лент {k}); доля позитивов с c>0 {np.mean(ch[m & y] > 0):.3f}, негативов {np.mean(ch[m & ~y] > 0):.3f}")
