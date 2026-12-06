"""06.12: «бюджет +7e-3 на Public» — где по лентам val (режим, похожий на Public: будущее до 96 ч) может лежать прибавка.
Группы лент по тому, что видно о позитиве в будущем потоке (feats/lead_rnd/val, поток val ∪ test):
  S0 — у позитива нет будущих показов за 96 ч (канал слеп);  S1 — показы есть, скачка f5 нет;  S2 — скачок f5 (Δf5 за 96 ч > thr).
Для каждой: доля лент, NDCG без канала (eq_kd7_voff), с каналом «свой день» (eq_kd7_day), поток 96 ч вверх (eq_kd7_v96up96); потолок группы.
Плюс правило без меток: товары со скачком f5 после ленты — вперёд (внутри — по нашему скору); сколько сеть недобирает от канала.
  python budget_public.py"""
import glob
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import ndcg_per_feed  # noqa: E402

R = Path(r"D:\avitoTech\competition\runs")
LD = Path(r"D:\avitoTech\feats\lead_rnd\val")
rows = {k: [] for k in ("fid", "ts", "item", "y", "f5", "fut", "dt1", "d51", "d96", "n96", "ncand")}
for f in sorted(glob.glob(r"D:\avitoTech\competition\competition\val\impressions\*.parquet")):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "item_id", "target", "f5"])
    it = t.column("item_id").combine_chunks()
    lens = np.diff(it.offsets.to_numpy())
    n = int(lens.sum())
    z = np.load(LD / (Path(f).name + ".npz"))
    assert int(z["nrows"][0]) == n, f
    fut = np.zeros(n, bool); dt1 = np.full(n, np.inf, np.float32); d51 = np.zeros(n, np.float32)
    d96 = np.zeros(n, np.float32); n96 = np.zeros(n, np.int32)
    ix = z["idx"]
    n96[ix] = z["n"][:, 4]; fut[ix] = z["n"][:, 4] > 0
    dt1[ix] = z["dt1"]; d51[ix] = z["d51"]; d96[ix] = z["d5l"][:, 4]
    rows["fid"].append(np.repeat(t.column("feed_id").to_numpy(), lens))
    rows["ts"].append(np.repeat(t.column("timestamp").to_numpy(), lens))
    rows["ncand"].append(np.repeat(lens, lens))
    rows["item"].append(it.values.to_numpy())
    rows["y"].append(t.column("target").combine_chunks().values.to_numpy())
    rows["f5"].append(t.column("f5").combine_chunks().values.to_numpy())
    for k, v in (("fut", fut), ("dt1", dt1), ("d51", d51), ("d96", d96), ("n96", n96)):
        rows[k].append(v)
X = {k: np.concatenate(v) for k, v in rows.items()}
key = (X["fid"].astype(np.int64) << 32) | X["item"].astype(np.int64)
o = np.argsort(key)
X = {k: v[o] for k, v in X.items()}
key = key[o]


def score(name):
    t = pq.read_table(R / name / "val_pred.parquet", columns=["feed_id", "item_id", "score"])
    k = (t.column("feed_id").to_numpy().astype(np.int64) << 32) | t.column("item_id").to_numpy().astype(np.int64)
    oo = np.argsort(k)
    assert np.array_equal(k[oo], key), name
    return t.column("score").to_numpy()[oo].astype(np.float64)


S = {m: score(m) for m in ("eq_kd7_voff", "eq_kd7_day", "eq_kd7_v96", "eq_kd7_v96up96")}
fid, y = X["fid"], X["y"].astype(np.float64)
day = (X["ts"].astype(np.int64) + 3 * 3600) // 86400 - 20702


def per_feed(s):
    f, v = ndcg_per_feed(fid, s, y)
    return np.asarray(f).astype(np.int64), np.asarray(v, np.float64)


F, base = per_feed(S["eq_kd7_voff"])
N = {m: per_feed(s)[1] for m, s in S.items()}
first = np.searchsorted(fid, F)                        # строки отсортированы по feed_id
fday = day[first]
ncand = X["ncand"][first]


def feed_any(mask):
    return np.add.reduceat(mask.astype(np.int64), first) > 0


THR = 0.01
pos = y > 0
seg = np.where(feed_any(pos & (X["d96"] > THR)), 2, np.where(feed_any(pos & X["fut"]), 1, 0))
nfeed = len(F)
print(f"лент {nfeed}, строк {len(y)}; режимы (среднее NDCG): " + ", ".join(f"{m} {N[m].mean():.5f}" for m in N))
print(f"\nГруппы лент по позитиву (скачок f5 за 96 ч > {THR}):")
print(f"{'группа':<34}{'доля':>7}{'без канала':>12}{'свой день':>11}{'96ч':>9}{'96ч вверх':>11}{'запас до 1':>12}{'вклад запаса':>14}")
names = {0: "S0 нет будущих показов", 1: "S1 показы есть, скачка нет", 2: "S2 скачок f5"}
for g in (0, 1, 2):
    m = seg == g
    sh = m.mean()
    v = {k: N[k][m].mean() for k in N}
    print(f"{names[g]:<34}{sh:>7.3f}{v['eq_kd7_voff']:>12.4f}{v['eq_kd7_day']:>11.4f}{v['eq_kd7_v96']:>9.4f}{v['eq_kd7_v96up96']:>11.4f}"
          f"{1 - v['eq_kd7_v96up96']:>12.4f}{sh * (1 - v['eq_kd7_v96up96']):>14.4f}")
# негативы со скачком — «ложные улики»
neg_jump = feed_any(~pos & (X["d96"] > THR))
print(f"\nлент с негативом со скачком: {neg_jump.mean():.3f}; среди S2 — {neg_jump[seg == 2].mean():.3f}")
# скачок на «полу» (f5 сейчас ≤ 0.02) — самая сильная улика
floor = X["f5"] <= 0.02
for nm, mrow in (("скачок у позитива на полу f5", pos & floor & (X["d96"] > THR)),):
    print(f"доля лент: {nm} — {feed_any(mrow).mean():.3f}")

# правило без меток: товары со скачком вперёд, внутри — наш скор (режим 96 ч вверх)
s0 = S["eq_kd7_v96up96"]
zs = (s0 - s0.mean()) / s0.std()
print("\nПравило «скачок f5 после ленты — вперёд» поверх eq_kd7_v96up96 (Δ к нему, всего / S2 / д16 / д18):")
for thr in (0.005, 0.01, 0.03, 0.1):
    for bonus in (0.5, 1.0, 3.0, 100.0):
        s = zs + bonus * (X["d96"] > thr)
        v = per_feed(s)[1]
        d = v - N["eq_kd7_v96up96"]
        print(f"  thr {thr:<6} бонус {bonus:<6}: {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}  S2 {d[seg == 2].mean():+.4f}"
              f"  д16 {d[fday == 16].mean():+.5f}  д18 {d[fday == 18].mean():+.5f}")
# потолок: S2 — позитив со скачком идеально наверх (оракул по метке, только для бюджета)
s = zs + 100.0 * (pos & (X["d96"] > THR))
v = per_feed(s)[1]
print(f"\nОракул «позитив со скачком — первым»: {v.mean() - N['eq_kd7_v96up96'].mean():+.5f} ко всему val")
# длина ленты
for lo, hi in ((0, 30), (30, 85), (85, 10 ** 6)):
    m = (ncand >= lo) & (ncand < hi)
    print(f"длина {lo}–{hi}: доля {m.mean():.3f}, NDCG 96ч вверх {N['eq_kd7_v96up96'][m].mean():.4f}, канал (96ч вверх − без) {(N['eq_kd7_v96up96'] - base)[m].mean():+.4f}")

# калибровка канала при длинном окне: смесь z(с каналом) и z(без канала) с весом lam
def fz(s):
    out = np.empty_like(s)
    for a, b in zip(first, np.append(first[1:], len(s))):
        v = s[a:b]; sd = v.std()
        out[a:b] = (v - v.mean()) / (sd if sd > 0 else 1.0)
    return out
Zc, Zo = fz(S["eq_kd7_v96up96"]), fz(S["eq_kd7_voff"])
Zd = fz(S["eq_kd7_day"])
print("\nВес канала lam: z = lam·z(96ч вверх) + (1−lam)·z(без канала); Δ к lam=1 (всего, д16, д18, S0, S2):")
for lam in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0):
    v = per_feed(lam * Zc + (1 - lam) * Zo)[1]
    d = v - N["eq_kd7_v96up96"]
    print(f"  lam {lam:<5}: {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}  д16 {d[fday == 16].mean():+.5f}  д18 {d[fday == 18].mean():+.5f}"
          f"  S0 {d[seg == 0].mean():+.4f}  S2 {d[seg == 2].mean():+.4f}")
