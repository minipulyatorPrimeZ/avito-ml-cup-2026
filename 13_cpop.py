#!/usr/bin/env python3
"""
Популярность товара «в своём периоде» для nn_rank.py --cpop (без меток, без утечки своего клика).

Для строки (лента пользователя u, день d) считаем по ОПОРНОЙ выборке чужих лент того же периода:
  ch — сколько разных пользователей выборки имеют товар в истории;
  cc — в скольких лентах выборки товар был кандидатом.
Опорные выборки (по одной ленте на пользователя, как в val/test, размер N_REF = 14 423 = объём val):
  train: пользователи с ДРУГОЙ чётностью хэша user_id, ленты дней d-1..d+1  -> свой пользователь в выборку не попадает
         (иначе его следующая лента принесла бы в историю его же клик — та утечка, на которой сломался --xf);
  val:   все ленты val (у пользователя одна лента; свою ленту вычитаем при поиске: cc - 1);
  test:  случайные N_REF лент test (своя лента вычитается, если попала в выборку).
Шум признака в train подобран под val/test: та же численность выборки, одна лента на человека.

Результат: D:\\avitoTech\\feats\\cpop.npz
  tbl_keys_<k>, tbl_ch_<k>, tbl_cc_<k> — таблицы (отсортированные item_id и счётчики);
  train_tbl[d, p] — номер таблицы для строки train дня d и чётности пользователя p; val_tbl, test_tbl;
  test_ref — feed_id опорной выборки test (для вычитания своей ленты).
  python 13_cpop.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import L, parts  # noqa: E402

DATA = r"D:\avitoTech\competition\competition"
OUT = Path(r"D:\avitoTech\feats\cpop.npz")
N_REF = 14423
SH = np.int64(2 ** 27)                  # item_id < 2^27
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def parity(u):
    u = np.asarray(u).astype(np.uint64)
    return ((((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) >> np.uint64(7)) & np.uint64(1)).astype(np.int64)


def day_of(ts):
    return (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702


rng = np.random.default_rng(20261107)
# ---- проход 1: метаданные лент train
meta = []
tr_files = parts(DATA, "train")
for fi, f in enumerate(tr_files):
    t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id"])
    meta.append(np.stack([np.full(t.num_rows, fi), np.arange(t.num_rows), t.column("feed_id").to_numpy().astype(np.int64),
                          day_of(t.column("timestamp").to_numpy()), t.column("user_id").to_numpy().astype(np.int64)], 1))
meta = np.concatenate(meta)
log(f"train: лент {len(meta):,}")
fi_, row_, fid_, day_, usr_ = meta.T
par_ = parity(usr_)
days = np.unique(day_)
days = days[np.bincount(day_ - days.min())[days - days.min()] > 1000]      # отбрасываем «дни» на стыке суток с горсткой лент
log(f"дни train: {days.tolist()}")
# ---- опорные выборки train: (день, чётность) -> набор лент (по одной на пользователя)
assign = {}           # (fi, row) -> список таблиц
train_tbl = np.full((int(days.max()) + 2, 2), -1, np.int64)
k = 0
for d in days:
    for p in (0, 1):
        m = (np.abs(day_ - d) <= 1) & (par_ == (1 - p)) & (usr_ != 0)
        idx = np.flatnonzero(m)
        rng.shuffle(idx)
        _, first = np.unique(usr_[idx], return_index=True)        # по одной случайной ленте на пользователя
        pick = idx[first]
        if len(pick) > N_REF:
            pick = rng.choice(pick, N_REF, replace=False)
        for i in pick:
            assign.setdefault((int(fi_[i]), int(row_[i])), []).append(k)
        train_tbl[d, p] = k
        k += 1
n_train_tbl = k
for d in range(len(train_tbl)):          # «дни» на стыке суток -> таблица ближайшего настоящего дня
    if train_tbl[d, 0] < 0:
        dn = days[np.argmin(np.abs(days - d))]
        train_tbl[d] = train_tbl[dn]
log(f"таблиц train: {n_train_tbl}, лент в опорных выборках (с повторами): {sum(len(v) for v in assign.values()):,}")
hist_acc = [[] for _ in range(n_train_tbl + 2)]
cand_acc = [[] for _ in range(n_train_tbl + 2)]


def add(kk, users, feeds, hoff, hval, coff, cval):
    """Добавить ленты в таблицу kk: история -> ключи (user, item), кандидаты -> ключи (feed, item)."""
    hl, cl = np.diff(hoff), np.diff(coff)
    hist_acc[kk].append(np.repeat(users, hl) * SH + hval)
    cand_acc[kk].append(np.repeat(feeds, cl) * SH + cval)


# ---- проход 2: списки только для выбранных лент train
by_file = {}
for (f, r), ks in assign.items():
    by_file.setdefault(f, []).append((r, ks))
for n_done, (f, rows) in enumerate(sorted(by_file.items())):
    t = pq.read_table(tr_files[f], columns=["feed_id", "user_id", "item_id", "history__item_id"])
    ci, hi = L(t.column("item_id")), L(t.column("history__item_id"))
    fid, uid = t.column("feed_id").to_numpy().astype(np.int64), t.column("user_id").to_numpy().astype(np.int64)
    per_tbl = {}
    for r, ks in rows:
        for kk in ks:
            per_tbl.setdefault(kk, []).append(r)
    for kk, rr in per_tbl.items():
        rr = np.array(sorted(rr))
        hv = [hi[r].astype(np.int64) for r in rr]
        cv = [ci[r].astype(np.int64) for r in rr]
        add(kk, uid[rr], fid[rr], np.r_[0, np.cumsum([len(x) for x in hv])], np.concatenate(hv),
            np.r_[0, np.cumsum([len(x) for x in cv])], np.concatenate(cv))
    if n_done % 64 == 0:
        log(f"  файлов train пройдено {n_done + 1}/{len(by_file)}")
# ---- val и test
val_tbl, test_tbl = n_train_tbl, n_train_tbl + 1
test_ref = None
for split, kk in [("val", val_tbl), ("test", test_tbl)]:
    tabs = [pq.read_table(f, columns=["feed_id", "user_id", "item_id", "history__item_id"]) for f in parts(DATA, split)]
    fid = np.concatenate([t.column("feed_id").to_numpy().astype(np.int64) for t in tabs])
    if split == "test":
        test_ref = np.sort(rng.choice(fid, min(N_REF, len(fid)), replace=False))
    for t in tabs:
        ci, hi = L(t.column("item_id")), L(t.column("history__item_id"))
        f_, u_ = t.column("feed_id").to_numpy().astype(np.int64), t.column("user_id").to_numpy().astype(np.int64)
        keep = np.ones(t.num_rows, bool) if split == "val" else np.isin(f_, test_ref)
        keep &= u_ != 0
        for r in np.flatnonzero(keep):
            add(kk, u_[r:r + 1], f_[r:r + 1], np.array([0, len(hi[r])]), hi[r].astype(np.int64),
                np.array([0, len(ci[r])]), ci[r].astype(np.int64))
    log(f"{split}: опорных лент {len(fid) if split == 'val' else len(test_ref):,}")
# ---- таблицы
save = {"train_tbl": train_tbl, "val_tbl": np.array([val_tbl]), "test_tbl": np.array([test_tbl]), "test_ref": test_ref,
        "n_ref": np.array([N_REF])}
for kk in range(n_train_tbl + 2):
    hk = np.unique(np.concatenate(hist_acc[kk])) % SH if hist_acc[kk] else np.zeros(0, np.int64)
    ck = np.unique(np.concatenate(cand_acc[kk])) % SH if cand_acc[kk] else np.zeros(0, np.int64)
    hu, hn = np.unique(hk, return_counts=True)
    cu, cn = np.unique(ck, return_counts=True)
    keys = np.union1d(hu, cu)
    ch = np.zeros(len(keys), np.uint16)
    cc = np.zeros(len(keys), np.uint16)
    ch[np.searchsorted(keys, hu)] = np.minimum(hn, 65535)
    cc[np.searchsorted(keys, cu)] = np.minimum(cn, 65535)
    save[f"tbl_keys_{kk}"], save[f"tbl_ch_{kk}"], save[f"tbl_cc_{kk}"] = keys, ch, cc
    hist_acc[kk] = cand_acc[kk] = None
    if kk % 6 == 0 or kk >= n_train_tbl:
        log(f"  таблица {kk}: товаров {len(keys):,}, в историях {len(hu):,}, среди кандидатов {len(cu):,}")
tmp = OUT.with_suffix(".tmp.npz")
np.savez(tmp, **save)
os.replace(tmp, OUT)
log(f"готово: {OUT}")
