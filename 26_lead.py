#!/usr/bin/env python3
"""Признаки «будущего» товара (каналы из более поздних лент ДРУГИХ пользователей; разрешено организаторами; решение пользователя 15.11 — исследовать).
Для каждой строки-кандидата (время ленты t, товар i, f5 сейчас) — будущие показы того же товара строго позже t в потоке лент:
  dt1, d51            — часы до первого будущего показа и f5 на нём минус f5 сейчас;
  n[k], d5l[k]        — число будущих показов в окне W[k] часов и f5 на последнем из них минус f5 сейчас (W = 2, 6, 24, 48, 96 ч).
Поток: train — 14 файлов из 512 (индекс % 37 == 3: плотность ≈ 7 тыс. лент в день, как test и val); val — показы val ∪ test; test — показы test;
val2 (случайные ленты train дней 11–13) — поток train. Окно, доступное ленте (до конца непрерывного куска данных), считает nn_rank.py (--lead).
Хранение разреженное: только строки с хотя бы одним будущим показом за 96 ч (idx), npz на файл; запись атомарная, готовые файлы пропускаются.
  python 26_lead.py [--only train|val|test|val2]"""
import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import parts  # noqa: E402

D = r"D:\avitoTech\competition\competition"
OUT = Path(r"D:\avitoTech\feats\lead")
OUT_V2 = Path(r"D:\avitoTech\val2\lead")
V2 = r"D:\avitoTech\val2"
W = np.array([2, 6, 24, 48, 96], np.int64)
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:7.0f}s] {s}", flush=True)


def read_rows(f):
    t = pq.read_table(f, columns=["timestamp", "user_id", "item_id", "f5"])
    it = t.column("item_id").combine_chunks()
    off = it.offsets.to_numpy()
    ln = np.diff(off)
    return (np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln),
            np.repeat(t.column("user_id").to_numpy().astype(np.int64), ln),
            it.flatten().to_numpy().astype(np.int64),
            t.column("f5").combine_chunks().flatten().to_numpy().astype(np.float32))


def make_stream(files):
    ts, us, it, f5 = [], [], [], []
    for f in files:
        a, b, c, d = read_rows(f)
        ts.append(a), us.append(b), it.append(c), f5.append(d)
    ts, us, it, f5 = (np.concatenate(x) for x in (ts, us, it, f5))
    key = (it << 32) + ts
    o = np.argsort(key, kind="stable")
    return {"key": key[o], "ts": ts[o], "user": us[o], "f5": f5[o]}


def make_stream_rnd(files, dmin=11, dmax=13):
    """Поток только из случайных лент (q > 0.9, feats\\rnd.npz) дней 11–13 — как поток test (случайные ленты); плотность задаёт выбор файлов."""
    z = np.load(r"D:\avitoTech\feats\rnd.npz")
    qmap = dict(zip(z["feed_id"].tolist(), z["q"].tolist()))
    ts, us, it, f5 = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["feed_id", "timestamp", "user_id", "item_id", "f5"])
        d = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
        q = np.array([qmap.get(int(x), 0.0) for x in t.column("feed_id").to_numpy()])
        keep = (q > 0.9) & (d >= dmin) & (d <= dmax)
        iv = t.column("item_id").combine_chunks()
        ln = np.diff(iv.offsets.to_numpy())
        rk = np.repeat(keep, ln)
        ts.append(np.repeat(t.column("timestamp").to_numpy().astype(np.int64), ln)[rk])
        us.append(np.repeat(t.column("user_id").to_numpy().astype(np.int64), ln)[rk])
        it.append(iv.flatten().to_numpy().astype(np.int64)[rk])
        f5.append(t.column("f5").combine_chunks().flatten().to_numpy().astype(np.float32)[rk])
    ts, us, it, f5 = (np.concatenate(x) for x in (ts, us, it, f5))
    key = (it << 32) + ts
    o = np.argsort(key, kind="stable")
    return {"key": key[o], "ts": ts[o], "user": us[o], "f5": f5[o]}


def features(f, S, stat):
    ts, us, it, f5 = read_rows(f)
    base = (it << 32) + ts
    key, sts, sus, sf5 = S["key"], S["ts"], S["user"], S["f5"]
    lo = np.searchsorted(key, base, side="right")                       # первый показ того же товара строго позже t
    ends = np.stack([np.searchsorted(key, base + w * 3600, side="right") for w in W], 1)
    n = np.maximum(ends - lo[:, None], 0)
    keep = np.flatnonzero(n[:, -1] > 0)
    N = len(key)
    l0 = np.minimum(lo[keep], N - 1)
    same = (sus[l0] == us[keep]) & (us[keep] != 0)
    stat["rows"] += len(ts)
    stat["fut"] += len(keep)
    stat["same_first"] += int(same.sum())
    dt1 = (sts[l0] - ts[keep]) / 3600.0
    d51 = sf5[l0] - f5[keep]
    nk = n[keep]
    lastj = np.minimum(np.maximum(ends[keep] - 1, 0), N - 1)
    d5l = np.where(nk > 0, sf5[lastj] - f5[keep][:, None], 0.0)
    return {"idx": keep.astype(np.int32), "dt1": dt1.astype(np.float16), "d51": d51.astype(np.float16),
            "n": np.minimum(nk, 65535).astype(np.uint16), "d5l": d5l.astype(np.float16), "nrows": np.array([len(ts)], np.int64)}


def save(p, z):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **z)
    os.replace(tmp, p)


def run(split, files, S, outdir):
    stat = {"rows": 0, "fut": 0, "same_first": 0}
    t_hb = time.time()
    done = 0
    for i, f in enumerate(files):
        p = outdir / split / (Path(f).name + ".npz")
        if p.exists():
            done += 1
            continue
        save(p, features(f, S, stat))
        if time.time() - t_hb > 60 or i == len(files) - 1:
            log(f"{split}: файл {i + 1}/{len(files)}; строк {stat['rows']:,}, с будущим за 96 ч {stat['fut'] / max(stat['rows'], 1):.3f}, "
                f"первый будущий показ того же пользователя {stat['same_first'] / max(stat['fut'], 1):.4f}")
            t_hb = time.time()
    log(f"{split}: готово (пропущено готовых {done})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except Exception:  # noqa: BLE001
        pass
    tr = parts(D, "train")
    va, te = parts(D, "val"), parts(D, "test")
    v2 = parts(V2, "train")
    todo = [a.only] if a.only else ["test", "val", "val2", "train"]
    if "trainrnd" in todo:
        # обучение на потоке, как у test: только случайные ленты (q > 0.9) всех дней train, чётные файлы (≈ 0.75 млн показов в день, test 0.73);
        # val и test — копии feats\lead (их потоки и так из случайных лент); val2 — val2\lead_rnd
        import shutil
        out = Path(r"D:\avitoTech\feats\lead_rnd")
        S = make_stream_rnd([f for i, f in enumerate(tr) if i % 2 == 0], 0, 13)
        log(f"поток случайных лент train (все дни): {len(S['key']):,} показов")
        run("train", tr, S, out)
        for sp in ("val", "test"):
            (out / sp).mkdir(parents=True, exist_ok=True)
            for f in (OUT / sp).glob("*.npz"):
                if not (out / sp / f.name).exists():
                    shutil.copy(f, out / sp / f.name)
        (out / "DONE").write_text("ok")
        log("trainrnd DONE")
        return
    if "val2rnd" in todo:
        # проверка переноса: val2 с потоком из случайных лент train дней 11–13 (чётные файлы: ≈ 0.77 млн показов в день, test 0.73)
        S = make_stream_rnd([f for i, f in enumerate(tr) if i % 2 == 0])
        log(f"поток случайных лент train дней 11–13: {len(S['key']):,} показов")
        run("train", v2, S, Path(r"D:\avitoTech\val2\lead_rnd"))
        (Path(r"D:\avitoTech\val2\lead_rnd") / "DONE").write_text("ok")
        return
    if "test" in todo:
        S = make_stream(te)
        log(f"поток test: {len(S['key']):,} показов")
        run("test", te, S, OUT)
    if "val" in todo:
        S = make_stream(va + te)
        log(f"поток val ∪ test: {len(S['key']):,} показов")
        run("val", va, S, OUT)
    if "val2" in todo or "train" in todo:
        sf = [f for i, f in enumerate(tr) if i % 37 == 3]
        S = make_stream(sf)
        log(f"поток train: {len(sf)} файлов, {len(S['key']):,} показов")
        if "val2" in todo:
            run("train", v2, S, OUT_V2)
            (OUT_V2 / "DONE").write_text("ok")
        if "train" in todo:
            run("train", tr, S, OUT)
    if not a.only:
        (OUT / "DONE").write_text("ok")
        log("DONE")


if __name__ == "__main__":
    main()
