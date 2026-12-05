"""Харнесс аудита B: загрузка сети на CPU, батчи val, предсказание. Ничего не пишет в runs/."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import ctypes, sys, time, types
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
from pathlib import Path
import numpy as np
COMP = Path(r"D:\avitoTech\competition")
sys.path.insert(0, str(COMP))
import torch
torch.set_num_threads(4)
import nn_rank as nr
from common import ndcg_per_feed, parts
import pyarrow.parquet as pq

DATA = COMP / "competition"
RUNS = COMP / "runs"


def load_istat_window(v):
    """Как nr.load_istat, но только одно окно (экономия RAM)."""
    z = np.load(nr.ISTAT_PATH)
    bs = {1: "A", 2: "AB", 3: "ABC"}[v]
    tot = {b: float(z[f"item_n_{b}"].sum()) for b in "ABC"}
    full = sum(tot.values())
    scale = full / sum(tot[b] for b in bs)
    res = {}
    for key in ("item", "user"):
        n = sum(z[f"{key}_n_{b}"].astype(np.float32) for b in bs)
        y = sum(z[f"{key}_y_{b}"].astype(np.float32) for b in bs)
        e = sum(z[f"{key}_e_{b}"].astype(np.float32) for b in bs)
        res[key] = {v: (n * scale, y * scale, np.log((y + nr.K_SM) / (e + nr.K_SM)).astype(np.float32))}
    nr.ISTAT = res


def load_model(run, which="best", key=None):
    """which: best -> model.pt; last -> last.pt (key = 'ema' | 'state_dict')."""
    run = RUNS / run
    if which == "best":
        ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        cfg, sd = ck["cfg"], ck["state_dict"]
    else:
        import json
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        cfg, sd = json.loads((run / "config.json").read_text()), ck[key or "ema"]
    m = nr.build_model(cfg)
    m.load_state_dict(sd)
    m.eval()
    return m, cfg, sd


def setup(cfg, split="val"):
    w = cfg.get("ist_eval_window", 3)
    nr.set_ist_eval_window(w)
    if cfg.get("istat") and nr.ISTAT is None:
        load_istat_window(w)
    if cfg.get("covis"):
        nr.load_covis()
    if cfg.get("pair_cv"):
        nr.load_covis_pair()
    return nr.load_embeddings(DATA, split, True)


def val_batches(E, hmax=256, tokens=24000, max_bs=256, files=None, split="val"):
    fs = parts(DATA, split)
    if files is not None:
        fs = fs[:files]
    out = []
    for f in fs:
        blk = nr.Block(f, E, hmax)
        for feeds in blk.batches(tokens, max_bs, False, None):
            out.append(blk.make(feeds))
    return out


@torch.no_grad()
def predict(model, batches, hook=None, both=False, bf16=False):
    feeds, items, scores, targets, prods = [], [], [], [], []
    for b in batches:
        if hook is not None:
            b = hook(b)
        tb = nr.to_dev(b, torch.device("cpu"))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
            rel, prod = model(tb, both=True)
        m = b["c_mask"]
        feeds.append(np.repeat(b["feed_id"], m.sum(1)))
        items.append(b["item_id"][m])
        scores.append(rel.float().numpy()[m])
        if prod is not None:
            prods.append(prod.float().numpy()[m])
        if "target" in b:
            targets.append(b["target"][m])
    r = {"feed_id": np.concatenate(feeds), "item_id": np.concatenate(items), "score": np.concatenate(scores)}
    if targets:
        r["target"] = np.concatenate(targets)
    if prods:
        r["prod"] = np.concatenate(prods)
    return r


def key(r):
    return r["feed_id"].astype(np.int64) * 2 ** 32 + r["item_id"].astype(np.int64)


def align(r, ref):
    """Скоры r в порядке строк ref (по (feed_id, item_id); дубли пар внутри ленты — по порядку)."""
    ka, kb = key(r), key(ref)
    oa, ob = np.argsort(ka, kind="stable"), np.argsort(kb, kind="stable")
    assert np.array_equal(ka[oa], kb[ob])
    s = np.empty(len(kb), np.float64)
    s[ob] = r["score"][oa]
    return s


def feed_day(split="val"):
    d = {}
    for f in parts(DATA, split):
        t = pq.read_table(f, columns=["feed_id", "timestamp"])
        fid = t.column("feed_id").to_numpy()
        day = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
        d.update(zip(fid.tolist(), day.tolist()))
    return d


_DAY = None


def paired(name, feed, s_new, s_ref, target):
    """Парная разница NDCG по лентам: new - ref, ± ст. ошибка, по дням 16/18."""
    global _DAY
    if _DAY is None:
        _DAY = feed_day()
    fa, a = ndcg_per_feed(feed, s_new, target)
    fb_, b = ndcg_per_feed(feed, s_ref, target)
    assert np.array_equal(fa, fb_)
    d = a - b
    day = np.array([_DAY[int(x)] for x in fa])
    msg = f"{name}: new {a.mean():.5f} ref {b.mean():.5f} diff {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}"
    for dd in np.unique(day):
        k = day == dd
        msg += f" | д{dd} {d[k].mean():+.5f} ± {d[k].std() / np.sqrt(k.sum()):.5f}"
    print(msg, flush=True)
    return d


def ties(feed, score):
    """Доля кандидатов, чей скор совпадает с другим кандидатом той же ленты."""
    o = np.lexsort((score, feed))
    f, s = feed[o], score[o]
    eq = (f[1:] == f[:-1]) & (s[1:] == s[:-1])
    t = np.zeros(len(f), bool)
    t[1:] |= eq
    t[:-1] |= eq
    return float(t.mean())


def stored(run):
    t = pq.read_table(RUNS / run / "val_pred.parquet")
    return {k: t.column(k).to_numpy() for k in t.column_names}
