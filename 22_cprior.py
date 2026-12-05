#!/usr/bin/env python3
"""
Avito ML Cup 2026 — шаг 22: «контентный приор» товара для бустинга (третье семейство моделей).

Зачем: бустинг без скоров сетей проигрывает сети почти целиком на товарах, которых нет в train (30% позитивов val:
вклад позитива 0.286 против 0.330), а на товарах со статистикой не хуже сети. Сеть оценивает привлекательность нового
товара по полному эмбеддингу контента; у бустинга есть только PCA-16 и статистики, которых у нового товара нет.

Модель только по товару (без пользователя и истории): эмбеддинг 128 + категория + f4, f5 -> логит.
Обучение: listwise softmax по ленте с поправкой на позицию b(pos) (PAL), только train, файлы, НЕ входящие в 32 файла
признаков бустинга (индекс файла % 16 in {4, 12}) -> скор на строках бустинга вне выборки обучения, на val/test — честный.
Выход: D:\\avitoTech\\feats\\cprior\\{train,val,test}\\<имена файлов feats>.parquet: feed_id, item_id, cprior, cprior_z, cprior_rk
(порядок строк = файлы D:\\avitoTech\\feats\\<split>).
  python 22_cprior.py [--epochs 2] [--threads 4]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ndcg, parts  # noqa: E402

T0 = time.time()
DATA = Path(r"D:\avitoTech\competition\competition")
FEATS = Path(r"D:\avitoTech\feats")
OUT = FEATS / "cprior"


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def load_emb(split):
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    t = time.time()
    E = np.fromfile(d / "data.memmap", dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
    log(f"эмбеддинги {split}: {E.nbytes / 1e9:.1f} ГБ за {time.time() - t:.0f}s")
    return E


def read_file(f, with_pos):
    cols = ["feed_id", "item_id", "item_id__embedding_idx", "category_id", "f4", "f5"] + (["pos", "target"] if with_pos else []) + \
        (["target"] if (not with_pos and "val" in str(f)) else [])
    t = pq.read_table(f, columns=cols)
    ic = t.column("item_id").combine_chunks()
    ln = ic.value_lengths().to_numpy().astype(np.int64)
    d = {"ln": ln, "feed": np.repeat(t.column("feed_id").to_numpy(), ln), "item": ic.values.to_numpy(),
         "eidx": t.column("item_id__embedding_idx").combine_chunks().values.to_numpy(),
         "cat": t.column("category_id").combine_chunks().values.to_numpy().astype(np.int64),
         "f45": np.stack([t.column("f4").combine_chunks().values.to_numpy(), t.column("f5").combine_chunks().values.to_numpy()], 1).astype(np.float32)}
    if "pos" in t.column_names:
        d["pos"] = np.clip(t.column("pos").combine_chunks().values.to_numpy().astype(np.int64), 0, 300)
    if "target" in t.column_names:
        d["y"] = t.column("target").combine_chunks().values.to_numpy().astype(np.float32)
    return d


class Prior(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat = nn.Embedding(64, 16)
        self.mlp = nn.Sequential(nn.Linear(128 + 16 + 2 + 1, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        self.pos = nn.Embedding(301, 1)
        nn.init.zeros_(self.pos.weight)

    def forward(self, e, miss, cat, f45):
        x = torch.cat([e, self.cat(cat), f45, miss[..., None]], -1)
        return self.mlp(x).squeeze(-1)


def batches(ln, max_tokens, rng):
    """батчи лент: индексы лент, отсортированы по длине (меньше паддинга)"""
    order = np.argsort(ln, kind="stable")
    out, cur, mx = [], [], 0
    for i in order:
        m = max(mx, ln[i])
        if cur and m * (len(cur) + 1) > max_tokens:
            out.append(np.array(cur))
            cur, m = [], ln[i]
        cur.append(i)
        mx = m
    if cur:
        out.append(np.array(cur))
    if rng is not None:
        rng.shuffle(out)
    return out


def make(d, off, feeds, E):
    lens = d["ln"][feeds]
    B, M = len(feeds), int(lens.max())
    r = np.repeat(np.arange(B), lens)
    c = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    src = np.repeat(off[feeds], lens) + c
    mask = np.zeros((B, M), bool)
    mask[r, c] = True
    ei = d["eidx"][src]
    e = np.zeros((B, M, 128), np.float32)
    ok = ei >= 0
    e[r[ok], c[ok]] = E[ei[ok]].astype(np.float32) / 64.0
    miss = np.zeros((B, M), np.float32)
    miss[r, c] = (~ok).astype(np.float32)
    cat = np.zeros((B, M), np.int64)
    cat[r, c] = np.clip(d["cat"][src], 0, 63)
    f45 = np.zeros((B, M, 2), np.float32)
    f45[r, c] = d["f45"][src]
    out = {"mask": mask, "e": e, "miss": miss, "cat": cat, "f45": f45, "r": r, "c": c, "src": src}
    if "pos" in d:
        p = np.zeros((B, M), np.int64)
        p[r, c] = d["pos"][src]
        out["pos"] = p
    if "y" in d:
        y = np.zeros((B, M), np.float32)
        y[r, c] = d["y"][src]
        out["y"] = y
    return out


def score_split(model, split, E, files_out):
    """скоры для файлов split (порядок строк как в исходных parquet), запись в формате feats"""
    model.eval()
    res = []
    with torch.no_grad():
        for f in parts(DATA, split) if split != "train" else files_out:
            d = read_file(f, with_pos=False)
            off = np.r_[0, np.cumsum(d["ln"])[:-1]]
            s = np.zeros(len(d["item"]), np.float32)
            for fb in batches(d["ln"], 40000, None):
                b = make(d, off, fb, E)
                o = model(torch.from_numpy(b["e"]), torch.from_numpy(b["miss"]), torch.from_numpy(b["cat"]), torch.from_numpy(b["f45"])).numpy()
                s[b["src"]] = o[b["r"], b["c"]]
            res.append((f, d["feed"], d["item"], s, d.get("y")))
    model.train()
    return res


def in_feed(feed, s):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    lens = np.diff(np.r_[start, len(feed)])
    gid = np.repeat(np.arange(len(start)), lens)
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    z = (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)
    o = np.lexsort((s, gid))
    rk = np.empty(len(s))
    rk[o] = np.arange(len(s)) - np.repeat(start, lens)
    return (rk / np.maximum(lens[gid] - 1, 1)).astype(np.float32), z.astype(np.float32)


def write_feats(split, res):
    """выровнять по строкам файлов D:\\avitoTech\\feats\\<split> (feed_id, item_id) и записать"""
    key = np.concatenate([fe.astype(np.int64) * (1 << 31) + it.astype(np.int64) for _, fe, it, _, _ in res])
    sc = np.concatenate([s for _, _, _, s, _ in res])
    o = np.argsort(key)
    key, sc = key[o], sc[o]
    (OUT / split).mkdir(parents=True, exist_ok=True)
    n = 0
    for ff in sorted((FEATS / split).glob("*.parquet")):
        t = pq.read_table(ff, columns=["feed_id", "item_id"])
        fe, it = t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()
        kk = fe.astype(np.int64) * (1 << 31) + it.astype(np.int64)
        j = np.searchsorted(key, kk)
        assert (j < len(key)).all() and (key[np.minimum(j, len(key) - 1)] == kk).all(), f"нет строк для {ff.name}"
        v = sc[j].astype(np.float32)
        rk, z = in_feed(fe, v)
        tmp = OUT / split / (ff.stem + ".tmp")
        pq.write_table(pa.table({"feed_id": t.column("feed_id"), "item_id": t.column("item_id"), "cprior": v, "cprior_z": z, "cprior_rk": rk}),
                       tmp, compression="zstd")
        os.replace(tmp, OUT / split / ff.name)
        n += len(fe)
    log(f"{split}: записано {n:,} строк -> {OUT / split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--heartbeat", type=int, default=120)
    a = ap.parse_args()
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:  # noqa: BLE001
        pass
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    if (OUT / "DONE").exists():
        log("уже готово")
        return
    allf = parts(DATA, "train")
    gb = {p.name for p in (FEATS / "train").glob("*.parquet")}
    tr_files = [f for i, f in enumerate(allf) if i % 16 in (4, 12)]
    assert not ({f.name for f in tr_files} & gb)
    E = load_emb("train")
    model = Prior()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    last = time.time()
    data = [read_file(f, with_pos=True) for f in tr_files]
    log(f"обучающих файлов {len(tr_files)} (не пересекаются с 32 файлами бустинга); строк {sum(len(d['item']) for d in data):,}")
    total = a.epochs * len(data)
    k = 0
    for ep in range(a.epochs):
        for fi in rng.permutation(len(data)):
            d = data[fi]
            off = np.r_[0, np.cumsum(d["ln"])[:-1]]
            for fb in batches(d["ln"], 20000, rng):
                b = make(d, off, fb, E)
                m = torch.from_numpy(b["mask"])
                y = torch.from_numpy(b["y"])
                logit = model(torch.from_numpy(b["e"]), torch.from_numpy(b["miss"]), torch.from_numpy(b["cat"]), torch.from_numpy(b["f45"]))
                logit = logit + model.pos(torch.from_numpy(b["pos"])).squeeze(-1)
                lp = F.log_softmax(logit.masked_fill(~m, -1e4), 1)
                kpos = (y * m).sum(1)
                has = kpos > 0
                loss = (-(y * lp * m).sum(1)[has] / kpos[has]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            k += 1
            if time.time() - last > a.heartbeat:
                last = time.time()
                el = time.time() - T0
                log(f"эп {ep + 1}/{a.epochs}, файлов {k}/{total}, loss {loss.item():.4f}, осталось ~{el / k * (total - k) / 60:.0f} мин")
        for g in opt.param_groups:
            g["lr"] *= 0.3
    pb = model.pos.weight.detach().numpy().ravel()
    log("b(pos) 0,1,2,5,10,20,50,100,200: " + " ".join(f"{pb[i] - pb[0]:+.2f}" for i in (0, 1, 2, 5, 10, 20, 50, 100, 200)))
    del data
    # скоры: 32 файла бустинга (вне обучения), val, test
    gb_files = [f for f in allf if f.name in gb]
    res = score_split(model, "train", E, gb_files)
    write_feats("train", res)
    del E
    for split in ("val", "test"):
        Es = load_emb(split)
        res = score_split(model, split, Es, None)
        if split == "val":
            fe = np.concatenate([r[1] for r in res]); s = np.concatenate([r[3] for r in res]); y = np.concatenate([r[4] for r in res])
            log(f"val: NDCG одного приора {ndcg(fe, s, y):.5f} (случайный порядок ~0.25)")
        write_feats(split, res)
    torch.save(model.state_dict(), OUT / "model.pt")
    (OUT / "DONE").write_text("ok")
    log("готово")


if __name__ == "__main__":
    main()
