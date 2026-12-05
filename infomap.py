#!/usr/bin/env python3
"""
«Карта информации»: сколько натов на клик и NDCG несёт каждая группа входов обученной сети.
Группа разрушается на val при оценке (без переобучения), сравнение с базой по лентам (парно), по дням 16 / 18.
Разрушение сохраняет маргинальное распределение (перестановка внутри ленты / между лентами батча), чтобы не выводить
сеть за пределы обучающих данных; covis «выключается» как cv = 0 (так выглядят 80% кандидатов).

  python infomap.py runs\\nn_cv_e12 [--abl base,f_all,...] [--cpu]
Пишет runs\\<имя>\\infomap.parquet (feed_id, day, по колонке nll_<абл>, ndcg_<абл>) и таблицу в лог.
Оговорка: перестановочная важность меряет, насколько сеть ОПИРАЕТСЯ на вход при наличии остальных
(коррелированные входы подменяют друг друга), а не информацию входа самого по себе.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_rank as n  # noqa: E402
from common import ndcg_per_feed, parts  # noqa: E402
import torch  # noqa: E402

HIST = ["h_mask", "h_emb", "h_cat", "h_et", "h_src", "h_f", "h_idv"]


def perm_in_feed(b, keys, rng):
    """перестановка кандидатов внутри каждой ленты (одна перестановка на все ключи)"""
    m = b["c_mask"]
    for r in range(m.shape[0]):
        idx = np.flatnonzero(m[r])
        if len(idx) < 2:
            continue
        p = rng.permutation(idx)
        for k in keys:
            if k in b:
                b[k][r, idx] = b[k][r, p]


def swap_rows(b, keys, rng):
    """обмен между лентами батча (одна перестановка строк на все ключи)"""
    B = b["c_mask"].shape[0]
    p = rng.permutation(B)
    for k in keys:
        if k in b:
            b[k] = b[k][p]


def no_covis(b):
    if "c_cv" in b:
        b["c_cv"][..., 0:2] = 0
    if "pair_cv" in b:
        b["pair_cv"][:] = 0


def perm_hist_in_feed(b, keys, rng):
    """перестановка событий внутри истории каждой ленты (рушит порядок / давность)"""
    hm = b["h_mask"]
    for r in range(hm.shape[0]):
        idx = np.flatnonzero(hm[r])
        if len(idx) < 2:
            continue
        p = rng.permutation(idx)
        for k in keys:
            if k in b:
                b[k][r, idx] = b[k][r, p]
        if "pair_cv" in b and "h_emb" in keys:      # парный covis привязан к индексу события — переставить вместе с ним
            b["pair_cv"][r][:, idx] = b["pair_cv"][r][:, p]


def keep_last(b, k):
    b["h_mask"][:, k:] = False
    if "pair_cv" in b:
        b["pair_cv"][:, :, k:] = 0


ABL = {
    "base": lambda b, g: None,
    "f_all": lambda b, g: perm_in_feed(b, ["c_f"], g),
    "f1": lambda b, g: _perm_col(b, 0, g), "f2": lambda b, g: _perm_col(b, 1, g), "f3": lambda b, g: _perm_col(b, 2, g),
    "f4": lambda b, g: _perm_col(b, 3, g), "f5": lambda b, g: _perm_col(b, 4, g),
    "istat": lambda b, g: perm_in_feed(b, ["c_ist", "c_ist2"], g),
    "covis": lambda b, g: no_covis(b),
    "content": lambda b, g: perm_in_feed(b, ["c_emb", "c_missing", "c_cat"], g),
    "cat": lambda b, g: perm_in_feed(b, ["c_cat"], g),
    "user": lambda b, g: swap_rows(b, ["user"], g),
    "hist": lambda b, g: (swap_rows(b, HIST, g), no_covis(b)),
    "hist_user": lambda b, g: (swap_rows(b, HIST + ["user"], g), no_covis(b)),
    "h_order": lambda b, g: perm_hist_in_feed(b, HIST, g),
    "h_types": lambda b, g: perm_hist_in_feed(b, ["h_et", "h_src"], g),
    "h_last10": lambda b, g: keep_last(b, 10),
    "h_last50": lambda b, g: keep_last(b, 50),
}


def cool(b, frac, rng):
    """«Охлаждение» (Fable A, H4): у случайной доли знакомых train товаров (istat: товар встречался) скрыть статистики товара
    и covis — так, как выглядит незнакомый товар. В test незнакомых 43–49% против 29% в val; frac 0.18 ≈ покрытие test для окна 3."""
    if "c_ist" not in b:
        return
    warm = b["c_mask"] & (b["c_ist"][..., 3] > 0)
    sel = warm & (rng.random(warm.shape) < frac)
    b["c_ist"][..., 0:4][sel] = 0
    if "c_cv" in b:
        b["c_cv"][..., 0:3][sel] = 0
    if "pair_cv" in b:
        b["pair_cv"][sel] = 0


ABL["cool18"] = lambda b, g: cool(b, 0.18, g)
ABL["cool30"] = lambda b, g: cool(b, 0.30, g)


def _perm_col(b, j, rng):
    m = b["c_mask"]
    for r in range(m.shape[0]):
        idx = np.flatnonzero(m[r])
        if len(idx) >= 2:
            b["c_f"][r, idx, j] = b["c_f"][r, rng.permutation(idx), j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--abl", default=",".join(ABL))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    T0 = time.time()
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    if dev.type == "cpu":
        torch.set_num_threads(4)
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:  # noqa: BLE001
            pass
    data = r"D:\avitoTech\competition\competition"
    cfg, sd, info = n.load_ckpt(a.run, a.ckpt)
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = n.build_model(cfg).to(dev)
    model.load_state_dict(sd)
    model.eval()
    n.need_pop(cfg, data, ["val"])
    E = n.load_embeddings(data, "val", True)
    files = parts(data, "val")
    t = pa.concat_tables([pq.read_table(f, columns=["feed_id", "timestamp"]) for f in files])
    fd_all = t.column("feed_id").to_numpy()
    day_all = (t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
    abls = a.abl.split(",")
    res = {}
    for ab in abls:
        rng = np.random.default_rng(a.seed)
        F, S, Y = [], [], []
        nll = {}
        with torch.no_grad():
            for b in n.batch_stream(files, E, cfg["hmax"], 24000, 256, False, 0):
                ABL[ab](b, rng)
                tb = n.to_dev(b, dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    rel, _ = model(tb, both=True)
                rel = rel.float()
                m = tb["c_mask"]
                y = tb["target"].float()
                lp = torch.log_softmax(rel.masked_fill(~m, -1e4), 1)
                k = (y * m).sum(1)
                nl = (-(y * lp * m).sum(1) / k.clamp(min=1)).cpu().numpy()
                for fid, v, kk in zip(b["feed_id"], nl, k.cpu().numpy()):
                    if kk > 0:
                        nll[int(fid)] = float(v)
                mm = b["c_mask"]
                F.append(np.repeat(b["feed_id"], mm.sum(1)))
                S.append(rel.cpu().numpy()[mm])
                Y.append(b["target"][mm])
        f, nd = ndcg_per_feed(np.concatenate(F), np.concatenate(S), np.concatenate(Y))
        res[ab] = (f, nd, np.array([nll.get(int(x), np.nan) for x in f]))
        print(f"[{time.time() - T0:5.0f}s] {a.run.name} {ab}: NDCG {nd.mean():.5f}, NLL {np.nanmean(res[ab][2]):.4f}", flush=True)
    f0 = res["base"][0] if "base" in res else res[abls[0]][0]
    o = np.argsort(fd_all)
    day = day_all[o][np.searchsorted(fd_all[o], f0)]
    cols = {"feed_id": pa.array(f0.astype(np.int32)), "day": pa.array(day.astype(np.int16))}
    for ab, (f, nd, nl) in res.items():
        assert (f == f0).all()
        cols[f"ndcg_{ab}"] = pa.array(nd.astype(np.float32))
        cols[f"nll_{ab}"] = pa.array(nl.astype(np.float32))
    out = a.run / "infomap.parquet"
    if out.exists():                      # дописать колонки к прошлым абляциям
        old = pq.read_table(out)
        assert (old.column("feed_id").to_numpy() == f0).all()
        for nm in old.column_names:
            if nm not in cols:
                cols[nm] = old.column(nm)
    pq.write_table(pa.table(cols), str(out) + ".tmp")
    os.replace(str(out) + ".tmp", out)
    if "base" in res:
        b0, l0 = res["base"][1], res["base"][2]
        print(f"\n{a.run.name} ({info}): потеря при разрушении группы (база NDCG {b0.mean():.5f}, NLL {np.nanmean(l0):.4f})")
        for ab in abls:
            if ab == "base":
                continue
            d = res[ab][1] - b0
            dl = res[ab][2] - l0
            s = f"  {ab:10s} NDCG {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f} (д16 {d[day == 16].mean():+.4f}, д18 {d[day == 18].mean():+.4f});"
            s += f" NLL {np.nanmean(dl):+.4f} ± {np.nanstd(dl) / np.sqrt(np.isfinite(dl).sum()):.4f} нат"
            print(s, flush=True)


if __name__ == "__main__":
    main()
