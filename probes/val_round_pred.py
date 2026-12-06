"""06.12 копия val_window_pred.py + режимы округления окна вверх (up48, up96, v96up96).
05.12: val-предикты учеников eq_kd7 при разных окнах канала f5 (судья веса смеси на val при длинном окне и без канала).
  v96  — окно до 96 ч по потоку val ∪ test (nn_rank LEAD_VAL = full);
  voff — канала нет (LEAD_OFF: окно 0 у всех лент);
  day  — проверка: должно совпасть с runs\\<сеть>\\val_pred.parquet (окно «свой день»).
GPU, fp32. Выход: runs\\<сеть>_<режим>\\val_pred.parquet и runs\\eq_kd7_<режим>\\val_pred.parquet (сумма z-score в ленте, как blend_eq).
  python val_window_pred.py [--modes v96,voff] [--sanity nn_hz_lead_kd_e10_s94]"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as n  # noqa: E402
from common import ndcg_per_feed  # noqa: E402

spec = importlib.util.spec_from_file_location("b", r"D:\avitoTech\competition\04_blend.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

R = Path(r"D:\avitoTech\competition\runs")
DATA = n.find_root(Path(r"D:\avitoTech\competition\competition"))
NETS = json.loads((R / "eq_kd7" / "blend.json").read_text())["runs"]
NETS = [Path(x).name for x in NETS]
E = {}


def set_mode(m):
    # 06.12: up48 / up96 — «свой день», окно округляется вверх (не выше 48 / 96 ч); v96up96 — поток 96 ч, вверх до 96
    n.LEAD_VAL = "full" if m.startswith("v96") else "day"
    n.LEAD_OFF = m == "voff"
    n.LEAD_ROUND_UP = 48.0 if m.endswith("up48") else 96.0 if m.endswith("up96") else 0.0


def predict(net, mode):
    dst = R / f"{net}_{mode}"
    if (dst / "val_pred.parquet").exists():
        n.log(f"{dst.name}: готово")
        return
    cfg, sd, info = n.load_ckpt(R / net, "best")
    assert cfg.get("lead"), net
    cfg["fp32_sim"] = True
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = n.build_model(cfg).to(torch.device("cuda"))
    model.load_state_dict(sd)
    n.need_pop(cfg, DATA, ["val"])
    if "val" not in E:
        E["val"] = n.load_embeddings(DATA, "val", True)
    set_mode(mode)
    args = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=24000, max_bs=256, amp=False)
    p = n.predict_split(model, n.parts(DATA, "val"), E["val"], args, torch.device("cuda"))
    n.log(f"{net} [{mode}] ({info}): val NDCG = {n.ndcg(p['feed_id'], p['score'], p['target']):.5f}")
    dst.mkdir(exist_ok=True)
    t = pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                  "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)})
    pq.write_table(t, str(dst / "val_pred.parquet") + ".tmp")
    Path(str(dst / "val_pred.parquet") + ".tmp").replace(dst / "val_pred.parquet")
    del model
    torch.cuda.empty_cache()


def day_of(feed_id):
    v = pq.read_table([str(f) for f in sorted((DATA / "val" / "impressions").glob("*.parquet"))], columns=["feed_id", "timestamp"])
    fid = v.column("feed_id").to_numpy().astype(np.int64)
    d = (v.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702
    o = np.argsort(fid)
    return d[o][np.searchsorted(fid[o], feed_id)]


def blend(mode):
    sv, rv = 0, None
    for net in NETS:
        v = B.read_sorted(R / f"{net}_{mode}" / "val_pred.parquet", ["feed_id", "item_id", "target", "score"])
        if rv is None:
            rv = v
        assert np.array_equal(rv["item_id"], v["item_id"]) and np.array_equal(rv["feed_id"], v["feed_id"])
        sv = sv + B.feed_z(v["feed_id"], v["score"].astype(np.float64))
    out = R / f"eq_kd7_{mode}"
    out.mkdir(exist_ok=True)
    pq.write_table(pa.table({"feed_id": rv["feed_id"].astype(np.int32), "item_id": rv["item_id"].astype(np.int32),
                             "target": rv["target"].astype(np.int8), "score": sv.astype(np.float32)}), out / "val_pred.parquet")
    fids, vals = ndcg_per_feed(rv["feed_id"], sv, rv["target"])
    msg = f"eq_kd7_{mode}: val NDCG = {n.ndcg(rv['feed_id'], sv, rv['target']):.5f}"
    if True:
        d = day_of(np.asarray(fids).astype(np.int64))
        msg += "  " + "  ".join(f"д{k} {np.mean(np.asarray(vals)[d == k]):.5f}" for k in (16, 18))
    n.log(msg)


ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="v96,voff")
ap.add_argument("--sanity", default="")
a = ap.parse_args()
if a.sanity:
    predict(a.sanity, "day")
    x = B.read_sorted(R / a.sanity / "val_pred.parquet", ["feed_id", "item_id", "score"])
    y = B.read_sorted(R / f"{a.sanity}_day" / "val_pred.parquet", ["feed_id", "item_id", "score"])
    assert np.array_equal(x["item_id"], y["item_id"])
    n.log(f"проверка {a.sanity}: corr {np.corrcoef(x['score'], y['score'])[0, 1]:.6f}, max |Δ| {np.abs(x['score'] - y['score']).max():.4f}")
for m in a.modes.split(","):
    for net in NETS:
        predict(net, m)
    blend(m)
n.log("готово")
