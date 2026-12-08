#!/usr/bin/env python3
"""True-FP32 GPU exact val inference for day and v96 evaluation windows (~15s on RTX 4090).

Disables TF32 and autocast so GPU FP32 scores match reference CPU FP32 inference.
Example:
  python final/gazava_final/exact_predict_gpu.py s196wlast runs/s196w \\
      --data ./competition --feats ./feats --out ./exact_out --ckpt last --modes day,v96
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from time import perf_counter


def main():
    default_code = Path(__file__).resolve().parent / "nn_rank_w5_final.py"
    ap = argparse.ArgumentParser(description="True-FP32 GPU exact day/v96 val inference")
    ap.add_argument("student", help="output filename stem (e.g. s196wlast)")
    ap.add_argument("run", type=Path, help="checkpoint run directory containing config.json and model/last.pt")
    ap.add_argument("--code", type=Path, default=default_code, help="path to nn_rank_w5_final.py")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("AVITO_DATA", "./competition")))
    ap.add_argument("--feats", type=Path, default=Path(os.environ.get("AVITO_FEATS", "./feats")))
    ap.add_argument("--out", type=Path, default=Path("./exact_out"))
    ap.add_argument("--modes", default="day,v96", help="comma-separated subset of day,v96,voff")
    ap.add_argument("--ckpt", choices=["best", "last"], default="last")
    ap.add_argument("--eval-tokens", type=int, default=16000)
    ap.add_argument("--device", default="cuda:0", help="torch device (e.g. cuda:0 or cpu)")
    args = ap.parse_args()

    os.environ["AVITO_FEATS"] = str(args.feats)
    repo_root = Path(__file__).resolve().parents[2]
    for p in (str(args.code.resolve().parent), str(repo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    spec = importlib.util.spec_from_file_location("nn_rank", args.code)
    n = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = n
    spec.loader.exec_module(n)

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    # Enforce strict FP32 parity with CPU evaluation (no TF32, no mixed-precision autocast).
    torch.amp.autocast = lambda *a, **k: contextlib.nullcontext()
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False

    t0 = perf_counter()
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    cfg, weights, info = n.load_ckpt(args.run, args.ckpt)
    cfg["fp32_sim"] = True
    n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
    n.set_ist_lag(cfg.get("ist_lag", False))
    model = n.build_model(cfg).to(dev).eval()
    model.load_state_dict(weights)
    del weights

    data = n.find_root(args.data)
    files = n.parts(data, "val")
    n.need_pop(cfg, data, ["val"])
    embeddings = n.load_embeddings(data, "val", True)
    infer = argparse.Namespace(hmax=cfg["hmax"], eval_tokens=args.eval_tokens, max_bs=256, amp=False)
    args.out.mkdir(exist_ok=True, parents=True)

    for mode in args.modes.split(","):
        mode = mode.strip()
        if not mode:
            continue
        n.LEAD_VAL = "full" if mode == "v96" else "day"
        n.LEAD_OFF = (mode == "voff")
        n.LEAD_ROUND_UP = 0.0
        predicted = n.predict_split(model, files, embeddings, infer, dev)
        assert np.isfinite(predicted["score"]).all(), f"non-finite {mode}"
        nd = float(n.ndcg(predicted["feed_id"], predicted["score"], predicted["target"]))
        outp = args.out / f"{args.student}_{mode}.parquet"
        tmp = args.out / f"{args.student}_{mode}.tmp"
        pq.write_table(pa.table({
            "feed_id": pa.array(predicted["feed_id"].astype(np.int32)),
            "item_id": pa.array(predicted["item_id"].astype(np.int32)),
            "target": pa.array(predicted["target"].astype(np.int8)),
            "score": pa.array(predicted["score"].astype(np.float32)),
        }), tmp)
        os.replace(tmp, outp)
        print(json.dumps({
            "student": args.student,
            "mode": mode,
            "ckpt": info,
            "ndcg": nd,
            "sec": round(perf_counter() - t0, 1),
        }), flush=True)


if __name__ == "__main__":
    main()
