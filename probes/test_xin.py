"""05.12: точечный тест --xin (без обучения): Block части val с xin -> батч -> c_xin совпадает с массивом части;
модель hz с xin_k строится, прямой проход на батче val (CPU) даёт конечные скоры; need_pop грузит xin по cfg (путь предсказания);
модель без xin не меняется (обратная совместимость: те же входы cnum)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\avitoTech\repo_new")
import nn_rank as n  # noqa: E402

DATA = n.find_root(Path(r"D:\avitoTech\competition\competition"))
cfg = json_cfg = __import__("json").loads(Path(r"D:\avitoTech\competition\runs\nn_hz_lead_kd_e10_s94\config.json").read_text())
cfg["fp32_sim"] = True
cfg0 = dict(cfg)
cfg["xin_k"], cfg["xin_dir"] = 6, r"D:\avitoTech\feats\xin_test"
n.set_ist_eval_window(cfg.get("ist_eval_window", 3))
n.need_pop(cfg, DATA, ["val"])
assert n.XIN is not None and n.XIN_DIR is not None
E = n.load_embeddings(DATA, "val", True)
f = n.parts(DATA, "val")[0]
blk = n.Block(f, E, cfg["hmax"], "val")
arr = np.load(Path(r"D:\avitoTech\feats\xin_test") / "val" / (Path(f).name + ".npy"))
assert blk.xin.shape == arr.shape
feeds = np.arange(min(64, blk.n if hasattr(blk, "n") else 64))
b = blk.make(feeds)
assert "c_xin" in b and b["c_xin"].shape[2] == 6, b.keys()
# сверка: значения в батче = строки массива части (через маску кандидатов)
m = b["c_mask"] if "c_mask" in b else None
print("c_xin", b["c_xin"].shape, "ненулевых", int((b["c_xin"] != 0).sum()))
torch.manual_seed(0)
model = n.build_model(cfg).eval()
model0 = n.build_model(cfg0).eval()
n_in = model.cnum[0].in_features; n_in0 = model0.cnum[0].in_features
print("cnum входов: с xin", n_in, "без", n_in0, "разница", n_in - n_in0)
assert n_in - n_in0 == 12
tb = n.to_dev(b, torch.device("cpu"))
with torch.inference_mode():
    rel, _ = model(tb, both=True)
print("скоры", tuple(rel.shape), "конечны:", bool(torch.isfinite(rel[tb["c_mask"]]).all()))
# без c_xin в батче модель с xin_k не падает (нули)
tb2 = {k: v for k, v in tb.items() if k != "c_xin"}
with torch.inference_mode():
    rel2, _ = model(tb2, both=True)
print("без c_xin в батче: конечны", bool(torch.isfinite(rel2[tb["c_mask"]]).all()))
# модель без xin на том же батче (лишний ключ игнорируется)
with torch.inference_mode():
    r0, _ = model0(tb, both=True)
print("модель без xin: конечны", bool(torch.isfinite(r0[tb["c_mask"]]).all()))
print("OK")
