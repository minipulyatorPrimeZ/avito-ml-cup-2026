"""25.11: новая nn_rank (hz, xcols, WSD) на старых чекпойнтах (pair s84, трансформер s80) даёт те же скоры, что установленная."""
import importlib.util
import sys

import torch

sys.path.insert(0, r"D:\avitoTech\competition")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load(r"D:\avitoTech\competition\nn_rank.py", "old")
new = load(r"D:\avitoTech\tmp\nn_rank_hz.py", "new")
DATA = r"D:\avitoTech\competition\competition"
for run in ("nn_pair12_lead_muon_e12_s84", "nn_cv_lead_mkd_s80"):
    ck = torch.load(rf"D:\avitoTech\competition\runs\{run}\model.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    rs = []
    for mod in (old, new):
        mod.need_pop(cfg, DATA, ["val"])
        E = mod.load_embeddings(DATA, "val", True)
        f = sorted((mod.Path(DATA) / "val" / "impressions").glob("*.parquet"))[:1]
        b = next(iter(mod.batch_stream(f, E, 256, 4000, 256, False, 0)))
        m = mod.build_model(cfg)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        with torch.no_grad():
            rs.append(m(mod.to_dev(b, torch.device("cpu"))))
    d = (rs[0] - rs[1]).abs().max().item()
    print(run, "макс. разница скоров", d)
    assert d == 0.0
print("СОВМЕСТИМОСТЬ СОХРАНЕНА")
