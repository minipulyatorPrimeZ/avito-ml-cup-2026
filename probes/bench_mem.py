"""02.12: рост памяти активаций hz при росте ширины / числа блоков — на CPU, один настоящий батч val (~11 тыс. слотов кандидатов,
как max_tokens 12000 в обучении). Меряем сохранённые для backward тензоры (saved_tensors_hooks, без двойного счёта общих хранилищ) —
главная часть памяти обучения. Отношения к d192/2 блока переносим на измеренные 6.6 ГБ GPU у 3060."""
import sys

import torch

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as m

DATA = r"D:\avitoTech\competition\competition"
base_cfg = dict(layers=2, hist_layers=1, heads=4, dropout=0.1, aux_pos=1.0, istat=True, covis=True, hist_norm=True, item_mlp=True,
                fp32_sim=True, arch="hz", pair_cv=True, xcols=True, lead=True, lead_dir=r"D:\avitoTech\feats\lead_rnd", hz_ret=16, hz_ffn=2)
m.need_pop(base_cfg, DATA, ["val"])
E = m.load_embeddings(DATA, "val", True)
files = sorted((m.Path(DATA) / "val" / "impressions").glob("*.parquet"))[:2]
bs = list(m.batch_stream(files, E, 256, 12000, 256, False, 0))
b = max(bs, key=lambda x: x["c_mask"].size)   # самый большой батч
tb = m.to_dev(b, torch.device("cpu"))
print("слотов кандидатов", tb["c_mask"].numel(), "лент", tb["c_mask"].shape[0], flush=True)
torch.set_num_threads(4)
res = {}
for name, d, nb in [("d192_b2", 192, 2), ("d256_b2", 256, 2), ("d192_b4", 192, 4), ("d256_b4", 256, 4), ("d384_b4", 384, 4), ("d384_b6", 384, 6)]:
    torch.manual_seed(0)
    model = m.build_model(dict(base_cfg, d=d, hz_blocks=nb))
    model.train()
    seen, tot = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        if key not in seen:
            seen.add(key)
            tot[0] += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = model(tb)
    rel = out[0] if isinstance(out, tuple) else out
    del out, rel
    res[name] = (sum(x.numel() for x in model.parameters()), tot[0] / 1e9)
    print(f"{name:8s} параметров {res[name][0] / 1e6:5.2f} M   сохранено для backward (fp32) {res[name][1]:5.2f} ГБ", flush=True)
    del model
b0 = res["d192_b2"][1]
print("--- перенос на GPU (3060: d192_b2 = 6.6 ГБ занято, включая ~0.5 ГБ контекста CUDA)")
for k, (pn, g) in res.items():
    print(f"{k:8s} x{g / b0:4.2f}  -> ~{0.5 + 6.1 * g / b0:4.1f} ГБ")
