"""21.11: проверки --fut-in (H16 LUPI) до GPU.
(1) старые режимы: модель без fut-in из нового nn_rank.py даёт те же скоры, что из резервной копии 21.11 (pair и trans).
(2) с fut-in: в eval скор не зависит от b["futx"] (на оценке нули); в train зависит; drop=1.0 — как без futx;
    градиент доходит до 4 новых столбцов входа cnum; NaN во futx не протекают.
(3) реальный файл train: Block с FUT_IN даёт futx той же длины, доля строк со входом, дни следующей ленты <= 8."""
import importlib.util
import math
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\avitoTech\competition")
sys.path.insert(0, r"D:\avitoTech\tmp")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


new = load("nn_new", r"D:\avitoTech\competition\nn_rank.py")
old = load("nn_old", r"D:\avitoTech\tmp\nn_rank_backup_2111.py")


def batch(B=5, M=11, H=13, seed=1):
    g = torch.Generator().manual_seed(seed)
    b = {}
    b["c_mask"] = torch.rand(B, M, generator=g) < 0.85
    b["c_mask"][:, 0] = True
    b["c_emb"] = torch.randint(-100, 100, (B, M, 128), generator=g).to(torch.int8)
    b["c_missing"] = torch.zeros(B, M)
    b["c_cat"] = torch.randint(128, 140, (B, M), generator=g)
    b["c_f"] = torch.rand(B, M, 5, generator=g)
    b["h_mask"] = torch.rand(B, H, generator=g) < 0.7
    b["h_mask"][0] = False
    b["h_emb"] = torch.randint(-100, 100, (B, H, 128), generator=g).to(torch.int8)
    b["h_cat"] = torch.randint(128, 140, (B, H), generator=g)
    b["h_et"] = torch.randint(0, 5, (B, H), generator=g)
    b["h_src"] = torch.randint(0, 5, (B, H), generator=g)
    b["user"] = torch.randint(-100, 100, (B, 128), generator=g).to(torch.int8)
    b["target"] = (torch.rand(B, M, generator=g) < 0.1) & b["c_mask"]
    b["pos"] = torch.arange(M)[None, :].expand(B, M).contiguous()
    return b


def with_fut(b, seed=3):
    g = torch.Generator().manual_seed(seed)
    B, M = b["c_mask"].shape
    fx = torch.rand(B, M, 2, generator=g) * 0.8 + 0.2
    fx[1] = float("nan")                      # у ленты 1 нет следующей
    fx[~b["c_mask"]] = float("nan")
    b = dict(b)
    b["futx"] = fx
    return b


base = {"d": 32, "layers": 1, "hist_layers": 1, "heads": 4, "dropout": 0.0, "aux_pos": 1.0, "item_mlp": True, "hist_norm": True}
for arch in ["pair", "trans"]:
    cfg = dict(base, arch=arch, pair_topk=4 if arch == "pair" else 0, pair_last=2 if arch == "pair" else 0)
    torch.manual_seed(5)
    mo = old.build_model(cfg).eval()
    mn = new.build_model(cfg).eval()
    mn.load_state_dict(mo.state_dict())
    b = batch()
    with torch.no_grad():
        ro, po = mo(b, both=True)
        rn, pn = mn(b, both=True)
    dr, dp = float((ro - rn).abs().max()), float((po - pn).abs().max())
    print(f"(1) {arch}: старый против нового без fut-in — max|Δrel| {dr:.2e}, max|Δprod| {dp:.2e}")
    assert dr == 0.0 and dp == 0.0

for arch in ["pair", "trans"]:
    cfg = dict(base, arch=arch, pair_topk=4 if arch == "pair" else 0, pair_last=2 if arch == "pair" else 0, fut_in=True, fut_in_drop=0.0)
    torch.manual_seed(5)
    m = new.build_model(cfg)
    assert m.fut_in
    b0 = batch()
    b1 = with_fut(b0)
    m.eval()
    with torch.no_grad():
        e0, e1 = m(b0), m(b1)
    de = float((e0 - e1).abs().max())
    m.train()
    torch.manual_seed(9)
    t0 = m(b0)
    torch.manual_seed(9)
    t1 = m(b1)
    dt = float((t0 - t1)[b0["c_mask"]].abs().max())
    d_nofeed = float((t0 - t1)[1][b0["c_mask"][1]].abs().max())     # лента без следующей: вход нулевой -> как без futx
    print(f"(2) {arch}: eval Δ {de:.2e} (ждём 0); train Δ {dt:.2e} (ждём > 0); лента без следующей Δ {d_nofeed:.2e} (ждём 0)")
    assert de == 0.0 and dt > 0 and d_nofeed < 1e-6 and torch.isfinite(t1[b0["c_mask"]]).all()
    m.fut_in_drop = 1.0
    torch.manual_seed(9)
    t2 = m(b1)
    d2 = float((t0 - t2)[b0["c_mask"]].abs().max())
    print(f"    drop=1.0: Δ к прогону без futx {d2:.2e} (ждём 0)")
    assert d2 < 1e-6
    m.fut_in_drop = 0.0
    m.zero_grad()
    torch.manual_seed(9)
    rel = m(b1)
    loss = torch.nn.functional.cross_entropy(rel.masked_fill(~b1["c_mask"], -1e4), b1["target"].float().argmax(1))
    loss.backward()
    W = m.cnum[0].weight if isinstance(m.cnum, torch.nn.Sequential) else m.cnum.weight
    gcol = W.grad[:, -4:].abs().sum(0)
    print(f"    |grad| по 4 новым столбцам cnum: {gcol.tolist()}")
    assert (gcol > 0).all() and all(math.isfinite(float(x)) for x in gcol)

# ---------- (3) реальный файл
import pyarrow.parquet as pq  # noqa: E402
from common import parts  # noqa: E402

new.load_fut_in(8)
f = parts(r"D:\avitoTech\competition\competition", "train")[3]
zf = np.load(new.FUT_DIR / "train" / (f.name + ".npz"))
fx = zf["x"].astype(np.float32)
sd = zf["sday"]
m8 = np.isfinite(fx[:, 0]) & (sd <= 8)
print(f"(3) {f.name}: строк {len(fx)}, со входом (день следующей <= 8) {m8.mean():.3f}, всего с целью {np.isfinite(fx[:, 0]).mean():.3f}")
