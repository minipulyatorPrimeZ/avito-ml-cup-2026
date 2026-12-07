"""08.12: --hz-cat: (1) без флага — выход прежней сети побитово; (2) столбцы в категории = расчёт в лоб; (3) с флагом — градиент у всех новых параметров, порядок кандидатов не важен."""
import sys, importlib.util
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, r"D:\avitoTech\repo_new")
import nn_rank as n
from common import parts
sp = importlib.util.spec_from_file_location("old", r"D:\avitoTech\tmp\nn_rank_prev.py"); old = importlib.util.module_from_spec(sp); sp.loader.exec_module(old)
D = r"D:\avitoTech\competition\competition"; torch.set_num_threads(4); P = Path(r"D:\avitoTech\competition\runs\far_hz_e6")
cfg, sd, _ = n.load_ckpt(P, "best"); m = n.build_model(cfg); m.load_state_dict(sd); m.eval(); n.set_ist_eval_window(2); n.need_pop(cfg, D, ["val"])
co, so, _ = old.load_ckpt(P, "best"); mo = old.build_model(co); mo.load_state_dict(so); mo.eval()
E = n.load_embeddings(D, "val", True); b = next(iter(n.batch_stream([parts(D, "val")[0]], E, cfg["hmax"], 6000, 64, False, 0))); tb = n.to_dev(b, torch.device("cpu"))
with torch.no_grad(): a, c = m(tb), mo(tb)
assert torch.equal(a, c); print("без флага: выход побитово прежний", tuple(a.shape))
sim = torch.randn(tb["c_f"].shape[:2] + (6,)); X = n.hz_catcols(tb, sim, tb["c_mask"]).numpy(); f = tb["c_f"].float().numpy(); cat = tb["c_cat"].numpy(); cm = tb["c_mask"].numpy(); R = np.concatenate([f, sim.numpy()], -1); err = 0
for i in range(8):
    for j in np.flatnonzero(cm[i])[:40]:
        g = np.flatnonzero(cm[i] & (cat[i] == cat[i, j])); k = len(g); r = R[i, g]
        z = np.clip((R[i, j] - r.mean(0)) / (r.std(0) + 1e-3), -5, 5) * (k > 1); p = ((f[i, j] > f[i, g]).sum(0) + 0.5 * (f[i, j] == f[i, g]).sum(0) - 0.5) / max(k - 1, 1)
        err = max(err, np.abs(X[i, j, :11] - z).max(), np.abs(X[i, j, 11:16] - p).max(), abs(X[i, j, 16] - np.log(k) / 5))
print("столбцы в категории против расчёта в лоб, макс. расхождение:", err); assert err < 2e-2
cfg2 = dict(cfg, hz_cat=True); torch.manual_seed(0); m2 = n.build_model(cfg2); m2.train(); rel = m2(tb).masked_fill(~tb["c_mask"], -1e4); (-(torch.log_softmax(rel, 1) * tb["target"].float()).sum()).backward()
print("градиент: hz_sc", m2.hz_sc.grad.abs().sum().item() > 0, "hz_ss", m2.hz_ss.grad.abs().sum().item() > 0, "параметров +", sum(p.numel() for p in m2.parameters()) - sum(p.numel() for p in m.parameters()))
m2.eval(); perm = torch.randperm(tb["c_mask"].shape[1]); tp = {k: (v[:, perm] if torch.is_tensor(v) and v.dim() >= 2 and k in ("target", "pair_cv") or (torch.is_tensor(v) and k.startswith("c_")) else v) for k, v in tb.items()}
with torch.no_grad(): d = (m2(tb)[:, perm] - m2(tp)).masked_fill(~tb["c_mask"][:, perm], 0).abs().max().item()
print("перестановка кандидатов меняет скор не больше чем на", d)
