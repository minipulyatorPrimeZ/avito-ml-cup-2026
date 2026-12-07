"""08.12: --hist-neg hard: (1) режим rand побитово как раньше; (2) состав отрицательных: доля той же категории, cos с позитивом, сколько валидных; (3) позитива и товаров истории среди отрицательных нет."""
import sys, importlib.util
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, r"D:\avitoTech\repo_new")
import nn_rank as n
from pathlib import Path
from common import parts
sp = importlib.util.spec_from_file_location("old", r"D:\avitoTech\tmp\nn_rank_prev.py"); old = importlib.util.module_from_spec(sp); sp.loader.exec_module(old)
D = r"D:\avitoTech\competition\competition"; torch.set_num_threads(4)
cfg, sd, info = n.load_ckpt(Path(r"D:\avitoTech\competition\runs\far_hz_e6"), "best"); n.build_model(cfg); n.set_ist_eval_window(2); n.need_pop(cfg, D, ["train"])
E = n.load_embeddings(D, "train", False); files = [parts(D, "train")[37]]
acc = {k: [] for k in ("rand", "hard")}; nb = 0
for b in n.batch_stream(files, E, cfg["hmax"], 12000, 256, True, 0):
    tb = n.to_dev(b, torch.device("cpu"))
    torch.manual_seed(5); a = old.make_pseudo(tb, 24, 24, "nonfeed"); torch.manual_seed(5); c = n.make_pseudo(tb, 24, 24, "nonfeed")
    assert all(torch.equal(a[k], c[k]) for k in a if torch.is_tensor(a[k])), "rand изменился"
    for m in ("rand", "hard"):
        torch.manual_seed(5); p = n.make_pseudo(tb, 24, 24, "nonfeed", m); ok = p["c_mask"][:, 1:]; same = (p["c_cat"][:, 1:] == p["c_cat"][:, :1]) & ok
        e = F.normalize(p["c_emb"].float(), dim=-1); cs = (e[:, :1] * e[:, 1:]).sum(-1)
        acc[m].append((same.sum().item() / ok.sum().item(), ok.float().sum(1).mean().item(), cs[ok].mean().item(), cs[same].mean().item(), (cs[ok] > 0.99999).float().mean().item(), same.float().sum(1).mean().item(), (same.sum(1) == 0).float().mean().item()))
    nb += 1
    if nb == 4: break
print("rand: побитово как раньше")
for m, v in acc.items(): x = np.mean(v, 0); print(f"{m}: доля той же категории {x[0]:.3f}; валидных отрицательных {x[1]:.1f}; cos с позитивом {x[2]:.3f}, в той же категории {x[3]:.3f}; копий позитива {x[4]:.5f}; той же категории на якорь {x[5]:.1f}; якорей без них {x[6]:.3f}")
