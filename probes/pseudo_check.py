"""Проверка псевдо-лент (make_pseudo) на одном файле train: число якорей, заполненность негативов, удалённые дубли позитива,
и нет ли ярлыка: max cos(кандидат, история псевдо-ленты) у позитива против негативов (в реальных лентах кандидат никогда не в истории)."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\avitoTech\competition")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("nr", r"D:\avitoTech\competition\nn_rank.py")
nr = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
spec.loader.exec_module(nr)
from common import parts  # noqa: E402

DATA = r"D:\avitoTech\competition\competition"
f = parts(DATA, "train")[5]
E = nr.load_embeddings(nr.Path(DATA), "train", False)
blk = nr.Block(f, E, 256)
rng = np.random.default_rng(0)
torch.manual_seed(0)
stats = []
for bi, feeds in enumerate(blk.batches(12000, 512, True, rng)[:30]):
    b = blk.make(feeds)
    tb = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items() if isinstance(v, np.ndarray) and v.dtype != object}
    pb = nr.make_pseudo(tb, 24, 24)
    if pb is None:
        continue
    A, C = pb["c_mask"].shape
    cm = pb["c_mask"]
    cn = F.normalize(pb["c_emb"].float(), dim=-1)
    hn = F.normalize(pb["h_emb"].float(), dim=-1)
    S = torch.einsum("acd,ahd->ach", cn, hn).masked_fill(~pb["h_mask"][:, None, :], -2).max(-1).values
    pos_s = S[:, 0]
    own_s = S[:, 1:25][cm[:, 1:25]]
    oth_s = S[:, 25:][cm[:, 25:]]
    stats.append((len(feeds), A, cm[:, 1:25].float().sum(1).mean().item(), cm[:, 25:].float().sum(1).mean().item(),
                  pb["h_mask"].float().sum(1).mean().item(), pos_s.mean().item(), own_s.mean().item(), oth_s.mean().item(),
                  (pos_s > 0.9999).float().mean().item(), (own_s > 0.9999).float().mean().item(), (oth_s > 0.9999).float().mean().item()))
s = np.array(stats)
names = ["лент в батче", "якорей", "своих негативов", "чужих якорей", "событий в истории", "max cos позитива", "max cos своих нег.",
         "max cos чужих", "доля cos=1 позитив", "доля cos=1 свои", "доля cos=1 чужие"]
for n, v in zip(names, s.mean(0)):
    print(f"{n}: {v:.4f}")
