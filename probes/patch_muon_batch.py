"""25.11: пакетный Newton–Schulz в MuonAdamW (матрицы одной формы ортогонализуются вместе через bmm) — ускорение шага Muon."""
import os

P = r"D:\avitoTech\competition\nn_rank.py"
s = open(P, "rb").read().decode("utf-8")
assert "_ns_orth_batched" not in s

ADD = '''

def _ns_orth_batched(G, steps=5):
    """То же, что _ns_orth, для пакета матриц одной формы G (n, r, c): нормировка и итерации по каждой матрице."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tr:
        X = X.transpose(1, 2)
    return X.to(G.dtype)
'''
anchor = "\n\nclass MuonAdamW(torch.optim.Optimizer):"
assert s.count(anchor) == 1
s = s.replace(anchor, ADD + anchor)

OLD = """            if g["kind"] == "muon":
                m = g["momentum"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "mb" not in st:
                        st["mb"] = torch.zeros_like(p)
                    buf = st["mb"]
                    buf.mul_(m).add_(p.grad)
                    u = p.grad.add(buf, alpha=m)                  # nesterov
                    if g["split3"]:
                        parts_ = u.chunk(3, dim=0)
                        o = torch.cat([_ns_orth(x) for x in parts_], 0)
                        sc = 0.2 * math.sqrt(max(parts_[0].shape))
                    else:
                        o = _ns_orth(u)
                        sc = 0.2 * math.sqrt(max(u.shape))
                    if wd > 0:
                        p.mul_(1 - lr * wd)
                    p.add_(o, alpha=-lr * sc)"""
NEW = """            if g["kind"] == "muon":
                m = g["momentum"]
                blocks = {}                                       # форма -> [(параметр, номер блока, матрица)]
                ps = []
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "mb" not in st:
                        st["mb"] = torch.zeros_like(p)
                    buf = st["mb"]
                    buf.mul_(m).add_(p.grad)
                    u = p.grad.add(buf, alpha=m)                  # nesterov
                    parts_ = u.chunk(3, dim=0) if g["split3"] else (u,)
                    for j, x in enumerate(parts_):
                        blocks.setdefault(tuple(x.shape), []).append((len(ps), j, x))
                    ps.append((p, len(parts_)))
                outs = [[None] * k for _, k in ps]
                for shp, lst in blocks.items():               # пакетный Newton–Schulz по форме
                    o = _ns_orth_batched(torch.stack([x for _, _, x in lst]))
                    for (i, j, _), oi in zip(lst, o):
                        outs[i][j] = oi
                for (p, k), o in zip(ps, outs):
                    sc = 0.2 * math.sqrt(max(o[0].shape))
                    if wd > 0:
                        p.mul_(1 - lr * wd)
                    p.add_(torch.cat(o, 0) if k > 1 else o[0], alpha=-lr * sc)"""
assert s.count(OLD) == 1
s = s.replace(OLD, NEW)
tmp = r"D:\avitoTech\tmp\nn_rank_muonb.py"
open(tmp, "wb").write(s.encode("utf-8"))
print("written", tmp)
