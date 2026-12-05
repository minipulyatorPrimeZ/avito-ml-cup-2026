"""23.11: Muon + WSD в nn_rank.py (идея из публичного описания решения hivaze; код свой). Без флагов поведение прежнее.
--opt muon      : MuonAdamW — Muon (Newton–Schulz, nesterov momentum, развязанный wd, масштаб 0.2·sqrt(max(A, B)) как у AdamW по RMS) на 2D-матрицах
                  линейных слоёв (in_proj_weight внимания режется на Q, K, V); AdamW (betas 0.9, 0.98) на эмбеддингах, головах d→1 и векторах (векторы без wd).
--sched wsd     : разогрев --warmup шагов, константа, охлаждение последних --cooldown долей шагов: f = 0.03 + 0.97·(1 − sqrt(прогресс)).
--muon-mom      : момент Muon (0.95)."""
import os

P = r"D:\avitoTech\competition\nn_rank.py"
s = open(P, "rb").read().decode("utf-8")
assert "class MuonAdamW" not in s

CLS = '''

def _ns_orth(G, steps=5):
    """Ньютон–Шульц (квинтика): приближённая ортогонализация матрицы G (сингулярные числа -> ~[0.7, 1.2])."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    X = X / (X.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tr:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """--opt muon (23.11): группы kind='muon' — Muon; kind='adam' — AdamW. Один lr (LambdaLR масштабирует все группы)."""

    def __init__(self, groups, lr, momentum=0.95, betas=(0.9, 0.98), eps=1e-8):
        super().__init__(groups, dict(lr=lr, momentum=momentum, betas=betas, eps=eps, wd=0.0, kind="adam", split3=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, wd = g["lr"], g["wd"]
            if g["kind"] == "muon":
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
                    p.add_(o, alpha=-lr * sc)
            else:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                        st["t"] = 0
                    st["t"] += 1
                    t = st["t"]
                    st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    den = (st["v"] / (1 - b2 ** t)).sqrt_().add_(g["eps"])
                    if wd > 0:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(st["m"], den, value=-lr / (1 - b1 ** t))
        return None


def muon_groups(model, wd):
    """Разбиение параметров для MuonAdamW: 2D-матрицы линейных слоёв (min размер > 1, не эмбеддинги) — Muon; in_proj_weight — с разрезом на Q, K, V."""
    emb = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    mu, mu3, ad_w, ad_n = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in emb and min(p.shape) > 1:
            (mu3 if n.endswith("in_proj_weight") else mu).append(p)
        elif p.ndim >= 2:
            ad_w.append(p)
        else:
            ad_n.append(p)
    gs = []
    if mu:
        gs.append(dict(params=mu, kind="muon", wd=wd, split3=False))
    if mu3:
        gs.append(dict(params=mu3, kind="muon", wd=wd, split3=True))
    if ad_w:
        gs.append(dict(params=ad_w, kind="adam", wd=wd))
    if ad_n:
        gs.append(dict(params=ad_n, kind="adam", wd=0.0))
    return gs, (sum(p.numel() for p in mu + mu3), sum(p.numel() for p in ad_w + ad_n))

'''
anchor = "\nclass ItemTower(nn.Module):"
assert s.count(anchor) == 1
s = s.replace(anchor, CLS + anchor)

OLD_OPT = """    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_est)))))
    amp = dev.type == "cuda" and args.amp"""
NEW_OPT = """    if args.opt == "muon":                     # 23.11: Muon на матрицах, AdamW на остальном
        gs, (n_mu, n_ad) = muon_groups(model, args.wd)
        opt = MuonAdamW(gs, lr=args.lr, momentum=args.muon_mom)
        log(f"оптимизатор Muon + AdamW: Muon {n_mu:,} параметров, AdamW {n_ad:,}; wd {args.wd}, момент {args.muon_mom}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    if args.sched == "wsd":                    # 23.11: разогрев -> константа -> охлаждение последних --cooldown долей шагов
        c0 = (1.0 - args.cooldown) * steps_est

        def _wsd(s_):
            w = min(1.0, (s_ + 1) / args.warmup)
            if s_ < c0:
                return w
            pr = min(1.0, (s_ - c0) / max(1.0, steps_est - c0))
            return w * (0.03 + 0.97 * (1.0 - math.sqrt(pr)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _wsd)
        log(f"расписание WSD: разогрев {args.warmup}, константа до шага {int(c0)}, охлаждение до {steps_est}")
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_est)))))
    amp = dev.type == "cuda" and args.amp"""
assert s.count(OLD_OPT) == 1
s = s.replace(OLD_OPT, NEW_OPT)

OLD_ARG = '    ap.add_argument("--warmup", type=int, default=500)'
NEW_ARG = OLD_ARG + '''
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"], help="оптимизатор: adamw (как было) или muon (Muon на матрицах + AdamW на остальном, 23.11)")
    ap.add_argument("--muon-mom", type=float, default=0.95, help="--opt muon: момент Nesterov")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "wsd"], help="расписание lr: cosine (как было) или wsd (константа + охлаждение)")
    ap.add_argument("--cooldown", type=float, default=0.2, help="--sched wsd: доля шагов охлаждения в конце")'''
assert s.count(OLD_ARG) == 1
s = s.replace(OLD_ARG, NEW_ARG)

# конфиг чекпойнта: записать новые параметры обучения (для истории)
OLD_CFG = '"aux_wcat", "wcat_tau", "aux_shuffle", "cfv"]}'
assert s.count(OLD_CFG) == 1
s = s.replace(OLD_CFG, '"aux_wcat", "wcat_tau", "aux_shuffle", "cfv", "opt", "sched", "cooldown", "muon_mom"]}')

tmp = r"D:\avitoTech\tmp\nn_rank_muon.py"
open(tmp, "wb").write(s.encode("utf-8"))
print("written", tmp)
