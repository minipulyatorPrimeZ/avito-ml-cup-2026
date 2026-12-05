import os

p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a[:60], t.count(a))
    t = t.replace(a, b)


rep('''def prod_loss(prod, pos, mask, tau=10.0, w=None):
''', '''def prod_loss_pl(prod, pos, mask, k=5, w=None):
    """Плакетт–Льюс по первым k местам боевого ранкера: последовательный выбор «лучший, затем лучший из оставшихся».
    -sum_j [s(pi_j) - logsumexp(s по всем, кто ещё не выбран)], j = 1..k; ленты короче k берут сколько есть."""
    p = pos.float().masked_fill(~mask, 1e6)
    order = p.argsort(1)                                            # по возрастанию позиции
    s = prod.float().masked_fill(~mask, -1e4).gather(1, order)      # логиты в порядке ранкера
    m = mask.gather(1, order)
    suf = torch.logcumsumexp(s.flip(1), 1).flip(1)                  # logsumexp по ещё не выбранным
    kk = min(k, s.shape[1])
    term = (s[:, :kk] - suf[:, :kk]) * m[:, :kk].float()
    cnt = m[:, :kk].float().sum(1).clamp(min=1.0)
    l = -term.sum(1) / cnt
    if w is None:
        return l.mean()
    return (l * w.float()).sum() / w.float().sum().clamp(min=1e-6)


def prod_loss(prod, pos, mask, tau=10.0, w=None):
''')
rep('''                loss = loss + args.aux_pos * prod_loss(prod, tb["pos"], tb["c_mask"], args.aux_tau, pw)''',
    '''                if args.aux_loss == "pl":
                    loss = loss + args.aux_pos * prod_loss_pl(prod, tb["pos"], tb["c_mask"], args.aux_k, pw)
                else:
                    loss = loss + args.aux_pos * prod_loss(prod, tb["pos"], tb["c_mask"], args.aux_tau, pw)''')
rep('''    ap.add_argument("--aux-tau", type=float, default=10.0,''', '''    ap.add_argument("--aux-loss", default="listnet", choices=["listnet", "pl"], help="потеря головы ранкера: listnet (softmax(-ранг/tau)) или pl (Плакетт–Льюс по первым --aux-k местам)")
    ap.add_argument("--aux-k", type=int, default=5, help="--aux-loss pl: сколько первых мест ранкера")
    ap.add_argument("--aux-tau", type=float, default=10.0,''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
