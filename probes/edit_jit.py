import os
p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "def load_dw():\r\n" in t else "\n"


def rep(a, b, cnt=1):
    global t
    a = a.replace("\n", nl); b = b.replace("\n", nl)
    assert t.count(a) == cnt, (a, t.count(a))
    t = t.replace(a, b)


rep('pair_heads=1, pair_sel="cos"):', 'pair_heads=1, pair_sel="cos", pair_jit=False):')
rep('        self.pair_sel = pair_sel\n', '        self.pair_sel = pair_sel\n        self.pair_jit = pair_jit       # обучение: число отбираемых событий случайно на каждом батче (k/2..2k), инференс — как задано\n')
rep('''        if self.pair_topk > 0 and hist.shape[1] > self.pair_topk + self.pair_last:''',
    '''        ktop, klast = self.pair_topk, self.pair_last
        if self.training and self.pair_jit and ktop > 0:
            ktop = int(torch.randint(max(1, ktop // 2), 2 * ktop + 1, ()).item())
            klast = int(torch.randint(max(0, klast // 2), 2 * klast + 1, ()).item())
        if ktop > 0 and hist.shape[1] > ktop + klast:''')
rep('''            ks[:, :, :self.pair_last] = -3.0                 # последние события берём отдельно, без дублей
            top = ks.topk(self.pair_topk, -1).indices
            last = torch.arange(self.pair_last, device=S.device)[None, None, :].expand(bb, mm_, -1)''',
    '''            ks[:, :, :klast] = -3.0                 # последние события берём отдельно, без дублей
            top = ks.topk(ktop, -1).indices
            last = torch.arange(klast, device=S.device)[None, None, :].expand(bb, mm_, -1)''')
rep('cfg.get("pair_heads", 1), cfg.get("pair_sel", "cos"))', 'cfg.get("pair_heads", 1), cfg.get("pair_sel", "cos"), cfg.get("pair_jit", False))')
rep('"pair_stages", "pair_heads", "pair_sel"]}', '"pair_stages", "pair_heads", "pair_sel", "pair_jit"]}')
rep('    ap.add_argument("--pair-sel-w",', '    ap.add_argument("--pair-jit", action="store_true", help="arch pair: при обучении число отбираемых событий случайно на каждом батче (k/2..2k, last/2..2·last)")\n    ap.add_argument("--pair-sel-w",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
