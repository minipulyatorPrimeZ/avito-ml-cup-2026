import os
p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "def load_dw():\r\n" in t else "\n"


def rep(a, b, cnt=1):
    global t
    a = a.replace("\n", nl); b = b.replace("\n", nl)
    assert t.count(a) == cnt, (a, t.count(a))
    t = t.replace(a, b)


rep('pair_sel="cos", pair_jit=False):', 'pair_sel="cos", pair_jit=False, pair_w=1):')
rep('''            p, q = 48, 32
            qh = 24 ''', '''            p, q = 48 * pair_w, 32 * pair_w          # pair_w — множитель ширины парного MLP (1 = как было)
            qh = 24 ''')
rep('''            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, gout))''',
    '''            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0), 128 * pair_w), nn.GELU(), nn.Dropout(dropout), nn.Linear(128 * pair_w, gout))''')
rep('cfg.get("pair_sel", "cos"), cfg.get("pair_jit", False))', 'cfg.get("pair_sel", "cos"), cfg.get("pair_jit", False), cfg.get("pair_w", 1))')
rep('"pair_sel", "pair_jit"]}', '"pair_sel", "pair_jit", "pair_w"]}')
rep('    ap.add_argument("--pair-jit",', '    ap.add_argument("--pair-w", type=int, default=1, help="arch pair: множитель ширины парного MLP (проекции 48, скрытый 128, выход 32)")\n    ap.add_argument("--pair-jit",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
