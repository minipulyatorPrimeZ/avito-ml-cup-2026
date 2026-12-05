import os
import shutil

p = r"D:\avitoTech\competition\nn_rank.py"
shutil.copy(p, r"D:\avitoTech\tmp\nn_rank_before_itemmlp.py")
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a[:70], t.count(a))
    t = t.replace(a, b)


rep('''def make_pseudo(tb, n_own=24, n_oth=24):''', '''class ItemTower(nn.Module):
    """--item-mlp: нелинейная «башня» содержания товара: Linear + MLP с остаточной связью; последний слой MLP — нули, на старте = Linear.
    Гипотеза (14.11): о незнакомых товарах сеть судит только по содержанию; новые ансамбли выигрывают именно на них."""

    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(128, d)
        self.mlp = nn.Sequential(nn.Linear(128, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x):
        return self.lin(x) + self.mlp(x)


def make_pseudo(tb, n_own=24, n_oth=24):''')
rep('''pair_jit=False, pair_w=1, fut=False, past=False, aux_hist=False):
        super().__init__()''', '''pair_jit=False, pair_w=1, fut=False, past=False, aux_hist=False, item_mlp=False):
        super().__init__()''')
rep('''        self.item = nn.Linear(128, d)
''', '''        self.item = ItemTower(d) if item_mlp else nn.Linear(128, d)
''')
rep('''cfg.get("past", False), cfg.get("aux_hist", 0) > 0)''', '''cfg.get("past", False), cfg.get("aux_hist", 0) > 0, cfg.get("item_mlp", False))''')
rep('''"aux_hist", "hist_own", "hist_oth"]}''', '''"aux_hist", "hist_own", "hist_oth", "item_mlp"]}''')
rep('''    ap.add_argument("--aux-hist", type=float, default=0.0,''', '''    ap.add_argument("--item-mlp", action="store_true", help="нелинейная башня содержания товара (ItemTower), на старте = Linear")
    ap.add_argument("--aux-hist", type=float, default=0.0,''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
