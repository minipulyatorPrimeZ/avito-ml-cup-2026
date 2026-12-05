"""Патч nn_rank.py: --dw — веса лент train под распределение test (15_domain_weights.py: длина истории x длина ленты).
Влияет только на обучение (вес ленты в лоссе), архитектура не меняется. Пишет во временный файл."""
import ast
from pathlib import Path

src = Path(r"D:\avitoTech\competition\nn_rank.py")
s = src.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


rep('''def day_bucket(ts):''', '''DW = None         # 15_domain_weights.py: вес ленты train = доля её ячейки (история x длина ленты) в test / в train
DW_PATH = Path(r"D:\\avitoTech\\feats\\dw.npz")


def load_dw():
    global DW
    if DW is not None:
        return
    z = np.load(DW_PATH)
    DW = (z["h_bins"], z["n_bins"], z["w"].astype(np.float32))
    log(f"dw: загружено {DW_PATH}, веса {float(DW[2].min()):.2f}..{float(DW[2].max()):.2f}")


def day_bucket(ts):''')
rep('''        self.ncand = np.diff(self.coff)
''', '''        self.ncand = np.diff(self.coff)
        self.dw = None
        if DW is not None and split == "train":
            hb, nb, wt = DW
            hl = np.minimum(np.diff(self.hoff), 256)
            self.dw = wt[np.digitize(hl, hb) - 1, np.digitize(self.ncand, nb) - 1].astype(np.float32)
''')
rep('''        b["feed_id"] = self.feed_id[feeds]
        b["day"] = self.day[feeds].astype(np.float32)
        return b''', '''        b["feed_id"] = self.feed_id[feeds]
        b["day"] = self.day[feeds].astype(np.float32)
        if self.dw is not None:
            b["dw"] = self.dw[feeds]
        return b''')
rep('''            fw = torch.exp((tb["day"] - 14.0) / args.recency_tau) if args.recency_tau > 0 else None
''', '''            fw = torch.exp((tb["day"] - 14.0) / args.recency_tau) if args.recency_tau > 0 else None
            if "dw" in tb:                    # веса лент под распределение test (--dw)
                fw = tb["dw"] if fw is None else fw * tb["dw"]
''')
rep('''    if cfg.get("cpop", False):
        load_cpop()''', '''    if cfg.get("cpop", False):
        load_cpop()
    if cfg.get("dw", False):
        load_dw()''')
rep('''"istat2", "hf", "fcat", "idemb", "cpop"]}''', '''"istat2", "hf", "fcat", "idemb", "cpop", "dw"]}''')
rep('''    ap.add_argument("--cpop", action="store_true",''', '''    ap.add_argument("--dw", action="store_true",
                    help="веса лент train под распределение test: длина истории x длина ленты (15_domain_weights.py)")
    ap.add_argument("--cpop", action="store_true",''')
ast.parse(s)
Path(r"D:\avitoTech\tmp\nn_rank_new.py").write_text(s, encoding="utf-8")
print("ok", len(s))
