"""Патч nn_rank.py: --cpop — популярность товара в своём периоде (13_cpop.py): сколько чужих пользователей опорной
выборки имеют товар в истории (ch) и в скольких чужих лентах он кандидат (cc). Пишет во временный файл."""
import ast
from pathlib import Path

src = Path(r"D:\avitoTech\competition\nn_rank.py")
s = src.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


rep('''def day_bucket(ts):''', '''CPOP = None       # 13_cpop.py: популярность в своём периоде по опорной выборке чужих лент
CPOP_PATH = Path(r"D:\\avitoTech\\feats\\cpop.npz")
NCPOP = 5         # [log1p ch, log1p cc, ch>0, z(log1p ch) в ленте, z(log1p cc) в ленте] — z считаются в forward


def load_cpop():
    global CPOP
    if CPOP is not None:
        return
    z = np.load(CPOP_PATH)
    n_tbl = sum(1 for k in z.files if k.startswith("tbl_keys_"))
    CPOP = {"tables": [(z[f"tbl_keys_{k}"].astype(np.int64), z[f"tbl_ch_{k}"].astype(np.float32), z[f"tbl_cc_{k}"].astype(np.float32))
                       for k in range(n_tbl)],
            "train_tbl": z["train_tbl"], "val_tbl": int(z["val_tbl"][0]), "test_tbl": int(z["test_tbl"][0]),
            "test_ref": np.sort(z["test_ref"].astype(np.int64))}
    log(f"cpop: загружено {CPOP_PATH}, таблиц {n_tbl}")


def user_parity(u):
    """Та же чётность, что в 13_cpop.py: строка train смотрит в выборку пользователей ДРУГОЙ чётности."""
    u = np.asarray(u).astype(np.uint64)
    return ((((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) >> np.uint64(7)) & np.uint64(1)).astype(np.int64)


def day_bucket(ts):''')
rep('''        self.user_id = t.column("user_id").to_numpy()
''', '''        self.user_id = t.column("user_id").to_numpy()
        if CPOP is not None:
            # своя опорная таблица для каждой ленты + надо ли вычесть свою ленту (val/test: она в выборке)
            fid64 = t.column("feed_id").to_numpy().astype(np.int64)
            if split == "train":
                d = ((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702)
                d = np.clip(d, 0, len(CPOP["train_tbl"]) - 1)
                self.cp_tbl = CPOP["train_tbl"][d, user_parity(self.user_id)].astype(np.int64)
                self.cp_self = np.zeros(t.num_rows, np.float32)
            else:
                self.cp_tbl = np.full(t.num_rows, CPOP["val_tbl"] if split == "val" else CPOP["test_tbl"], np.int64)
                inref = np.ones(t.num_rows, bool) if split == "val" else np.isin(fid64, CPOP["test_ref"])
                self.cp_self = (inref & (self.user_id != 0)).astype(np.float32)
''')
rep('''        if ISTAT2 is not None:
            b["c_ist2"] = np.zeros((B, M, NIST2 - 1), np.float32)''', '''        if CPOP is not None:
            b["c_cpop"] = np.zeros((B, M, 3), np.float32)
            tb_ = self.cp_tbl[feeds][r]
            ids = self.item[src].astype(np.int64)
            ch = np.zeros(len(ids), np.float32)
            cc = np.zeros(len(ids), np.float32)
            for k in np.unique(tb_):
                mk = tb_ == k
                keys, tch, tcc = CPOP["tables"][int(k)]
                x = ids[mk]
                j = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
                hit = keys[j] == x
                ch[mk] = np.where(hit, tch[j], 0)
                cc[mk] = np.where(hit, tcc[j], 0)
            cc = np.maximum(cc - self.cp_self[feeds][r], 0)
            b["c_cpop"][r, c, 0] = np.log1p(ch)
            b["c_cpop"][r, c, 1] = np.log1p(cc)
            b["c_cpop"][r, c, 2] = ch > 0
        if ISTAT2 is not None:
            b["c_ist2"] = np.zeros((B, M, NIST2 - 1), np.float32)''')
rep('''fcat=False, idemb_n=0):
        super().__init__()''', '''fcat=False, idemb_n=0, cpop=False):
        super().__init__()
        self.cpop = cpop''')
rep('''        nx += NHF if hf else 0
''', '''        nx += NHF if hf else 0
        nx += NCPOP if cpop else 0
''')
rep('''        if self.istat2:
            # популярность в историях train (прошлое)''', '''        if self.cpop:
            # популярность в своём периоде (чужие ленты опорной выборки) + z-score в ленте
            cp = b["c_cpop"].float()
            w = c_mask[..., None].float()
            raw = cp[..., :2]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zc = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, cp, zc], -1)
        if self.istat2:
            # популярность в историях train (прошлое)''')
rep('''cfg.get("idemb_n", 0) if cfg.get("idemb", False) else 0)''',
    '''cfg.get("idemb_n", 0) if cfg.get("idemb", False) else 0,
                  cfg.get("cpop", False))''')
rep('''    if cfg.get("idemb", False):
        load_idv()''', '''    if cfg.get("idemb", False):
        load_idv()
    if cfg.get("cpop", False):
        load_cpop()''')
rep('''"istat2", "hf", "fcat", "idemb"]}''', '''"istat2", "hf", "fcat", "idemb", "cpop"]}''')
rep('''    ap.add_argument("--idemb", action="store_true",''', '''    ap.add_argument("--cpop", action="store_true",
                    help="популярность товара в своём периоде по чужим лентам (13_cpop.py), без утечки своего клика")
    ap.add_argument("--idemb", action="store_true",''')
ast.parse(s)
Path(r"D:\avitoTech\tmp\nn_rank_new.py").write_text(s, encoding="utf-8")
print("ok", len(s))
