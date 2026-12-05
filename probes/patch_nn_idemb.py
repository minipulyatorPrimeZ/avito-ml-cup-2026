"""Патч nn_rank.py: --idemb — обучаемые эмбеддинги id частых товаров (словарь 12_idvocab.py, >= 20 показов в train)
для кандидатов и событий истории; общая таблица [V+1, 32] с нулевым стартом (индекс 0 = редкий/неизвестный товар),
отдельные проекции 32 -> d для кандидата и истории. Пишет во временный файл и проверяет синтаксис."""
import ast
from pathlib import Path

src = Path(r"D:\avitoTech\competition\nn_rank.py")
s = src.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:70], s.count(old))
    s = s.replace(old, new)


# 1) глобальный словарь + загрузка + поиск
rep('''def day_bucket(ts):''', '''IDV = None        # 12_idvocab.py: отсортированные item_id частых товаров (>= 20 показов в train) для --idemb
IDV_PATH = Path(r"D:\\avitoTech\\feats\\idvocab.npz")
IDEMB_DIM = 32


def load_idv():
    global IDV
    if IDV is not None:
        return
    IDV = np.load(IDV_PATH)["ids"].astype(np.int64)
    log(f"idvocab: загружено {IDV_PATH}, товаров {len(IDV):,}")


def idv_lookup(ids):
    """item_id -> индекс в таблице эмбеддингов (1..V), 0 = товара нет в словаре."""
    x = ids.astype(np.int64)
    j = np.minimum(np.searchsorted(IDV, x), len(IDV) - 1)
    return np.where(IDV[j] == x, j + 1, 0).astype(np.int64)


def day_bucket(ts):''')
# 2) Block: история item_id нужна и для --idemb
rep('''        self.hitem = L(t.column("history__item_id")).flat() if ITEMF is not None else None''',
    '''        self.hitem = L(t.column("history__item_id")).flat() if (ITEMF is not None or IDV is not None) else None''')
rep('''        b["item_id"] = np.zeros((B, M), np.int64)
        b["item_id"][r, c] = self.item[src]
''', '''        b["item_id"] = np.zeros((B, M), np.int64)
        b["item_id"][r, c] = self.item[src]
        if IDV is not None:
            b["c_idv"] = np.zeros((B, M), np.int64)
            b["c_idv"][r, c] = idv_lookup(self.item[src])
''')
rep('''        if self.hitem is not None:
            # f4, f5 товаров истории''', '''        if IDV is not None:
            b["h_idv"] = np.zeros((B, H), np.int64)
            b["h_idv"][r, c] = idv_lookup(self.hitem[src])
        if self.hitem is not None and ITEMF is not None:
            # f4, f5 товаров истории''')
# 3) модель
rep('''                 xf_mode="both", istat=False, catf=False, bias_mlp=False, istat2=False, hf=False, fcat=False):
        super().__init__()''', '''                 xf_mode="both", istat=False, catf=False, bias_mlp=False, istat2=False, hf=False, fcat=False, idemb_n=0):
        super().__init__()
        self.idemb_n = idemb_n
        if idemb_n:   # эмбеддинги id частых товаров: старт с нуля = сеть начинает как без них
            self.idemb = nn.Embedding(idemb_n, IDEMB_DIM, padding_idx=0)
            nn.init.zeros_(self.idemb.weight)
            self.idproj_c = nn.Linear(IDEMB_DIM, d)
            self.idproj_h = nn.Linear(IDEMB_DIM, d)''')
rep('''        rec = torch.arange(H, device=hn.device).clamp(max=256)[None, :]
        hist = self.item(hn) + self.cat(b["h_cat"]) + self.et(b["h_et"]) + self.src(b["h_src"]) + self.rec(rec)
        if self.hf:
            hist = hist + self.hf_proj(b["h_f"].float())''', '''        if self.idemb_n:
            cand = cand + self.idproj_c(self.idemb(b["c_idv"]))
        rec = torch.arange(H, device=hn.device).clamp(max=256)[None, :]
        hist = self.item(hn) + self.cat(b["h_cat"]) + self.et(b["h_et"]) + self.src(b["h_src"]) + self.rec(rec)
        if self.hf:
            hist = hist + self.hf_proj(b["h_f"].float())
        if self.idemb_n:
            hist = hist + self.idproj_h(self.idemb(b["h_idv"]))''')
rep('''                  cfg.get("hf", False), cfg.get("fcat", False))''',
    '''                  cfg.get("hf", False), cfg.get("fcat", False), cfg.get("idemb_n", 0) if cfg.get("idemb", False) else 0)''')
rep('''    if cfg.get("hf", False):
        load_itemf()''', '''    if cfg.get("hf", False):
        load_itemf()
    if cfg.get("idemb", False):
        load_idv()''')
# 4) train: флаг в cfg, размер словаря
rep('''"istat2", "hf", "fcat"]}
    need_pop(cfg, data, ["train", "val", "test"])''', '''"istat2", "hf", "fcat", "idemb"]}
    need_pop(cfg, data, ["train", "val", "test"])
    if cfg["idemb"]:
        cfg["idemb_n"] = len(IDV) + 1''')
rep('''    ap.add_argument("--istat", action="store_true", help="статистики товара/пользователя из прошлого train (10_itemstats.py)")''',
    '''    ap.add_argument("--istat", action="store_true", help="статистики товара/пользователя из прошлого train (10_itemstats.py)")
    ap.add_argument("--idemb", action="store_true",
                    help="обучаемые эмбеддинги id частых товаров (12_idvocab.py) для кандидатов и истории")''')
ast.parse(s)
Path(r"D:\avitoTech\tmp\nn_rank_new.py").write_text(s, encoding="utf-8")
print("ok", len(s))
