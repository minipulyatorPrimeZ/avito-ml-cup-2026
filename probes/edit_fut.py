import os

p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b, cnt=1):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == cnt, (a[:70], t.count(a))
    t = t.replace(a, b)


RND_LINE = 'RND_PATH = Path(r"D:\\avitoTech\\feats\\rnd.npz")\n'
FUT_DIR_LINE = 'FUT_DIR = Path(r"D:\\avitoTech\\feats\\fut")\n'

# 1) глобальные: цель будущего намерения
rep(RND_LINE, RND_LINE + '''FUT = None        # 23_fut.py: цель «будущего намерения» (max cos кандидата с событиями пользователя после ленты); только train
''' + FUT_DIR_LINE + '''FUT_COL = 0       # 0 = все новые события, 1 = без 5 самых ранних (после клика)
FUT_DAY_MAX = -1  # дальний режим: цель только если следующая лента тоже в днях обучения


def load_fut(col, day_max):
    global FUT, FUT_COL, FUT_DAY_MAX
    assert (FUT_DIR / "DONE").exists(), f"нет {FUT_DIR / 'DONE'} — сначала 23_fut.py"
    FUT, FUT_COL, FUT_DAY_MAX = True, int(col), int(day_max)
    log(f"fut: цель из {FUT_DIR}, столбец {FUT_COL} ({'все новые события' if FUT_COL == 0 else 'без 5 ранних'}), день следующей ленты <= {FUT_DAY_MAX}")
''')
# 2) Block: загрузка цели
rep('''        self.rq = None
        if RND is not None and split == "train":''', '''        self.fut = None
        if FUT is not None and split == "train" and not isinstance(path, pa.Table):
            zf = np.load(FUT_DIR / "train" / (Path(path).name + ".npz"))
            fx = zf["x"][:, FUT_COL].astype(np.float32)
            assert len(fx) == len(self.item), (path, len(fx), len(self.item))
            if FUT_DAY_MAX >= 0:
                fx = np.where(zf["sday"] <= FUT_DAY_MAX, fx, np.nan)
            self.fut = fx
        self.rq = None
        if RND is not None and split == "train":''')
rep('''            b["rq"] = self.rq[feeds]
''', '''            b["rq"] = self.rq[feeds]
        if self.fut is not None:
            fv = np.full((B, M), np.nan, np.float32)
            fv[cr, cc_] = self.fut[csrc]
            b["fut_has"] = (np.isfinite(fv) | ~b["c_mask"]).all(1) & np.isfinite(fv).any(1)
            b["fut"] = np.nan_to_num(fv, nan=0.0)
''')
# 3) модель: голова
rep('''pair_sel="cos", pair_jit=False, pair_w=1):''', '''pair_sel="cos", pair_jit=False, pair_w=1, fut=False):''')
rep('''        if aux:   # вспомогательная голова: порядок боевого ранкера (дистилляция pos)
            self.head_prod = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
''', '''        if aux:   # вспомогательная голова: порядок боевого ранкера (дистилляция pos)
            self.head_prod = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
        self.fut = fut
        self.fut_out = None
        if fut:   # вспомогательная голова: «будущее намерение» (на что пользователь смотрел после ленты), только при обучении
            self.head_fut = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
''')
rep('''            rel = self.head(z).squeeze(-1)
            if both:''', '''            rel = self.head(z).squeeze(-1)
            self.fut_out = self.head_fut(z).squeeze(-1) if (self.fut and self.training) else None
            if both:''')
rep('''cfg.get("pair_jit", False), cfg.get("pair_w", 1))''', '''cfg.get("pair_jit", False), cfg.get("pair_w", 1), cfg.get("aux_fut", 0) > 0)''')
rep('''"pair_jit", "pair_w", "aux_clean"]}''', '''"pair_jit", "pair_w", "aux_clean", "aux_fut", "fut_tau", "fut_col"]}''')
# 4) загрузка цели при обучении
rep('''    set_ist_eval_window(args.ist_eval_window)
    cfg["ist_lag"]''', '''    set_ist_eval_window(args.ist_eval_window)
    if args.aux_fut > 0:
        load_fut(args.fut_col, args.day_max)
    cfg["ist_lag"]''')
# 5) потеря
rep('''            if getattr(model, "sel_loss", None) is not None:''', '''            if model.fut_out is not None and "fut" in tb:
                hasf = tb["fut_has"]
                if hasf.any():
                    m_ = tb["c_mask"][hasf]
                    tgt = torch.softmax((tb["fut"][hasf].float() / args.fut_tau).masked_fill(~m_, -1e4), 1)
                    lpf = F.log_softmax(model.fut_out[hasf].float().masked_fill(~m_, -1e4), 1)
                    loss = loss + args.aux_fut * (-(tgt * lpf).sum(1)).mean()
            if getattr(model, "sel_loss", None) is not None:''')
# 6) аргументы
rep('''    ap.add_argument("--aux-clean", action="store_true",''', '''    ap.add_argument("--aux-fut", type=float, default=0.0, help="вес головы «будущего намерения» (23_fut.py), 0 = выкл")
    ap.add_argument("--fut-tau", type=float, default=0.05, help="температура цели будущего намерения: softmax(max cos / tau) в ленте")
    ap.add_argument("--fut-col", type=int, default=0, choices=[0, 1], help="0 = все новые события, 1 = без 5 ранних (после клика)")
    ap.add_argument("--aux-clean", action="store_true",''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
