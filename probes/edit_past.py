import os

p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a[:70], t.count(a))
    t = t.replace(a, b)


rep('''def user_parity(u):
''', '''PAST = False      # 25_past.py: прошлые показы тому же пользователю в его более ранних лентах train (флаг --past)
PAST_DIR = Path(r"D:\\avitoTech\\feats\\past_nn")
NPAST = 12        # см. 25_past.py; в forward ещё 2 z-score в ленте (max cos с пролистанными / с кликнутыми)


def load_past():
    global PAST
    if not PAST:
        assert (PAST_DIR / "DONE").exists(), f"нет {PAST_DIR / 'DONE'} — сначала 25_past.py"
        PAST = True
        log(f"past: признаки из {PAST_DIR}")


def user_parity(u):
''')
rep('''        self.fut = None
        if FUT is not None and split == "train" and not isinstance(path, pa.Table):''',
    '''        self.past = None
        if PAST:
            assert not isinstance(path, pa.Table), "past: нужен путь к файлу"
            self.past = np.zeros((len(self.item), NPAST), np.float16)
            fp_ = PAST_DIR / split / (Path(path).name + ".npz")
            if fp_.exists():
                zq = np.load(fp_)
                sfx = "" if split == "train" else str(max(IST_EVAL_WINDOW, 2))
                self.past[zq["idx" + sfx]] = zq["x" + sfx]
            else:
                log(f"past: нет {fp_} — признаки нули (val2 для --past не годится)")
        self.fut = None
        if FUT is not None and split == "train" and not isinstance(path, pa.Table):''')
rep('''            b["c_cv"][r, c] = self.cv[src]
''', '''            b["c_cv"][r, c] = self.cv[src]
        if self.past is not None:
            b["c_past"] = np.zeros((B, M, NPAST), np.float32)
            b["c_past"][r, c] = self.past[src]
''')
rep('''pair_jit=False, pair_w=1, fut=False):
        super().__init__()
        self.cpop = cpop
        self.covis = covis
''', '''pair_jit=False, pair_w=1, fut=False, past=False):
        super().__init__()
        self.cpop = cpop
        self.covis = covis
        self.past = past
''')
rep('''        nx += (NCV + 2) if covis else 0
''', '''        nx += (NCV + 2) if covis else 0
        nx += (NPAST + 2) if past else 0
''')
rep('''            num = torch.cat([num, cvf, zc], -1)
''', '''            num = torch.cat([num, cvf, zc], -1)
        if self.past:
            # прошлые показы тому же пользователю (25_past.py) + z-score в ленте: max cos с пролистанными / с кликнутыми
            pf = b["c_past"].float()
            w = c_mask[..., None].float()
            raw = pf[..., [4, 7]]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zq = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w * pf[..., :1]
            num = torch.cat([num, pf, zq], -1)
''')
rep('''cfg.get("pair_w", 1), cfg.get("aux_fut", 0) > 0)''', '''cfg.get("pair_w", 1), cfg.get("aux_fut", 0) > 0, cfg.get("past", False))''')
rep('''    if cfg.get("covis", False):
        load_covis()
''', '''    if cfg.get("covis", False):
        load_covis()
    if cfg.get("past", False):
        load_past()
''')
rep('''"aux_clean", "aux_fut", "fut_tau", "fut_col"]}''', '''"aux_clean", "aux_fut", "fut_tau", "fut_col", "past"]}''')
rep('''    ap.add_argument("--cpop", action="store_true",''', '''    ap.add_argument("--past", action="store_true",
                    help="прошлые показы тому же пользователю: что показывали и что он пролистал/кликнул в прошлых лентах train (25_past.py)")
    ap.add_argument("--cpop", action="store_true",''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
