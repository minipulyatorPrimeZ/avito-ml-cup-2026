"""22.11: --cfv (CF-векторы товаров, 28_cfvec.py) в nn_rank.py -> копия D:\\avitoTech\\tmp\\nn_rank_cfv.py (подмена — после CPU-теста).
Только сходства в одной корзине: cos(CF кандидата, CF события истории) — 9 признаков кандидата + пара (cos, есть) в парном MLP."""
import os

SRC = r"D:\avitoTech\competition\nn_rank.py"
DST = r"D:\avitoTech\tmp\nn_rank_cfv.py"
s = open(SRC, "rb").read().decode("utf-8")
assert "\r\n" not in s and "CFV" not in s


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1. глобалы и загрузка
rep('''def load_covis_seq():
''', r'''CFV = None        # 28_cfvec.py: CF-векторы товаров по корзинам {1: P1, 2: P2, 3: P3} -> (ids, vec float16, lnu float16); флаг --cfv
CFV_DIR = Path(r"D:\avitoTech\feats\cfv")
NCFV = 9          # признаки кандидата из CF-сходств с историей (в forward)


def load_cfv():
    global CFV
    if CFV is None:
        cf = {}
        for v in (1, 2, 3):
            p = CFV_DIR / f"P{v}.npz"
            if p.exists():
                z = np.load(p)
                cf[v] = (z["ids"].astype(np.int64), z["vec"], z["lnu"].astype(np.float32))
        assert cf, f"нет {CFV_DIR}: сначала 28_cfvec.py"
        CFV = cf
        log(f"cfv: корзины {sorted(CFV)} из {CFV_DIR}, размерность {next(iter(CFV.values()))[1].shape[1]}, "
            f"товаров {', '.join(f'P{v} {len(CFV[v][0]):,}' for v in sorted(CFV))}")


def cfv_lookup(win, ids):
    """win — корзина каждой строки (0 — индекса нет), ids — item_id -> (vec [n, D] float16, has [n] bool, lnu [n] float32)"""
    D = next(iter(CFV.values()))[1].shape[1]
    vec = np.zeros((len(ids), D), np.float16)
    has = np.zeros(len(ids), bool)
    lnu = np.zeros(len(ids), np.float32)
    for v in np.unique(win):
        if v == 0:
            continue
        assert int(v) in CFV, f"cfv: нет корзины P{int(v)}"
        keys, vv, ll = CFV[int(v)]
        mk = np.nonzero(win == v)[0]
        x = ids[mk].astype(np.int64)
        j = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
        hit = keys[j] == x
        mh = mk[hit]
        jh = j[hit]
        vec[mh] = vv[jh]
        has[mh] = True
        lnu[mh] = ll[jh]
    return vec, has, lnu


def load_covis_seq():
''')

# 2. окно корзины и id товаров истории нужны и для --cfv
rep("        if ISTAT is not None or ISTAT2 is not None:\n", "        if ISTAT is not None or ISTAT2 is not None or CFV is not None:\n")
rep('self.hitem = L(t.column("history__item_id")).flat() if (ITEMF is not None or IDV is not None) else None',
    'self.hitem = L(t.column("history__item_id")).flat() if (ITEMF is not None or IDV is not None or CFV is not None) else None')

# 3. батч: кандидаты и события истории
rep('''        csrc, cr, cc_ = src, r, c            # src, r, c ниже переиспользуются для событий истории
''', '''        csrc, cr, cc_ = src, r, c            # src, r, c ниже переиспользуются для событий истории
        if CFV is not None:
            vec, has, lnu = cfv_lookup(self.ist_v[feeds][r], self.item[src])
            b["c_cfv"] = np.zeros((B, M, vec.shape[1]), np.float16)
            b["c_cfv"][r, c] = vec
            b["c_cfh"] = np.zeros((B, M, 2), np.float32)
            b["c_cfh"][r, c, 0] = has
            b["c_cfh"][r, c, 1] = lnu / 5.0
''')
rep('''        b["h_mask"][r, c] &= self.hemb[src] >= 0
''', '''        b["h_mask"][r, c] &= self.hemb[src] >= 0
        if CFV is not None:
            vec, has, _ = cfv_lookup(self.ist_v[feeds][r], self.hitem[src])
            b["h_cfv"] = np.zeros((B, H, vec.shape[1]), np.float16)
            b["h_cfv"][r, c] = vec
            b["h_cfh"] = np.zeros((B, H), bool)
            b["h_cfh"][r, c] = has
''')

# 4. модель: параметр, размеры входов
rep("covis_seq=False, ret=(False, False), fut_in=(False, 0.0)):", "covis_seq=False, ret=(False, False), fut_in=(False, 0.0), cfv=False):")
rep('''        self.lead = lead
''', '''        self.lead = lead
        self.cfv = cfv                # --cfv (22.11, H11): CF-сходства кандидата с историей (28_cfvec.py)
        self._cf_pair = None
''')
rep('''        nx += 2 if self.ret_feat else 0
''', '''        nx += 2 if self.ret_feat else 0
        nx += NCFV if cfv else 0
''')
rep("nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0), 128 * pair_w)",
    "nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0) + (2 if cfv else 0), 128 * pair_w)")
rep("nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0), 128)",
    "nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0) + (2 if cfv else 0), 128)")

# 5. forward: признаки кандидата
rep('''        icont = self.item_fn(cn, b["c_cat"]) + self.cat(b["c_cat"])
''', '''        self._cf_pair = None
        if self.cfv:
            # CF-сходства кандидата с событиями истории (28_cfvec.py; у ленты одна корзина -> общий базис)
            with torch.autocast(device_type=cn.device.type, enabled=False):
                chas = b["c_cfh"][..., 0] > 0.5
                valid = chas[:, :, None] & (b["h_cfh"] & h_mask)[:, None, :]
                Scf = torch.einsum("bmd,bhd->bmh", b["c_cfv"].float(), b["h_cfv"].float()).masked_fill(~valid, 0.0)
                vf = valid.float()
                anyv = valid.any(-1)
                neg = Scf.masked_fill(~valid, -2.0)
                s_mx = torch.where(anyv, neg.max(-1).values, torch.zeros_like(Scf[..., 0]))
                t5 = neg.topk(min(5, neg.shape[-1]), -1).values
                t5v = (t5 > -1.5).float()
                s_t5 = (t5.clamp(min=-1.0) * t5v).sum(-1) / t5v.sum(-1).clamp(min=1.0)
                nv = vf.sum(-1)
                s_mean = Scf.sum(-1) / nv.clamp(min=1.0)
                k30 = min(30, Scf.shape[-1])
                s_m30 = Scf[..., :k30].sum(-1) / vf[..., :k30].sum(-1).clamp(min=1.0)
                n_hi = ((Scf > 0.5) & valid).float().sum(-1).log1p()
                frac = nv / h_mask.sum(1, keepdim=True).float().clamp(min=1.0)
                w = c_mask.float() * chas.float()
                nc_ = w.sum(1, keepdim=True).clamp(min=1.0)
                mu = (s_mx * w).sum(1, keepdim=True) / nc_
                sd = (((s_mx - mu) ** 2) * w).sum(1, keepdim=True).div(nc_).sqrt()
                zc = ((s_mx - mu) / (sd + 1e-3)).clamp(-5, 5) * w
                cff = torch.stack([s_mx, s_t5, s_mean, s_m30, n_hi, frac, zc, b["c_cfh"][..., 0].float(), b["c_cfh"][..., 1].float()], -1)
                self._cf_pair = (Scf, valid)
            num = torch.cat([num.float(), cff], -1)
        icont = self.item_fn(cn, b["c_cat"]) + self.cat(b["c_cat"])
''')

# 6. парный MLP: (cos CF, есть) для каждой пары
rep('''        csq = b["pair_seq"].float() if self.covis_seq else None
''', '''        csq = b["pair_seq"].float() if self.covis_seq else None
        cfp = self._cf_pair if self.cfv else None
''')
rep('''            csq = csq.gather(2, idx[..., None].expand(-1, -1, -1, 2)) if csq is not None else None
''', '''            csq = csq.gather(2, idx[..., None].expand(-1, -1, -1, 2)) if csq is not None else None
            cfp = (cfp[0].gather(-1, idx), cfp[1].gather(-1, idx)) if cfp is not None else None
''')
rep('''        if csq is not None:
            fs += [csq[..., 0] / 8.0, csq[..., 1] / 8.0]
''', '''        if csq is not None:
            fs += [csq[..., 0] / 8.0, csq[..., 1] / 8.0]
        if cfp is not None:
            fs += [cfp[0], cfp[1].float()]
''')

# 7. сборка модели, загрузка признаков, флаг
rep('''                  fut_in=(cfg.get("fut_in", False), cfg.get("fut_in_drop", 0.0)))
''', '''                  fut_in=(cfg.get("fut_in", False), cfg.get("fut_in_drop", 0.0)), cfv=cfg.get("cfv", False))
''')
rep('''    if cfg.get("covis", False):
        load_covis()
''', '''    if cfg.get("covis", False):
        load_covis()
    if cfg.get("cfv", False):
        load_cfv()
''')
rep('"aux_wcat", "wcat_tau", "aux_shuffle"]}', '"aux_wcat", "wcat_tau", "aux_shuffle", "cfv"]}')
rep('''    ap.add_argument("--covis", action="store_true",''', '''    ap.add_argument("--cfv", action="store_true", help="CF-векторы товаров (28_cfvec.py): CF-сходства кандидата с историей (22.11, H11)")
    ap.add_argument("--covis", action="store_true",''')

assert not [c for c in s if ord(c) < 32 and c != chr(10)]
with open(DST + ".tmp", "wb") as fh:
    fh.write(s.encode("utf-8"))
os.replace(DST + ".tmp", DST)
print("ok", DST)
