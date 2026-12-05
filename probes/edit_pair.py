import os

p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if 'def load_dw():\r\n' in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a, t.count(a))
    t = t.replace(a, b)


# 1) конструктор
rep('covis=False, act="relu", hist_norm=False):\n', 'covis=False, act="relu", hist_norm=False, arch="trans"):\n')
rep('''        self.norm = nn.LayerNorm(d)
''', '''        self.norm = nn.LayerNorm(d)
        self.arch = arch
        if arch == "pair":   # вторая архитектура: явные парные взаимодействия кандидат x событие истории (target attention), без трансформера по истории
            p, q = 48, 32
            self.pair_c = nn.Linear(d, p)
            self.pair_h = nn.Linear(d, p)
            self.pair_g = nn.Sequential(nn.Linear(p + 4, 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 1 + q))
            self.pair_user = nn.Linear(128, d)
            self.pair_out = nn.Sequential(nn.Linear(d + d + 2 * q + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            ctx = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
            self.pair_ctx = nn.TransformerEncoder(ctx, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
''')
# 2) forward
rep('''        utok = (self.user(un) + self.user_type)[:, None, :]
        mem = torch.cat([utok, hist], 1)
        mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)
        mem = self.hist_enc(mem, src_key_padding_mask=~mmask)
        self.nxt_loss = self._next_event_loss(hn, b, utok) if (self.nxt and self.training and H > 1) else None
        x = self.dec(cand, mem, tgt_key_padding_mask=~c_mask, memory_key_padding_mask=~mmask)
''', '''        if self.arch == "pair":
            self.nxt_loss = None
            x = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask)
        else:
            utok = (self.user(un) + self.user_type)[:, None, :]
            mem = torch.cat([utok, hist], 1)
            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)
            mem = self.hist_enc(mem, src_key_padding_mask=~mmask)
            self.nxt_loss = self._next_event_loss(hn, b, utok) if (self.nxt and self.training and H > 1) else None
            x = self.dec(cand, mem, tgt_key_padding_mask=~c_mask, memory_key_padding_mask=~mmask)
''')
rep('''    def forward(self, b, both=False):
''', '''    def _pair_forward(self, b, cn, hn, un, cand, hist, c_mask, h_mask):
        """Для каждой пары (кандидат, событие) MLP считает вес внимания и вектор; пулинг по истории — внимание двух температур и счётчик совпадений."""
        S = torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        ext = torch.stack([S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same], -1).to(cand.dtype)
        cp = self.pair_c(cand)[:, :, None, :]
        hp = self.pair_h(hist)[:, None, :, :]
        out = self.pair_g(torch.cat([cp * hp, ext], -1))
        a = out[..., 0].float()
        v = out[..., 1:].float()
        hm = h_mask[:, None, :]
        al = a.masked_fill(~hm, -1e4)
        z1 = (torch.softmax(al, -1)[..., None] * v).sum(2)
        z2 = (torch.softmax(al.masked_fill(~hm, -1e4) * 3.0, -1)[..., None] * v).sum(2)
        cnt = (torch.sigmoid(a) * hm.float()).sum(-1, keepdim=True).log1p()
        M = cand.shape[1]
        u = self.pair_user(un)[:, None, :].expand(-1, M, -1)
        x = self.pair_out(torch.cat([cand, u.to(cand.dtype), z1.to(cand.dtype), z2.to(cand.dtype), cnt.to(cand.dtype)], -1))
        return self.pair_ctx(x, src_key_padding_mask=~c_mask)

    def forward(self, b, both=False):
''')
# 3) сборка, конфиг, аргумент
rep('cfg.get("act", "relu"), cfg.get("hist_norm", False))', 'cfg.get("act", "relu"), cfg.get("hist_norm", False), cfg.get("arch", "trans"))')
rep('"rnd_w", "exposed"]}', '"rnd_w", "exposed", "arch"]}')
rep('    ap.add_argument("--hist-norm", action="store_true",', '    ap.add_argument("--arch", default="trans", choices=["trans", "pair"], help="trans — трансформер; pair — парные взаимодействия кандидат x событие")\n    ap.add_argument("--hist-norm", action="store_true",')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
