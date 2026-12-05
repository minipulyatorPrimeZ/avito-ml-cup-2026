"""25.11: архитектура в стиле hivaze, свой код (п. 5.3): --arch hz (поиск 16 похожих событий как в TabR, внимание с гейтом и cos-приором,
FFN 2d, токены с LayerNorm) и --xcols (доп. столбцы в ленте + линейный обход в скор). Пишет копию D:\\avitoTech\\tmp\\nn_rank_hz.py."""
import os

P = r"D:\avitoTech\competition\nn_rank.py"
OUT = r"D:\avitoTech\tmp\nn_rank_hz.py"
s = open(P, "rb").read().decode("utf-8")
assert "class HzAttn" not in s


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# ---------- новые модули (перед class Ranker) ----------
MOD = '''
NXC = 41   # --xcols: число доп. столбцов (hz_xcols)


def hz_xcols(b, S, sim, c_mask, h_mask, n_c, n_h):
    """--xcols (25.11): z-score f1..f5 и 6 явных сходств в ленте (11), перцентиль f в ленте (5), max cos кандидата по каждому из 10 типов
    событий (10), log-счёт и доля событий категории кандидата в истории (2), log-счёт по типам (10), давность последнего события той же
    категории и флаг (2), доля категории в ленте (1). Всё без градиента (входы — сырые эмбеддинги и признаки)."""
    with torch.no_grad(), torch.autocast(device_type=S.device.type, enabled=False):
        S = S.float()
        B, M, H = S.shape
        w = c_mask[..., None].float()
        f = b["c_f"].float()
        raw = torch.cat([f, sim.float()], -1)
        nc3 = n_c[..., None]
        mu = (raw * w).sum(1, keepdim=True) / nc3
        sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(nc3).sqrt()
        z = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
        vm = c_mask[:, None, :, None].float()
        gt = (f[:, :, None, :] > f[:, None, :, :]).float()
        eq = (f[:, :, None, :] == f[:, None, :, :]).float()
        pct = (((gt + 0.5 * eq) * vm).sum(2) - 0.5) / (nc3 - 1).clamp(min=1.0) * w
        hm = h_mask[:, None, :]
        et = b["h_et"]
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]) & hm
        mx, bt = [], []
        for t in range(1, 11):
            mt = (et == t)[:, None, :] & hm
            v = S.masked_fill(~mt, -2.0).max(-1).values
            mx.append(torch.where(mt.any(-1), v, torch.full_like(v, -1.0)))
            bt.append((same & mt).sum(-1).float().log1p())
        cnt = same.sum(-1).float()
        share = cnt / n_h.clamp(min=1.0)
        has = same.any(-1)
        first = torch.where(has, same.float().argmax(-1).float(), torch.full_like(cnt, 256.0))
        rec = first.log1p() / math.log(257.0)
        samef = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :]
        share_f = samef.sum(-1).float() / n_c
        out = torch.cat([z, pct, torch.stack(mx, -1), torch.stack([cnt.log1p(), share], -1), torch.stack(bt, -1),
                         torch.stack([rec, has.float(), share_f], -1)], -1)
        return out * w


class HzAttn(nn.Module):
    """Многоголовое внимание (25.11, arch hz): Q, K, V — отдельные матрицы; аддитивное смещение логитов по головам (cos-приор);
    выход каждой головы умножается на sigmoid(W·запрос) (гейт) до выходной проекции."""

    def __init__(self, d, heads, dropout, gate=True):
        super().__init__()
        self.h, self.dh, self.drop = heads, d // heads, dropout
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.g = nn.Linear(d, d) if gate else None

    def forward(self, xq, xkv, valid, bias=None):
        B, M, d = xq.shape
        N = xkv.shape[1]
        q = self.q(xq).view(B, M, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        m = torch.zeros(B, 1, 1, N, device=xq.device).masked_fill(~valid[:, None, None, :], -1e4)
        if bias is not None:
            m = m + bias
        else:
            m = m.expand(B, self.h, M, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m.to(q.dtype), dropout_p=self.drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, M, d)
        if self.g is not None:
            out = out * torch.sigmoid(self.g(xq))
        return self.o(out)


class HzLayer(nn.Module):
    """Слой pre-norm: внимание (к себе или к памяти) + FFN ширины ffn·d, GELU."""

    def __init__(self, d, heads, dropout, ffn=2, gate=True):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = HzAttn(d, heads, dropout, gate)
        self.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.dr = nn.Dropout(dropout)

    def forward(self, x, mem, valid, bias=None):
        h = self.n1(x)
        x = x + self.dr(self.att(h, h if mem is None else mem, valid, bias))
        return x + self.dr(self.ff(self.n2(x)))


class HzRetrieval(nn.Module):
    """Поиск в духе TabR (25.11): для кандидата k событий истории с max cos (связанные covis — первыми, если есть pair_cv);
    вес = softmax(−‖k_c − k_h‖² + a·cos + β[тип события], обучаемый «сток»), k = Linear(128→64) от сырых эмбеддингов;
    значение = LN(E_тип + E_источник + E_давность[⌊log2(1+j)⌋] + MLP(k_c − k_h)); выход — Linear(d, d) с нулевой инициализацией."""

    def __init__(self, d, k=16, kd=64):
        super().__init__()
        self.kn = k
        self.key = nn.Linear(128, kd, bias=False)
        self.a = nn.Parameter(torch.tensor(4.0))
        self.beta = nn.Embedding(32, 1)
        nn.init.zeros_(self.beta.weight)
        self.sink = nn.Parameter(torch.zeros(()))
        self.et, self.src, self.recb = nn.Embedding(32, d), nn.Embedding(32, d), nn.Embedding(10, d)
        self.diff = nn.Sequential(nn.Linear(kd, 128), nn.ReLU(), nn.Linear(128, d))
        self.vn = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cn, hn, S, h_mask, het, hsrc, prio=None):
        B, M, H = S.shape
        k = min(self.kn, H)
        with torch.no_grad():
            ks = S.float().masked_fill(~h_mask[:, None, :], -3.0)
            if prio is not None:
                ks = ks + prio
            idx = ks.topk(k, -1).indices                                       # [B, M, k]
        bi = torch.arange(B, device=S.device)[:, None, None]
        ok = h_mask[bi, idx]
        et_s, src_s = het[bi, idx], hsrc[bi, idx]
        with torch.autocast(device_type=S.device.type, enabled=False):
            kc = self.key(cn.float())
            kh = self.key(hn.float())
            dl = kc[:, :, None, :] - kh[bi, idx]                              # [B, M, k, kd]
            lg = -(dl ** 2).sum(-1) + self.a * S.float().gather(-1, idx) + self.beta(et_s)[..., 0]
            lg = torch.cat([lg.masked_fill(~ok, -1e4), self.sink.expand(B, M, 1)], -1)
            wt = torch.softmax(lg, -1)[..., :k]
        rb = torch.log2(1.0 + idx.float()).floor().long().clamp(max=9)
        val = self.vn(self.et(et_s) + self.src(src_s) + self.recb(rb) + self.diff(dl))
        z = (wt[..., None].to(val.dtype) * val).sum(2)
        return self.out(z)

'''
ANC = "\n# =============================================================================== model\nclass Ranker(nn.Module):"
rep(ANC, "\n" + MOD + ANC)

# ---------- конструктор ----------
rep("fut_in=(False, 0.0), cfv=False):\n        super().__init__()",
    "fut_in=(False, 0.0), cfv=False, xcols=False, hz=None):\n        super().__init__()\n"
    "        self.xcols = bool(xcols)   # --xcols (25.11): доп. столбцы в ленте (hz_xcols) + линейный обход в скор\n"
    "        self._num = None")
rep("        nx += 4 if self.fut_in else 0\n",
    "        nx += 4 if self.fut_in else 0\n        nx += NXC if self.xcols else 0\n")
rep("        self.head = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))\n",
    "        self.head = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))\n"
    "        if self.xcols:   # линейный обход: скор += Linear(все числовые столбцы), старт с нуля\n"
    "            self.lin_by = nn.Linear(len(FEATS) + 1 + NSIM + 2 + nx, 1)\n"
    "            nn.init.zeros_(self.lin_by.weight)\n"
    "            nn.init.zeros_(self.lin_by.bias)\n"
    "        if arch == \"hz\":   # 25.11: трансформер в стиле hivaze (свой код)\n"
    "            hz = dict(hz or {})\n"
    "            ffn, nb, rk, gate = hz.get(\"ffn\", 2), hz.get(\"blocks\", 2), hz.get(\"ret\", 16), hz.get(\"gate\", True)\n"
    "            self.hz_hn, self.hz_cn, self.hz_mn = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)\n"
    "            self.hz_eu = nn.Linear(128, d)                                  # e_кандидата ⊙ e_пользователя\n"
    "            self.hz_enc = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate) for _ in range(hist_layers)])\n"
    "            self.hz_ret = HzRetrieval(d, rk) if rk > 0 else None\n"
    "            self.hz_cross = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate) for _ in range(nb)])\n"
    "            self.hz_self = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate) for _ in range(nb)])\n"
    "            self.hz_prior = nn.Parameter(torch.linspace(0.0, 8.0, heads))   # cos-приор логитов cross-attention, своя сила у головы\n"
    "            del self.dec, self.hist_enc\n")

# ---------- forward: доп. столбцы ----------
rep("        icont = self.item_fn(cn, b[\"c_cat\"]) + self.cat(b[\"c_cat\"])\n        rec = torch.arange(H, device=hn.device).clamp(max=256)[None, :]\n",
    "        S_hz = None\n"
    "        if self.xcols or self.arch == \"hz\":\n"
    "            with torch.autocast(device_type=cn.device.type, enabled=False):\n"
    "                S_hz = torch.einsum(\"bmd,bhd->bmh\", cn.float(), hn.float())\n"
    "        if self.xcols:\n"
    "            num = torch.cat([num.float(), hz_xcols(b, S_hz, sim, c_mask, h_mask, n_c, h_mask.sum(1, keepdim=True).float())], -1)\n"
    "            self._num = num\n"
    "        icont = self.item_fn(cn, b[\"c_cat\"]) + self.cat(b[\"c_cat\"])\n        rec = torch.arange(H, device=hn.device).clamp(max=256)[None, :]\n")

# ---------- forward: ветка hz ----------
rep("        elif self.arch == \"hybrid\":\n            self.nxt_loss = None\n",
    "        elif self.arch == \"hz\":\n"
    "            self.nxt_loss = None\n"
    "            utok = (self.user(un) + self.user_type)[:, None, :]\n"
    "            mem = torch.cat([utok, self.hz_hn(hist)], 1)\n"
    "            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)\n"
    "            for L in self.hz_enc:\n"
    "                mem = L(mem, None, mmask)\n"
    "            mem = self.hz_mn(mem)\n"
    "            x = self.hz_cn(cand + self.hz_eu(cn * un[:, None, :]))\n"
    "            if self.hz_ret is not None:\n"
    "                prio = (b[\"pair_cv\"] > 0).float() if (self.pair_cv and \"pair_cv\" in b) else None\n"
    "                x = x + self.hz_ret(cn, hn, S_hz, h_mask, b[\"h_et\"], b[\"h_src\"], prio)\n"
    "            with torch.autocast(device_type=cn.device.type, enabled=False):\n"
    "                su = (cn.float() * un.float()[:, None, :]).sum(-1, keepdim=True)\n"
    "                bias = self.hz_prior.float()[None, :, None, None] * torch.cat([su, S_hz], -1)[:, None]   # [B, h, M, 1+H]\n"
    "            for Lc, Ls in zip(self.hz_cross, self.hz_self):\n"
    "                x = Lc(x, mem, mmask, bias)\n"
    "                x = Ls(x, None, c_mask)\n"
    "        elif self.arch == \"hybrid\":\n            self.nxt_loss = None\n")

# ---------- голова: линейный обход ----------
rep("            rel = self.head(z).squeeze(-1)\n",
    "            rel = self.head(z).squeeze(-1)\n"
    "            if self.xcols:\n"
    "                rel = rel + self.lin_by(self._num.float()).squeeze(-1)\n")

# ---------- build_model, конфиг, флаги ----------
rep("fut_in=(cfg.get(\"fut_in\", False), cfg.get(\"fut_in_drop\", 0.0)), cfv=cfg.get(\"cfv\", False))",
    "fut_in=(cfg.get(\"fut_in\", False), cfg.get(\"fut_in_drop\", 0.0)), cfv=cfg.get(\"cfv\", False),\n"
    "                  xcols=cfg.get(\"xcols\", False), hz=dict(ffn=cfg.get(\"hz_ffn\", 2), blocks=cfg.get(\"hz_blocks\", 2), ret=cfg.get(\"hz_ret\", 16), gate=not cfg.get(\"hz_nogate\", False)))")
rep("\"cfv\", \"opt\", \"sched\", \"cooldown\", \"muon_mom\"]}",
    "\"cfv\", \"opt\", \"sched\", \"cooldown\", \"muon_mom\", \"xcols\", \"hz_ret\", \"hz_blocks\", \"hz_ffn\", \"hz_nogate\"]}")
rep("choices=[\"trans\", \"pair\", \"hybrid\"], help=\"trans — трансформер; pair — парные взаимодействия кандидат x событие\")",
    "choices=[\"trans\", \"pair\", \"hybrid\", \"hz\"], help=\"trans — трансформер; pair — парные взаимодействия кандидат x событие; hz — трансформер в стиле hivaze (25.11)\")")
rep("    ap.add_argument(\"--muon-mom\"",
    "    ap.add_argument(\"--xcols\", action=\"store_true\", help=\"доп. столбцы в ленте (z / перцентиль f, max cos по типам событий, счёт категории по типам, давность) + линейный обход (25.11)\")\n"
    "    ap.add_argument(\"--hz-ret\", type=int, default=16, help=\"arch hz: число событий в поиске TabR (0 — без поиска)\")\n"
    "    ap.add_argument(\"--hz-blocks\", type=int, default=2, help=\"arch hz: пар блоков (cross-attention + self-attention кандидатов)\")\n"
    "    ap.add_argument(\"--hz-ffn\", type=int, default=2, help=\"arch hz: ширина FFN / d\")\n"
    "    ap.add_argument(\"--hz-nogate\", action=\"store_true\", help=\"arch hz: без гейта внимания\")\n"
    "    ap.add_argument(\"--muon-mom\"")

assert not [c for c in s if ord(c) < 32 and c not in "\n\r\t"]
open(OUT + ".tmp", "wb").write(s.encode("utf-8"))
os.replace(OUT + ".tmp", OUT)
print("written", OUT)
