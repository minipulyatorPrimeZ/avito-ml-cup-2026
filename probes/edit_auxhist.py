import os
import shutil

p = r"D:\avitoTech\competition\nn_rank.py"
shutil.copy(p, r"D:\avitoTech\tmp\nn_rank_before_auxhist.py")
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a[:70], t.count(a))
    t = t.replace(a, b)


# ---- 1. функция построения псевдо-лент (перед классом модели)
rep('''# =============================================================================== model
class Ranker(nn.Module):''', '''def make_pseudo(tb, n_own=24, n_oth=24):
    """--aux-hist (Fable, отчёт A, H1): псевдо-ленты из кликов истории. Якорь k — событие истории (event_type 1, source 1:
    клик из ленты, то же целевое действие) с >= 5 более старыми событиями. Позитив — товар h[k]; история — события старше k
    (сдвинуты к началу; события того же товара, что позитив, убраны — как фильтр платформы); негативы — некликнутые кандидаты
    своей ленты и позитивы других якорей батча, которых нет во всей истории пользователя. f1..f5, istat, covis, эмбеддинг
    пользователя — нули, флаг is_pseudo = 1. Позитив — столбец 0. Только для обучения."""
    hm, het, hsrc = tb["h_mask"], tb["h_et"], tb["h_src"]
    B, H = hm.shape
    if H < 7:
        return None
    dev = hm.device
    older = hm.flip(1).long().cumsum(1).flip(1) - hm.long()          # число валидных событий старше позиции (новые первыми)
    ok = hm & (het == 1) & (hsrc == 1) & (older >= 5)
    rows = ok.any(1).nonzero().squeeze(1)
    A = rows.numel()
    if A < 4:
        return None
    ar = torch.arange(A, device=dev)
    k = torch.rand(A, H, device=dev).masked_fill(~ok[rows], -1.0).argmax(1)
    he = tb["h_emb"][rows]
    pe = he[ar, k]
    pc = tb["h_cat"][rows, k]
    src = k[:, None] + 1 + torch.arange(H, device=dev)[None, :]
    srcc = src.clamp(max=H - 1)
    hmr = hm[rows]
    hmp = hmr.gather(1, srcc) & (src < H)
    hep = he.gather(1, srcc[..., None].expand(-1, -1, he.shape[-1]))
    with torch.autocast(device_type=dev.type, enabled=False):
        pn = F.normalize(pe.float(), dim=-1)
        hmp = hmp & ~(torch.einsum("ad,ahd->ah", pn, F.normalize(hep.float(), dim=-1)) > 0.99999)
    out = {"h_mask": hmp, "h_emb": hep, "is_pseudo": torch.ones(A, device=dev)}
    for key in ("h_cat", "h_et", "h_src", "h_idv"):
        if key in tb:
            out[key] = tb[key][rows].gather(1, srcc)
    if "h_f" in tb:
        hf = tb["h_f"][rows]
        out["h_f"] = hf.gather(1, srcc[..., None].expand(-1, -1, hf.shape[-1]))
    cm = tb["c_mask"][rows]
    M = cm.shape[1]
    no = min(n_own, M)
    sv, si = torch.rand(A, M, device=dev).masked_fill(~(cm & (tb["target"][rows] < 0.5)), -1.0).topk(no, 1)
    own_ok = sv > -0.5
    own_e = tb["c_emb"][rows].gather(1, si[..., None].expand(-1, -1, tb["c_emb"].shape[-1]))
    own_c = tb["c_cat"][rows].gather(1, si)
    nb = min(n_oth, A - 1)
    perm = torch.randperm(A, device=dev)
    inv = torch.empty_like(perm)
    inv[perm] = ar
    oi = perm[(inv[:, None] + 1 + torch.arange(nb, device=dev)[None, :]) % A]
    oth_e, oth_c = pe[oi], pc[oi]
    with torch.autocast(device_type=dev.type, enabled=False):
        on = F.normalize(oth_e.float(), dim=-1)
        inh = (torch.einsum("abd,ahd->abh", on, F.normalize(he.float(), dim=-1)) > 0.99999) & hmr[:, None, :]
        oth_ok = ~inh.any(-1)
    out["c_emb"] = torch.cat([pe[:, None], own_e, oth_e], 1)
    out["c_cat"] = torch.cat([pc[:, None], own_c, oth_c], 1)
    out["c_mask"] = torch.cat([torch.ones(A, 1, dtype=torch.bool, device=dev), own_ok, oth_ok], 1)
    C = out["c_mask"].shape[1]
    for key, v in tb.items():
        if key.startswith("c_") and key not in out and torch.is_tensor(v) and v.dim() >= 2:
            out[key] = torch.zeros((A, C) + tuple(v.shape[2:]), dtype=v.dtype, device=dev)
    if "pair_cv" in tb:
        out["pair_cv"] = torch.zeros((A, C, H), dtype=tb["pair_cv"].dtype, device=dev)
    out["user"] = torch.zeros_like(tb["user"][rows])
    return out


# =============================================================================== model
class Ranker(nn.Module):''')
# ---- 2. модель: флаг is_pseudo во входе кандидата
rep('''pair_jit=False, pair_w=1, fut=False, past=False):
        super().__init__()''', '''pair_jit=False, pair_w=1, fut=False, past=False, aux_hist=False):
        super().__init__()
        self.aux_hist = aux_hist''')
rep('''        nx += (NPAST + 2) if past else 0
''', '''        nx += (NPAST + 2) if past else 0
        nx += 1 if aux_hist else 0
''')
rep('''        cand = self.item(cn) + self.cat(b["c_cat"]) + self.cnum(num)''', '''        if self.aux_hist:     # флаг псевдо-ленты (--aux-hist); у настоящих лент 0
            pf = b["is_pseudo"] if "is_pseudo" in b else torch.zeros(B, device=cn.device)
            num = torch.cat([num, pf.to(num.dtype)[:, None, None].expand(B, M, 1)], -1)
        cand = self.item(cn) + self.cat(b["c_cat"]) + self.cnum(num)''')
# ---- 3. pair: в псевдо-ленте кандидаты не видят друг друга (иначе ярлык «позитив — центр подобранных после него»)
rep('''            x = fout(torch.cat([cin, u.to(cin.dtype), zs.to(cin.dtype), cnt.to(cin.dtype)], -1))
            return fctx(x, src_key_padding_mask=~c_mask)''', '''            x = fout(torch.cat([cin, u.to(cin.dtype), zs.to(cin.dtype), cnt.to(cin.dtype)], -1))
            if "is_pseudo" in b:
                diag = ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
                return fctx(x, src_mask=diag)
            return fctx(x, src_key_padding_mask=~c_mask)''')
rep('''cfg.get("aux_fut", 0) > 0, cfg.get("past", False))''', '''cfg.get("aux_fut", 0) > 0, cfg.get("past", False), cfg.get("aux_hist", 0) > 0)''')
rep('''"past", "fp32_sim", "feed_eq"]}''', '''"past", "fp32_sim", "feed_eq", "aux_hist", "hist_own", "hist_oth"]}''')
# ---- 4. цикл обучения
rep('''            clip = 1.0
            if args.feed_eq > 0:''', '''            if args.aux_hist > 0:
                pb = make_pseudo(tb, args.hist_own, args.hist_oth)
                if pb is not None:
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                        prel = model(pb)
                    lh = -F.log_softmax(prel.float().masked_fill(~pb["c_mask"], -1e4), 1)[:, 0].mean()
                    loss = loss + args.aux_hist * lh
                    run_h = run_h + lh.detach()
                    run_hn += 1
            clip = 1.0
            if args.feed_eq > 0:''')
rep('''    run_loss, run_n, t_last, t_ckpt = 0.0, 0, time.time(), time.time()''', '''    run_loss, run_n, t_last, t_ckpt = 0.0, 0, time.time(), time.time()
    run_h, run_hn = 0.0, 0''')
rep('''                    f"{run_n / max(time.time() - t_last, 1e-9):.1f} it/s")
                run_loss, run_n, t_last = 0.0, 0, time.time()''', '''                    f"{run_n / max(time.time() - t_last, 1e-9):.1f} it/s"
                    + (f" | псевдо {float(run_h) / max(run_hn, 1):.3f}" if args.aux_hist > 0 else ""))
                run_loss, run_n, t_last = 0.0, 0, time.time()
                run_h, run_hn = 0.0, 0''')
rep('''    ap.add_argument("--fp32-sim", action="store_true",''', '''    ap.add_argument("--aux-hist", type=float, default=0.0,
                    help="вес псевдо-лент из кликов истории (make_pseudo; только --arch pair); 0 = выкл")
    ap.add_argument("--hist-own", type=int, default=24, help="--aux-hist: некликнутых кандидатов своей ленты в псевдо-ленте")
    ap.add_argument("--hist-oth", type=int, default=24, help="--aux-hist: позитивов других якорей батча в псевдо-ленте")
    ap.add_argument("--fp32-sim", action="store_true",''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
