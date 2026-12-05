"""Задача A, проверка H1: «клики из истории как дополнительные обучающие ленты» (pseudo-feeds).
Мини-pair-сеть на CPU. Обучение: случайные ленты train (val2, дни 11-13), оценка: val.
Плечи: --n (число настоящих лент), --pw (вес псевдо-задачи, 0 = выкл), --neg own|batch|both, --tt (псевдо-задачи из историй val+test).
Псевдо-задача: якорь k = событие истории (et=1, src=1) — прошлый клик в ленте; позитив = h[k], контекст = h[k+1:] (только более старые события),
негативы = кандидаты своей ленты (без её позитивов) и/или позитивы других якорей батча. f1..f5 и эмбеддинг пользователя в псевдо-задаче обнулены.
Честность: строка использует только собственное прошлое пользователя; метки val не используются.
"""
import os, sys, ctypes, argparse, time, json
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=60000)
ap.add_argument("--pw", type=float, default=0.0)
ap.add_argument("--neg", default="both")
ap.add_argument("--tt", type=int, default=0)
ap.add_argument("--steps", type=int, default=3600)
ap.add_argument("--evals", type=int, default=6)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--k", type=int, default=2, help="якорей на ленту в шаге")
ap.add_argument("--name", default="")
ap.add_argument("--loss", default="ce", help="ce | lam (LambdaRank, веса |dNDCG|) | gce (обобщённая CE, q=0.5) | mix (ce + lam)")
args = ap.parse_args()
os.environ["OMP_NUM_THREADS"] = str(args.threads); os.environ["MKL_NUM_THREADS"] = str(args.threads)
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, r"D:/avitoTech/competition")
import numpy as np, pyarrow.parquet as pq, torch, torch.nn as nn, torch.nn.functional as F
from common import parts, L, ndcg_per_feed
torch.set_num_threads(args.threads)
OUT = r"D:/avitoTech/tmp/fable"; CACHE = OUT + "/cache"; os.makedirs(CACHE, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
H = 256

def load_split(root, split, files=None):
    fn = f"{CACHE}/{os.path.basename(root)}_{split}.npz"
    if os.path.exists(fn):
        z = np.load(fn); return {k: z[k] for k in z.files}
    fs = parts(root, split); fs = fs if files is None else fs[:files]
    d = {k: [] for k in ["feed", "ts", "uemb", "off", "cidx", "ccat", "f", "y", "pos", "hidx", "hcat", "het", "hsrc", "hlen"]}
    tot = 0
    for f in fs:
        t = pq.read_table(f); n = len(t); names = t.schema.names
        d["feed"].append(t["feed_id"].to_numpy()); d["ts"].append(t["timestamp"].to_numpy())
        d["uemb"].append(L(t["user_embedding"]).flat().reshape(n, 128).astype(np.int8))
        ci = L(t["item_id__embedding_idx"]); ln = ci.lens()
        d["off"].append(tot + np.r_[0, np.cumsum(ln)][:-1]); tot += ln.sum()
        d["cidx"].append(ci.flat().astype(np.int32)); d["ccat"].append(L(t["category_id"]).flat().astype(np.int16))
        d["f"].append(np.stack([L(t[f"f{j}"]).flat().astype(np.float32) for j in range(1, 6)], 1))
        d["y"].append(L(t["target"]).flat().astype(np.int8) if "target" in names else np.zeros(ln.sum(), np.int8))
        d["pos"].append(L(t["pos"]).flat().astype(np.int16) if "pos" in names else np.zeros(ln.sum(), np.int16))
        hi, hc, he, hs = (L(t[c]) for c in ["history__item_id__embedding_idx", "history__category_id", "history__event_type", "history__event_source"])
        hl = hi.lens(); A = {k: np.zeros((n, H), dt) for k, dt in [("hidx", np.int32), ("hcat", np.int16), ("het", np.int8), ("hsrc", np.int8)]}
        A["hidx"] -= 1
        for i in range(n):
            m = min(hl[i], H)
            A["hidx"][i, :m] = hi[i][:m]; A["hcat"][i, :m] = hc[i][:m]; A["het"][i, :m] = he[i][:m]; A["hsrc"][i, :m] = np.clip(hs[i][:m], 0, 7)
        for k in A: d[k].append(A[k])
        d["hlen"].append(np.minimum(hl, H).astype(np.int16))
    r = {k: np.concatenate(v) for k, v in d.items()}
    r["off"] = np.r_[r["off"], tot].astype(np.int64)
    np.savez(fn, **r); return r

def emb(root, split):
    d = root + f"/{split}/item_embeddings"; m = json.load(open(d + "/data.meta"))
    return np.fromfile(d + "/data.memmap", dtype=np.int8).reshape(m["shape"])

DATA = r"D:/avitoTech/competition/competition"
tr = load_split(r"D:/avitoTech/val2", "train"); va = load_split(DATA, "val")
splits = [tr, va]; roots = [(r"D:/avitoTech/val2", "train"), (DATA, "val")]
if args.tt:
    te = load_split(DATA, "test"); splits.append(te); roots.append((DATA, "test"))
E = [np.zeros((1, 128), np.int8)]; base = 1
for s, (r, sp) in zip(splits, roots):          # общая таблица эмбеддингов, строка 0 = «нет эмбеддинга»
    e = emb(r, sp); s["cidx"] = np.where(s["cidx"] >= 0, s["cidx"] + base, 0); s["hidx"] = np.where(s["hidx"] >= 0, s["hidx"] + base, 0)
    E.append(e); base += len(e)
E = torch.from_numpy(np.concatenate(E)); log("emb", tuple(E.shape))
for s in splits:
    s["ncat"] = max(int(s["ccat"].max()), int(s["hcat"].max())) + 1
NCAT = max(s["ncat"] for s in splits) + 1
rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
ntr = len(tr["feed"]); perm = np.random.default_rng(0).permutation(ntr)[:args.n]   # вложенные подвыборки

class Net(nn.Module):
    def __init__(s, d=64, ph=96):
        super().__init__()
        s.item = nn.Linear(128, d); s.cat = nn.Embedding(NCAT, d); s.et = nn.Embedding(12, 8); s.src = nn.Embedding(8, 8); s.slot = nn.Embedding(12, 8); s.rec = nn.Embedding(10, 8)
        s.pair = nn.Sequential(nn.Linear(3 * d + 2 + 32, ph), nn.ReLU(), nn.Linear(ph, d), nn.ReLU()); s.att = nn.Linear(d, 1)
        s.user = nn.Linear(128, d)
        s.c1 = nn.Sequential(nn.Linear(3 * d + 11, 128), nn.ReLU(), nn.Linear(128, d), nn.ReLU())
        s.c2 = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))
        s.bpos = nn.Embedding(41, 1); nn.init.zeros_(s.bpos.weight)
    def forward(s, b):
        ce = E[b["cidx"]].float() / 64; he = E[b["hidx"]].float() / 64            # [A,C,128], [A,H,128]
        cn = F.normalize(ce, dim=-1); hn = F.normalize(he, dim=-1)
        hm = b["hidx"] > 0                                                         # события с эмбеддингом
        cos = torch.bmm(cn, hn.transpose(1, 2)).masked_fill(~hm[:, None, :], -2.0)  # [A,C,H]
        tv, ti = cos.topk(8, dim=-1)                                               # 8 ближайших
        A, C = b["cidx"].shape
        li = torch.arange(4)[None, None, :].expand(A, C, 4)                        # 4 последних
        sel = torch.cat([ti, li], -1); sc = torch.cat([tv, cos.gather(-1, li)], -1)  # [A,C,12]
        ok = (sel < b["hlen"][:, None, None]) & (sc > -1.5)
        xc = s.item(ce) + s.cat(b["ccat"]); xh = s.item(he) + s.cat(b["hcat"])
        g = lambda t: t.gather(1, sel.reshape(A, -1)).reshape(A, C, 12)
        xhs = xh.gather(1, sel.reshape(A, -1, 1).expand(-1, -1, xh.shape[-1])).reshape(A, C, 12, -1)
        same = (g(b["hcat"]) == b["ccat"][:, :, None]).float()
        rec = torch.log2(sel.float() + 1).floor().long().clamp(max=9)
        slot = torch.arange(12)[None, None, :].expand(A, C, 12)
        xcx = xc[:, :, None, :].expand(-1, -1, 12, -1)
        p = s.pair(torch.cat([xcx, xhs, xcx * xhs, sc[..., None].clamp(min=-1), same[..., None], s.et(g(b["het"])), s.src(g(b["hsrc"])), s.slot(slot), s.rec(rec)], -1))
        a = s.att(p).squeeze(-1).masked_fill(~ok, -1e4).softmax(-1) * ok.any(-1, keepdim=True)
        pooled = (a[..., None] * p).sum(2)
        scm = sc.masked_fill(~ok, 0)
        un = F.normalize(b["uemb"].float(), dim=-1); xu = s.user(b["uemb"].float() / 64) * b["real"]
        ucos = torch.bmm(cn, un[:, :, None]).squeeze(-1) * b["real"]
        feats = torch.cat([b["f"] * b["real"][..., None], scm[..., :8].max(-1).values[..., None], scm[..., :8].mean(-1)[..., None], ucos[..., None],
                           torch.log(b["ncand"].float())[:, None, None].expand(A, C, 1) / 5, torch.log1p(b["hlen"].float())[:, None, None].expand(A, C, 1) / 5,
                           b["real"][..., None].expand(A, C, 1)], -1)
        h1 = s.c1(torch.cat([xc, pooled, xc * xu[:, None, :] if xu.dim() == 2 else xc, feats], -1))
        cm = b["cmask"].float()[..., None]
        ctx = (h1 * cm).sum(1, keepdim=True) / cm.sum(1, keepdim=True).clamp(min=1) * b["real"][..., None]   # контекст ленты только в настоящей задаче
        return s.c2(torch.cat([h1, ctx.expand(-1, C, -1)], -1)).squeeze(-1)

def real_batch(s, ids):
    off = s["off"]; ln = off[ids + 1] - off[ids]; C = int(ln.max()); A = len(ids)
    b = {k: np.zeros((A, C), dt) for k, dt in [("cidx", np.int64), ("ccat", np.int64), ("y", np.float32), ("pos", np.int64)]}
    b["f"] = np.zeros((A, C, 5), np.float32); b["cmask"] = np.zeros((A, C), bool)
    for j, i in enumerate(ids):
        sl = slice(off[i], off[i + 1]); m = ln[j]
        b["cidx"][j, :m] = s["cidx"][sl]; b["ccat"][j, :m] = s["ccat"][sl]; b["y"][j, :m] = s["y"][sl]; b["pos"][j, :m] = s["pos"][sl]; b["f"][j, :m] = s["f"][sl]; b["cmask"][j, :m] = True
    b.update(hidx=s["hidx"][ids].astype(np.int64), hcat=s["hcat"][ids].astype(np.int64), het=s["het"][ids].astype(np.int64), hsrc=s["hsrc"][ids].astype(np.int64),
             hlen=s["hlen"][ids].astype(np.int64), uemb=s["uemb"][ids], ncand=ln)
    b = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}
    b["real"] = torch.ones(A, 1)
    return b

def pseudo_batch(s, ids, K, neg, NO=24, NB=24):
    """Якоря: (лента, k); позитив h[k] в столбце 0."""
    rows = []
    for i in ids:
        hl = int(s["hlen"][i]); cand = np.flatnonzero((s["het"][i, :hl] == 1) & (s["hsrc"][i, :hl] == 1) & (s["hidx"][i, :hl] > 0))
        cand = cand[cand <= hl - 6]
        if len(cand): rows += [(i, k) for k in rng.choice(cand, size=min(K, len(cand)), replace=False)]
    A = len(rows)
    if A < 4: return None
    pidx = np.array([s["hidx"][i, k] for i, k in rows]); pcat = np.array([s["hcat"][i, k] for i, k in rows])
    no = NO if neg in ("own", "both") else 0; nb = min(NB, A - 1) if neg in ("batch", "both") else 0
    C = 1 + no + nb
    cidx = np.zeros((A, C), np.int64); ccat = np.zeros((A, C), np.int64); cmask = np.zeros((A, C), bool)
    hidx = np.zeros((A, H), np.int64); hcat = np.zeros((A, H), np.int64); het = np.zeros((A, H), np.int64); hsrc = np.zeros((A, H), np.int64); hlen = np.zeros(A, np.int64)
    for a, (i, k) in enumerate(rows):
        hl = int(s["hlen"][i]); m = hl - k - 1
        hidx[a, :m] = s["hidx"][i, k + 1:hl]; hcat[a, :m] = s["hcat"][i, k + 1:hl]; het[a, :m] = s["het"][i, k + 1:hl]; hsrc[a, :m] = s["hsrc"][i, k + 1:hl]; hlen[a] = m
        cidx[a, 0] = pidx[a]; ccat[a, 0] = pcat[a]; cmask[a, 0] = True
        if no:
            sl = np.arange(s["off"][i], s["off"][i + 1]); sl = sl[(s["y"][sl] == 0) & (s["cidx"][sl] > 0)]
            if len(sl):
                ch = rng.choice(sl, size=min(no, len(sl)), replace=False)
                cidx[a, 1:1 + len(ch)] = s["cidx"][ch]; ccat[a, 1:1 + len(ch)] = s["ccat"][ch]; cmask[a, 1:1 + len(ch)] = True
        if nb:
            oth = rng.choice(A, size=nb + 1, replace=False); oth = oth[pidx[oth] != pidx[a]][:nb]
            oth = oth[~np.isin(pidx[oth], s["hidx"][i, :hl])]          # не товар из собственной истории (в т.ч. «будущей»)
            cidx[a, 1 + no:1 + no + len(oth)] = pidx[oth]; ccat[a, 1 + no:1 + no + len(oth)] = pcat[oth]; cmask[a, 1 + no:1 + no + len(oth)] = True
    b = dict(cidx=cidx, ccat=ccat, cmask=cmask, hidx=hidx, hcat=hcat, het=het, hsrc=hsrc, hlen=hlen, f=np.zeros((A, C, 5), np.float32),
             uemb=np.zeros((A, 128), np.int8), ncand=np.full(A, 100))
    b = {k: torch.from_numpy(v) for k, v in b.items()}
    b["real"] = torch.zeros(A, 1)
    return b

def evaluate(model):
    model.eval(); n = len(va["feed"]); order = np.argsort(va["off"][1:] - va["off"][:-1]); sc = np.zeros(len(va["y"]), np.float32)
    with torch.no_grad():
        for st in range(0, n, 128):
            ids = order[st:st + 128]; b = real_batch(va, ids); o = model(b).numpy()
            for j, i in enumerate(ids):
                m = va["off"][i + 1] - va["off"][i]; sc[va["off"][i]:va["off"][i + 1]] = o[j, :m]
    model.train()
    feed = np.repeat(np.arange(n), np.diff(va["off"]))
    _, nd = ndcg_per_feed(feed, sc, va["y"])
    return nd, sc

model = Net(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps, pct_start=0.1)
B = 48; name = args.name or f"n{args.n}_pw{args.pw}_{args.neg}_tt{args.tt}_s{args.seed}" + ("" if args.loss == "ce" else "_" + args.loss)
day = (va["ts"] + 3 * 3600) // 86400 - 20702
lens = (tr["off"][1:] - tr["off"][:-1])[perm]
def epoch_batches():
    o = perm[np.argsort(lens + rng.random(len(perm)) * 20)]; ch = [o[i:i + B] for i in range(0, len(o), B)]; rng.shuffle(ch); return ch
log(name, "feeds", len(perm), "steps", args.steps)
step = 0; best = (0, None); ev = args.steps // args.evals; lr_, lp_ = [], []; res = {}
tt_ids = None
while step < args.steps:
    for ids in epoch_batches():
        b = real_batch(tr, ids); o = model(b) + model.bpos((b["pos"].clamp(max=199) // 5)).squeeze(-1)
        o = o.masked_fill(~b["cmask"], -1e4); y = b["y"]; has = y.sum(1) > 0
        ce = -((F.log_softmax(o, -1) * y).sum(1) / y.sum(1).clamp(min=1))[has].mean(); lr_.append(ce.item())
        if args.loss == "ce": loss = ce
        elif args.loss == "gce":
            p = F.softmax(o, -1); loss = (((1 - p.clamp(min=1e-8) ** 0.5) / 0.5 * y).sum(1) / y.sum(1).clamp(min=1))[has].mean()
        else:
            with torch.no_grad():
                rk = o.argsort(-1, descending=True).argsort(-1).float(); disc = 1 / torch.log2(rk + 2)
                npos = y.sum(1).clamp(min=1); idcg = torch.cumsum(1 / torch.log2(torch.arange(o.shape[1]).float() + 2), 0)[(npos - 1).long()]
                w = (disc[:, :, None] - disc[:, None, :]).abs() / idcg[:, None, None]
                w = w * y[:, :, None] * ((1 - y) * b["cmask"].float())[:, None, :]          # i позитив, j негатив
            lam = (w * F.softplus(-(o[:, :, None] - o[:, None, :]))).sum((1, 2))[has].mean()
            loss = lam * 20 if args.loss == "lam" else ce + lam * 10
        if args.pw > 0:
            src_s, pid = tr, ids
            if args.tt and step % 2 == 1:      # через шаг — истории val/test (без меток)
                src_s = splits[1 + (step // 2) % (len(splits) - 1)]; pid = rng.integers(0, len(src_s["feed"]), size=B)
            pb = pseudo_batch(src_s, pid, args.k, args.neg)
            if pb is not None:
                po = model(pb).masked_fill(~pb["cmask"], -1e4); pl = -F.log_softmax(po, -1)[:, 0].mean(); lp_.append(pl.item())
                loss = loss + args.pw * pl
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
        if step % ev == 0 or step == args.steps:
            nd, sc = evaluate(model); v = nd.mean()
            log(f"step {step} loss {np.mean(lr_[-ev:]):.4f} pseudo {np.mean(lp_[-ev:]) if lp_ else 0:.4f} val {v:.5f} d16 {nd[day == 16].mean():.5f} d18 {nd[day == 18].mean():.5f}")
            res[step] = nd.astype(np.float32)
            if v > best[0]: best = (v, step)
        if step >= args.steps: break
np.savez(f"{OUT}/res_{name}.npz", final=res[args.steps], best=res[best[1]], day=day, sc=sc)
log("DONE", name, "final %.5f best %.5f @%d" % (res[args.steps].mean(), best[0], best[1]))
