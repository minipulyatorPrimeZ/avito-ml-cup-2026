"""Настоящая кривая просмотра: подгонка b(pos) по корзинам на случайных лентах (q > 0.9) при фиксированном rel сети (смещение),
listwise-правдоподобие softmax(rel + b(pos)). Сравнение с выученной в сети b(pos) (обучена на всех лентах, в основном ранкера)."""
import sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
DATA = r"D:\avitoTech\competition\competition"
F = Path(r"D:\avitoTech\feats\train")
names = {p.name for p in F.glob("*.parquet")}
files = [p for p in parts(DATA, "train") if p.name in names]
t = pa.concat_tables([pq.read_table(p, columns=["feed_id", "item_id", "pos", "target"]) for p in files])
fe = np.repeat(t.column("feed_id").to_numpy(), t.column("item_id").combine_chunks().value_lengths().to_numpy())
it = t.column("item_id").combine_chunks().values.to_numpy()
pos = np.clip(t.column("pos").combine_chunks().values.to_numpy().astype(np.int64), 0, 300)
y = t.column("target").combine_chunks().values.to_numpy().astype(np.float64)
k = fe.astype(np.int64) * (1 << 31) + it
o = np.argsort(k); k, fe, pos, y = k[o], fe[o], pos[o], y[o]
oe = np.lexsort((-pos, fe))
re_ = np.empty(len(fe), np.int64)
fs = fe[oe]
st2 = np.r_[0, np.flatnonzero(fs[1:] != fs[:-1]) + 1]
re_[oe] = np.arange(len(fe)) - np.repeat(st2, np.diff(np.r_[st2, len(fe)]))
z = np.load(r"D:\avitoTech\feats\rnd.npz")
st = np.r_[0, np.flatnonzero(fe[1:] != fe[:-1]) + 1]
ln = np.diff(np.r_[st, len(fe)])
q = z["q"][np.searchsorted(z["feed_id"], fe[st])]
edges = np.array([0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 180, 301])
eedges = np.array([0, 1, 2, 3, 5, 8, 12, 20, 40, 100000])
for r in ("nn_pair12_e12",):
    p = pa.concat_tables([pq.read_table(x, columns=["feed_id", "item_id", "score"]) for x in sorted((Path("runs") / r / "oof_train").glob("*.parquet"))])
    kk = p.column("feed_id").to_numpy().astype(np.int64) * (1 << 31) + p.column("item_id").to_numpy()
    oo = np.argsort(kk); assert (kk[oo] == k).all()
    s = p.column("score").to_numpy().astype(np.float64)[oo]
    bl = torch.load(Path("runs") / r / "model.pt", map_location="cpu", weights_only=False)["state_dict"]["pos_bias.weight"].numpy().ravel()
    for nm, qm in (("случайные q>0.9", q > 0.9), ("ранкер q<0.05", q < 0.05)):
        fsel = np.flatnonzero(qm)
        rows = np.concatenate([np.arange(st[f], st[f] + ln[f]) for f in fsel])
        g = np.repeat(np.arange(len(fsel)), ln[fsel])
        S, P, Y = torch.tensor(s[rows]), torch.tensor(np.digitize(pos[rows], edges) - 1), torch.tensor(y[rows])
        RE = torch.tensor(np.digitize(re_[rows], eedges) - 1)
        G = torch.tensor(g)
        has = torch.zeros(len(fsel), dtype=torch.float64).index_add_(0, G, Y) > 0
        b = torch.zeros(len(edges) - 1, dtype=torch.float64, requires_grad=True)
        be = torch.zeros(len(eedges) - 1, dtype=torch.float64, requires_grad=True)
        use_end = [False]
        opt = torch.optim.LBFGS([b, be], max_iter=200, line_search_fn="strong_wolfe")
        def nll():
            opt.zero_grad()
            l = S + b[P] - b[0] + ((be[RE] - be[-1]) if use_end[0] else 0)
            mx = torch.zeros(len(fsel), dtype=torch.float64).index_reduce_(0, G, l, "amax", include_self=False)
            e = torch.exp(l - mx[G])
            lse = torch.log(torch.zeros(len(fsel), dtype=torch.float64).index_add_(0, G, e)) + mx
            kpos = torch.zeros(len(fsel), dtype=torch.float64).index_add_(0, G, Y)
            ll = torch.zeros(len(fsel), dtype=torch.float64).index_add_(0, G, Y * l) - kpos * lse
            loss = -(ll[has] / kpos[has]).mean()
            loss.backward()
            return loss
        l0 = float(nll()); opt.step(nll); l1 = float(nll())
        bb = (b - b[0]).detach().numpy()
        use_end[0] = True
        opt = torch.optim.LBFGS([b, be], max_iter=300, line_search_fn="strong_wolfe")
        opt.step(nll); l2 = float(nll())
        bb2 = (b - b[0]).detach().numpy(); bee = (be - be[-1]).detach().numpy()
        lb = np.array([bl[edges[i]:edges[i + 1]].mean() for i in range(len(edges) - 1)]) - bl[0]
        print(f"\n{r}, {nm}: лент {len(fsel):,}; NLL с rel {l0:.4f} -> с подогнанной b(pos) {l1:.4f} (выигрыш {l0 - l1:.4f} нат)")
        print("  корзина pos:      " + " ".join(f"{edges[i]:>5d}" for i in range(len(edges) - 1)))
        print("  подогнанная b:    " + " ".join(f"{v:+5.2f}" for v in bb))
        print("  выученная в сети: " + " ".join(f"{v:+5.2f}" for v in lb))
        print(f"  + поправка по месту от конца ленты: NLL {l2:.4f} (ещё {l1 - l2:.4f} нат)")
        print("  b(pos) вместе с ней:" + " ".join(f"{v:+5.2f}" for v in bb2))
        print("  от конца (0 = последний): " + " ".join(f"[{eedges[i]}]{v:+.2f}" for i, v in enumerate(bee)))
