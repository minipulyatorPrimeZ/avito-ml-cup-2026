"""E5: отбор событий в pair — ничьи среди дублей товара в истории. Только инференс, CPU."""
import sys, inspect, textwrap, time
import fb, numpy as np, torch
nr = fb.nr
run = sys.argv[1] if len(sys.argv) > 1 else "nn_pair12_s36"
model, cfg, _ = fb.load_model(run)
E = fb.setup(cfg)
B = fb.val_batches(E, cfg["hmax"])
src = textwrap.dedent(inspect.getsource(nr.Ranker._pair_forward))
old = "ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone() if cvp is not None else S.masked_fill(~hm, -2.0).clone()"
assert old in src
new = ("ks = ((S + (cvp > 0).float()) if cvp is not None else S) + OPT['tb'] * torch.arange(hh, device=S.device)[None, None, :]\n"
       "            ks = ks.masked_fill(~hm, -2.0).clone()\n"
       "            if OPT['dedup']: ks = torch.where(b['h_first'][:, None, :] | ~hm, ks, torch.full_like(ks, -1.5) + OPT['tb'] * torch.arange(hh, device=S.device)[None, None, :])")
ns = dict(vars(nr)); OPT = {"tb": 0.0, "dedup": False}; ns["OPT"] = OPT
exec(src.replace(old, new), ns)
nr.Ranker._pair_forward = ns["_pair_forward"]

dup_stat = []
def hook(b):
    if "h_first" not in b:
        he, hm = b["h_emb"], b["h_mask"]
        v = np.ascontiguousarray(he).view(np.dtype((np.void, 128)))[..., 0]
        first = np.zeros(hm.shape, bool)
        for i in range(len(v)):
            k = np.flatnonzero(hm[i])
            if len(k):
                _, ix = np.unique(v[i, k], return_index=True)
                first[i, k[ix]] = True
                dup_stat.append((len(k), len(ix)))
        b["h_first"] = first
    return b

ref = fb.predict(model, B, hook=hook)
feed, tgt = ref["feed_id"], ref["target"]
ds = np.array(dup_stat)
print(f"история: валидных событий в среднем {ds[:, 0].mean():.1f}, уникальных товаров {ds[:, 1].mean():.1f}; доля событий-дублей {1 - ds[:, 1].sum() / ds[:, 0].sum():.3f}; лент с дублями {(ds[:, 0] > ds[:, 1]).mean():.3f}")
for nm, tb, dd in [("ничьи: новее первым", -1e-6, False), ("ничьи: старее первым", 1e-6, False),
                   ("дедуп (самое новое событие товара), остаток слотов — дубли", -1e-6, True)]:
    OPT["tb"], OPT["dedup"] = tb, dd
    r = fb.predict(model, B, hook=hook)
    dlt = np.abs(r["score"] - ref["score"])
    print(f"[{nm}] |разность скоров|: среднее {dlt.mean():.4f}, доля > 1e-3 {np.mean(dlt > 1e-3):.3f}")
    fb.paired(f"E5 {nm} против как есть", feed, r["score"], ref["score"], tgt)
