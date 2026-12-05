"""21.11: почему учитель-отборщик (H15) даёт мало? Гипотеза: решение платформы «кого показать» уже почти полностью
закодировано в данных входах — вектор пользователя (user_embedding) в одном пространстве с товарами, s_user = cos(u, товар) — признак сети.
Проба на val: AUC «кандидат своей ленты против кандидата чужой ленты той же категории (товара нет в своей ленте)» для
(a) cos(user_embedding, товар); (b) cos(среднее истории, товар); (c) max cos(товар, история); и смесь (a)+(b).
Если (a) уже ~0.9+, учитель в основном переучивает данное (потолок H15 низок по построению).
Также AUC для кликнутого против некликнутых своей ленты — для масштаба."""
import sys
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts, load_emb

DATA = r"D:\avitoTech\competition\competition"
rng = np.random.default_rng(0)
E = np.asarray(load_emb(DATA, "val"), dtype=np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True).clip(1e-6)
print("эмбеддинги val", E.shape, flush=True)

U, C, CAT, ITEM, H, TGT = [], [], [], [], [], []
for p in parts(DATA, "val"):
    t = pq.read_table(p, columns=["user_embedding", "item_id", "item_id__embedding_idx", "category_id", "target",
                                  "history__item_id__embedding_idx"])
    U += t.column("user_embedding").to_pylist()
    C += t.column("item_id__embedding_idx").to_pylist()
    CAT += t.column("category_id").to_pylist()
    ITEM += t.column("item_id").to_pylist()
    H += t.column("history__item_id__embedding_idx").to_pylist()
    TGT += t.column("target").to_pylist()
n = len(U)
print("лент", n, flush=True)

Un = np.asarray(U, np.float32)
Un /= np.linalg.norm(Un, axis=1, keepdims=True).clip(1e-6)
Hm = np.zeros((n, 128), np.float32)
for i, h in enumerate(H):
    if len(h):
        v = E[np.asarray(h[:256])].mean(0)
        Hm[i] = v / max(np.linalg.norm(v), 1e-6)

# пул кандидатов по категории: (лента, emb, item)
fe = np.concatenate([np.full(len(c), i) for i, c in enumerate(C)])
ce = np.concatenate([np.asarray(c) for c in C])
ca = np.concatenate([np.asarray(c) for c in CAT])
it = np.concatenate([np.asarray(c) for c in ITEM])
tg = np.concatenate([np.asarray(c) for c in TGT])
order = np.argsort(ca, kind="stable")
cats, starts = np.unique(ca[order], return_index=True)
ends = np.r_[starts[1:], len(order)]
cat_pos = {c: (s, e) for c, s, e in zip(cats, starts, ends)}


def auc_pair(sp, sn):
    return float((sp > sn).mean() + 0.5 * (sp == sn).mean())


res = {k: [] for k in ["user", "hist_mean", "hist_max", "user+hist"]}
clk = {k: [] for k in ["user", "hist_mean", "hist_max"]}
K = 4
for i in rng.choice(n, size=min(n, 6000), replace=False):
    c = np.asarray(C[i]); cat = np.asarray(CAT[i]); own_items = set(ITEM[i])
    j = rng.choice(len(c), size=min(len(c), 8), replace=False)
    hh = np.asarray(H[i][:256])
    for jj in j:
        s, e = cat_pos[cat[jj]]
        idx = order[rng.integers(s, e, size=4 * K)]
        idx = [x for x in idx if fe[x] != i and it[x] not in own_items][:K]
        if not idx:
            continue
        pe, ne = c[jj], ce[idx]
        vp, vn = E[pe], E[ne]
        su_p, su_n = Un[i] @ vp, vn @ Un[i]
        sh_p, sh_n = Hm[i] @ vp, vn @ Hm[i]
        if len(hh):
            Eh = E[hh]
            sx_p, sx_n = (Eh @ vp).max(), (vn @ Eh.T).max(1)
        else:
            sx_p, sx_n = 0.0, np.zeros(len(idx))
        res["user"].append(auc_pair(su_p, su_n))
        res["hist_mean"].append(auc_pair(sh_p, sh_n))
        res["hist_max"].append(auc_pair(sx_p, sx_n))
        res["user+hist"].append(auc_pair(su_p + sh_p, su_n + sh_n))
    # клик против некликнутых своей ленты (той же категории не требуем)
    t_ = np.asarray(TGT[i]).astype(bool)
    if t_.any() and (~t_).any():
        vc = E[c]
        su = vc @ Un[i]; sh = vc @ Hm[i]
        sx = (vc @ E[hh].T).max(1) if len(hh) else np.zeros(len(c))
        for k, s in [("user", su), ("hist_mean", sh), ("hist_max", sx)]:
            sp, sn = s[t_][:, None], s[~t_][None, :]
            clk[k].append(float((sp > sn).mean() + 0.5 * (sp == sn).mean()))

print("AUC «своя лента против чужой той же категории» (товар не в своей ленте):")
for k, v in res.items():
    print(f"  {k:10s} {np.mean(v):.4f} ± {np.std(v) / np.sqrt(len(v)):.4f}  (пар {len(v)})")
print("AUC «клик против некликнутых своей ленты»:")
for k, v in clk.items():
    print(f"  {k:10s} {np.mean(v):.4f} ± {np.std(v) / np.sqrt(len(v)):.4f}  (лент {len(v)})")
