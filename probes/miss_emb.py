"""Сколько событий истории и кандидатов val/test без эмбеддинга (-1) и можно ли взять его из таблицы другой части по item_id."""
import sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, r"D:\avitoTech\competition")
from common import parts
DATA = r"D:\avitoTech\competition\competition"
def flat(t, a):
    return t.column(a).combine_chunks().values.to_numpy()
def load(split, files):
    ci, cx, hi, hx = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["item_id", "item_id__embedding_idx", "history__item_id", "history__item_id__embedding_idx"])
        ci.append(flat(t, "item_id")); cx.append(flat(t, "item_id__embedding_idx")); hi.append(flat(t, "history__item_id")); hx.append(flat(t, "history__item_id__embedding_idx"))
    return [np.concatenate(a) for a in (ci, cx, hi, hx)]
def have(ci, cx, hi, hx):
    return np.unique(np.concatenate([ci[cx >= 0], hi[hx >= 0]]))
tr_files = parts(DATA, "train"); NF = 24
tr = load("train", tr_files[:: len(tr_files) // NF])
tr_have = have(*tr)
print(f"train (выборка {NF} файлов): кандидатов без эмбеддинга {(tr[1] < 0).mean():.4f}, событий истории без эмбеддинга {(tr[3] < 0).mean():.4f}; товаров с эмбеддингом {len(tr_have):,}", flush=True)
S = {}
for split in ("val", "test"):
    S[split] = load(split, parts(DATA, split))
hv = {s: have(*S[s]) for s in S}
for split in ("val", "test"):
    ci, cx, hi, hx = S[split]
    other = "test" if split == "val" else "val"
    print(f"\n{split}: кандидатов {len(ci):,}, без эмбеддинга {(cx < 0).mean():.4f}; событий истории {len(hi):,}, без эмбеддинга {(hx < 0).mean():.4f} (item_id = 0: {(hi == 0).mean():.4f})")
    for nm, ids, idx in (("кандидаты", ci, cx), ("история", hi, hx)):
        m = idx < 0
        if m.sum() == 0:
            continue
        x = ids[m]
        in_self = np.isin(x, hv[split]); in_tr = np.isin(x, tr_have); in_oth = np.isin(x, hv[other])
        print(f"  {nm} без эмбеддинга: {int(m.sum()):,}; эмбеддинг того же товара есть: в своей таблице {in_self.mean():.4f}, в train (выборка {NF}/512 файлов) {in_tr.mean():.4f}, в {other} {in_oth.mean():.4f}, где-нибудь {(in_self | in_tr | in_oth).mean():.4f}")
    # позиция пропусков в истории: свежие события или старые
    t = pq.read_table(parts(DATA, split)[0], columns=["history__item_id__embedding_idx"]).column(0).to_pylist()
    pos_miss = np.array([np.mean([h[k] < 0 for h in t if len(h) > k]) for k in (0, 1, 2, 5, 10, 30, 100, 200)])
    print("  доля пропусков по позиции события (0 = самое свежее; 0,1,2,5,10,30,100,200):", " ".join(f"{v:.3f}" for v in pos_miss))
