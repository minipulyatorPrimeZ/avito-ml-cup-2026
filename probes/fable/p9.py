"""Сдвиг входных признаков istat / covis / pair_cv: train (по корзинам дней) против val (окно 3 и 2)."""
import fb, numpy as np
nr = fb.nr
from common import parts
class DummyE:
    def __getitem__(self, idx):
        return np.zeros((len(idx), 128), np.int8)
nr.load_istat(); nr.load_covis(); nr.load_covis_pair()
def stats(split, files, window=3):
    nr.set_ist_eval_window(window)
    acc = {}
    for f in files:
        blk = nr.Block(f, DummyE(), 256)
        for feeds in blk.batches(24000, 256, False, None):
            b = blk.make(feeds)
            m = b["c_mask"]
            v = np.repeat(blk.ist_v[feeds], m.sum(1))
            ist, cv = b["c_ist"][m], b["c_cv"][m]
            pc = b["pair_cv"]
            pnz = (pc > 0).sum(-1)[m]; psum = pc.sum(-1)[m]
            hlen = np.repeat(b["h_mask"].sum(1), m.sum(1))
            for vv in np.unique(v):
                k = v == vv
                a = acc.setdefault(int(vv), [])
                a.append(np.column_stack([ist[k], cv[k], pnz[k], psum[k], hlen[k]]))
    return {k: np.concatenate(v) for k, v in acc.items()}
names = ["log1p n_item", "log1p y_item", "logCTR_item", "item seen", "log1p n_user", "logCTR_user", "окно есть", "ist7",
         "cv30", "cv256", "log1p nU", "индекс есть", "pair_cv: событий>0", "pair_cv: сумма", "длина истории"]
tr = stats("train", parts(fb.DATA, "train")[1:512:170])
res = {f"train v={k}": v for k, v in sorted(tr.items())}
res["val окно 3"] = stats("val", parts(fb.DATA, "val")[::4], 3)[3]
res["val окно 2"] = stats("val", parts(fb.DATA, "val")[::4], 2)[2]
print("столбцы:", list(res), " (n строк:", [len(v) for v in res.values()], ")")
for j, nm in enumerate(names):
    row = f"{nm:22s}"
    for k, v in res.items():
        x = v[:, j]
        nzm = x[x != 0].mean() if (x != 0).any() else 0
        row += f" | ср {x.mean():7.3f} не0 {np.mean(x != 0):.3f} ср(не0) {nzm:7.3f} мин(не0) {np.abs(x[x != 0]).min() if (x != 0).any() else 0:6.3f}"
    print(row)
