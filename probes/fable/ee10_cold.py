"""E10: приор показа по холодным/знакомым товарам: CTR-лифт has (в окне 96 ч с пропусками) в val; val2 д11 (48 ч)."""
import numpy as np
z = np.load("D:/avitoTech/feats/istats.npz"); nA, nB, nC = z["item_n_A"], z["item_n_B"], z["item_n_C"]
for nm, path, d0, tot in [("val (поток val ∪ test, 96 ч с пропусками)", "D:/avitoTech/tmp/fable/cache/ee5_val.npz", None, None), ("val2 q>0.9 (поток случайных лент)", "D:/avitoTech/tmp/fable/cache/ee2_val2.npz", 11, None)]:
    C = np.load(path); it = C["item"]; y = C["y"]; day = (C["ts"] + 3*3600)//86400 - 20702
    ok = it < len(nA); n_tr = np.where(ok, nA[np.minimum(it, len(nA) - 1)] + nB[np.minimum(it, len(nA) - 1)] + (nC[np.minimum(it, len(nA) - 1)] if d0 is None else 0), 0)
    cold = n_tr <= 0
    FD = C["FD"][:, 0]
    for wn, has, m in ([("96ч", FD < 1e9, np.ones(len(y), bool)), ("свой день", FD <= ((day + 20702 + 1)*86400 - 3*3600 - C["ts"])/3600.0, np.ones(len(y), bool))] if d0 is None else [("д11, 48ч", FD <= 48, day == 11), ("д12, 24ч", FD <= 24, day == 12)]):
        print(f"{nm}, {wn}: холодных {cold[m].mean():.3f}")
        for cn, c in [("холодные", cold), ("знакомые", ~cold)]:
            a, b = m & c & has, m & c & ~has
            p1, p0 = y[a].mean(), y[b].mean(); se = np.sqrt(p1*(1 - p1)/a.sum())/p0
            print(f"   {cn}: has {a.sum()/(m & c).sum():.3f}; CTR без показа {p0:.4f}; лифт has ×{p1/p0:.2f} ± {se:.2f}; tot (частота товара в потоке) у has {C['tot'][a].mean():.1f}")
