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


rep('''        if self.cv is not None:
            b["c_cv"] = np.zeros((B, M, NCV), np.float32)
''', '''        csrc, cr, cc_ = src, r, c            # src, r, c ниже переиспользуются для событий истории
        if self.cv is not None:
            b["c_cv"] = np.zeros((B, M, NCV), np.float32)
''')
rep('''            ln = pt[src + 1] - pt[src]
            tot = int(ln.sum())
            if tot:
                idx = np.repeat(pt[src], ln) + (np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln))
                ee = ev[idx].astype(np.int64)
                ok = ee < H_
                pm[np.repeat(r, ln)[ok], np.repeat(c, ln)[ok], ee[ok]] = va[idx[ok]]
''', '''            ln = pt[csrc + 1] - pt[csrc]
            tot = int(ln.sum())
            if tot:
                idx = np.repeat(pt[csrc], ln) + (np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln))
                ee = ev[idx].astype(np.int64)
                ok = ee < H_
                pm[np.repeat(cr, ln)[ok], np.repeat(cc_, ln)[ok], ee[ok]] = va[idx[ok]]
''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
