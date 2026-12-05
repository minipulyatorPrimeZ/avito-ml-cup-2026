import os
p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
a = t.index('RND_PATH = Path(r"D:')
b = t.index('nd.npz")', a) + len('nd.npz")')
print(repr(t[a:b]))
t = t[:a] + 'RND_PATH = Path(r"D:\\avitoTech\\feats\\rnd.npz")' + t[b:]
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
