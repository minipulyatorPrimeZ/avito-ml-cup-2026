"""F4: свежий covis через истории потока (user-based): для строки (лента u, товар i) — ленты потока s (другие пользователи), в чьей истории есть i;
вес = пересечение историй H_u ∩ H_s. Отдельно будущее (ts_s > t) и прошлое. Выход cache\f4_<tag>.npz (по строкам f2_<tag>)."""
import os, sys, ctypes, time
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import numpy as np, scipy.sparse as sp
sys.path.insert(0, r"D:\avitoTech\tmp\fable")
C = r"D:\avitoTech\tmp\fable\cache"
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:.0f}s]", *a, flush=True)
L = lambda n: dict(np.load(os.path.join(C, f"f_{n}.npz")))
src = open(r"D:\avitoTech\tmp\fable\f2_feats.py", encoding="utf-8").read()
ns = {"np": np, "log": log}
exec(src[src.index("def cat("):src.index("def rsum(")], ns); exec(src[src.index("def clean_stream("):src.index("day_end =")], ns)
tag = sys.argv[1]
day_end = lambda d: (d + 20702 + 1) * 86400 - 3 * 3600
if tag == "v2A":
    E = L("v2"); S = ns["clean_stream"](L("strA"), E); te_f = lambda ts: np.full(len(ts), day_end(13), np.int64)
else:
    E = L("val"); VT = ns["cat"]([L("val"), L("test")]); u, c = np.unique(VT["user"], return_counts=True)
    S = ns["clean_stream"](VT, {"user": u[(c > 1) & (u != 0)], "feed": np.array([-1])})
    te_f = (lambda ts: ts + 96 * 3600) if tag == "val96" else (lambda ts: np.full(len(ts), day_end(23), np.int64))
# словарь товаров
allit = np.unique(np.concatenate([E["hi"], S["hi"]]))
def mat(Z):
    r = np.repeat(np.arange(len(Z["ts"])), Z["nh"]); c = np.searchsorted(allit, Z["hi"])
    m = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(Z["ts"]), len(allit))); m.data[:] = 1; m.sum_duplicates(); m.data[:] = 1
    return m
A = mat(E); B = mat(S)
nA = np.asarray(A.sum(1)).ravel(); nB = np.asarray(B.sum(1)).ravel()
# записи (товар, лента потока)
hfeed = np.repeat(np.arange(len(S["ts"])), S["nh"])
c11 = (S["het"] == 1) & (S["hsrc"] == 1)
k2 = S["hi"] * (len(S["ts"]) + 1) + hfeed
o2 = np.argsort(k2, kind="stable"); k2s = k2[o2]
first = np.r_[True, k2s[1:] != k2s[:-1]]; gid = np.cumsum(first) - 1
g_item = S["hi"][o2][first]; g_s = hfeed[o2][first]; g_ts = S["ts"][g_s]
g_c11 = np.bincount(gid, weights=c11[o2].astype(float)) > 0
gk = (g_item << 32) + g_ts; o3 = np.argsort(gk, kind="stable"); gk = gk[o3]; g_s = g_s[o3]; g_ts = g_ts[o3]; g_c11 = g_c11[o3]
ts = np.repeat(E["ts"], E["nc"]); it = E["item"]; fe = np.repeat(np.arange(len(E["ts"])), E["nc"])
i0 = np.searchsorted(gk, it << 32, "left"); i1 = np.searchsorted(gk, (it << 32) + te_f(ts), "right")
cnt = i1 - i0
rows = np.flatnonzero(cnt > 0)
pr = np.repeat(rows, cnt[rows]); pe = np.concatenate([np.arange(a, b) for a, b in zip(i0[rows], i1[rows])]) if len(rows) else np.zeros(0, int)
log(tag, "строк с записями", len(rows), "пар", len(pr))
ov = np.zeros(len(pr), np.float32)
CH = 100000
for a in range(0, len(pr), CH):
    u = fe[pr[a:a + CH]]; s = g_s[pe[a:a + CH]]
    ov[a:a + CH] = np.asarray(A[u].multiply(B[s]).sum(1)).ravel()
    if a % (CH * 10) == 0: log("пары", a)
fut = g_ts[pe] > ts[pr]; same = g_ts[pe] == ts[pr]
ovn = ov / np.sqrt(np.maximum(nA[fe[pr]], 1) * np.maximum(nB[g_s[pe]], 1))
n = len(it); F = {}
for nm, m in (("f", fut), ("p", ~fut & ~same)):
    for sub, mm in (("", m), ("c", m & g_c11[pe])):
        F[f"cv{nm}{sub}_sum"] = np.bincount(pr[mm], weights=ov[mm], minlength=n).astype(np.float32)
        F[f"cv{nm}{sub}_n1"] = np.bincount(pr[mm], weights=(ov[mm] >= 1), minlength=n).astype(np.float32)
        F[f"cv{nm}{sub}_n3"] = np.bincount(pr[mm], weights=(ov[mm] >= 3), minlength=n).astype(np.float32)
        F[f"cv{nm}{sub}_nrm"] = np.bincount(pr[mm], weights=ovn[mm], minlength=n).astype(np.float32)
    mx = np.zeros(n, np.float32); np.maximum.at(mx, pr[m], ov[m]); F[f"cv{nm}_max"] = mx
y = E["target"]
if (y >= 0).all():
    b = y.mean()
    for k in ("cvf_n1", "cvf_n3", "cvp_n1", "cvp_n3", "cvfc_n1"):
        m = F[k] > 0
        log(f"   {k}>0: доля строк {m.mean():.4f}, доля позитивов {m[y == 1].mean():.4f}, CTR/база {y[m].mean() / b:.2f}")
np.savez(os.path.join(C, f"f4_{tag}.tmp.npz"), **F); os.replace(os.path.join(C, f"f4_{tag}.tmp.npz"), os.path.join(C, f"f4_{tag}.npz"))
log("готово")
