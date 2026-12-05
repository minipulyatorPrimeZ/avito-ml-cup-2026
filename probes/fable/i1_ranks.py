# Компактный кэш: ранги позитивов (пессимистичные ничьи, как в common.ndcg_per_feed) для каждой сети на OOF и val.
import numpy as np, time
C = r"D:/avitoTech/tmp/fable/cache/"
t0 = time.time()
z = np.load(C + "i_oof.npz"); nets = z["nets"]; fid = z["fid"]; y = z["y"]; pos = z["pos"]
start = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1]; n = np.diff(np.r_[start, len(fid)])
gid = np.repeat(np.arange(len(start)), n); ufid = fid[start]
# признаки лент (в порядке файла) -> порядок ufid
o = np.argsort(z["ffid"]); ix = o[np.searchsorted(z["ffid"][o], ufid)]
q = z["q"][ix]; ts = z["ts"][ix]; uid = z["uid"][ix]
pidx = np.flatnonzero(y > 0)
maxpos = np.zeros(len(start), np.int32); np.maximum.at(maxpos, gid, pos)
# CTR по позиции отдельно для случайных и прочих (для кривой просмотра)
def ranks(S):
    out = np.zeros((S.shape[0], len(pidx)), np.int32)
    for k in range(S.shape[0]):
        order = np.lexsort((y, -S[k].astype(np.float64), gid))
        r = np.empty(len(order), np.int32); r[order] = np.arange(len(order)) - start[gid[order]]
        out[k] = r[pidx]
        print(k, nets[k], round(time.time() - t0), flush=True)
    return out
S = z["S"]; print("loaded", round(time.time() - t0), flush=True)
RK = ranks(S)
np.savez(C + "i_pos.npz", nets=nets, ufid=ufid, n=n, q=q, ts=ts, uid=uid, maxpos=maxpos, pg=gid[pidx], ppos=pos[pidx], rk=RK,
         allpos=pos, ally=y, allg=gid)
del S, z
v = np.load(C + "i_val.npz"); fid = v["fid"]; y = v["y"]
o = np.lexsort((v["iid"], fid)); fid = fid[o]; y = y[o]; SV = v["S"][:, o]
start = np.r_[0, np.flatnonzero(fid[1:] != fid[:-1]) + 1]; n = np.diff(np.r_[start, len(fid)]); gid = np.repeat(np.arange(len(start)), n)
pidx = np.flatnonzero(y > 0); ufid = fid[start]
oo = np.argsort(v["dfid"]); day = v["dday"][oo][np.searchsorted(v["dfid"][oo], ufid)]
RK = ranks(SV)
np.savez(C + "i_vpos.npz", nets=nets, ufid=ufid, n=n, day=day, pg=gid[pidx], rk=RK)
print("done", round(time.time() - t0))
