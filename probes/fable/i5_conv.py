# i_oof.npz -> i_base.npz + i_s/<net>.npy (чтобы i_judge.py не пересобирал кэш); заодно масштаб скоров OOF против val
import numpy as np, os
C = r"D:/avitoTech/tmp/fable/cache/"
z = np.load(C + "i_oof.npz"); nets = [str(x) for x in z["nets"]]
fid = z["fid"]; iid = z["iid"]; y = z["y"]; pos = z["pos"]
key = fid.astype(np.int64) * (1 << 32) + iid.astype(np.int64); assert (np.diff(key) > 0).all()
p = np.load(C + "i_pos.npz"); cv = np.load(C + "i_curve.npz"); L = np.load(C + "i_len.npz")
files = sorted(os.listdir(r"D:/avitoTech/competition/runs/nn_cv_e12/oof_train"))
tmp = C + "i_base.tmp.npz"
np.savez(tmp, key=key, y=y, pos=pos, n=p["n"], q=p["q"], ts=p["ts"], uid=p["uid"], e=cv["e"], test_ln=L["test_ln"], files=np.array(files)); os.replace(tmp, C + "i_base.npz")
os.makedirs(C + "i_s", exist_ok=True)
S = z["S"]; n = p["n"]; gid = np.repeat(np.arange(len(n)), n)
v = np.load(C + "i_val.npz"); vf = v["fid"]; o = np.argsort(vf, kind="stable"); vf = vf[o]; vs = np.r_[0, np.flatnonzero(vf[1:] != vf[:-1]) + 1]; vn = np.diff(np.r_[vs, len(vf)]); vg = np.repeat(np.arange(len(vn)), vn)
def wstd(s, g, nn):
    s = s.astype(np.float64); m = np.bincount(g, s) / nn; return np.sqrt(np.bincount(g, (s - m[g]) ** 2) / nn)
big = n >= 60; vbig = vn >= 60; rnd = p["q"] > 0.9
for k, x in enumerate(nets):
    np.save(C + "i_s/" + x + ".npy", S[k])
    so = wstd(S[k], gid, n); sv = wstd(v["S"][k][o], vg, vn)
    print(f"{x:22s} std скора в ленте (длина ≥ 60): OOF случайные {so[big & rnd].mean():.3f}  OOF ранкер {so[big & ~rnd].mean():.3f}  val {sv[vbig].mean():.3f}")
