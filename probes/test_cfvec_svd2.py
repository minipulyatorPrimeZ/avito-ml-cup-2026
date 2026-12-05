import sys, importlib, numpy as np, scipy.sparse as sp
sys.argv = ["x", "--threads", "4"]
sys.path.insert(0, r"D:/avitoTech/competition")
M = importlib.import_module("28_cfvec")
rng = np.random.default_rng(0)
nu, ni, L, k = 3000, 800, 40, 24
U0, _ = np.linalg.qr(rng.standard_normal((nu, 60))); V0, _ = np.linalg.qr(rng.standard_normal((ni, 60)))
s0 = 10.0 * 0.85 ** np.arange(60)
D = (U0 * s0) @ V0.T + 0.01 * rng.standard_normal((nu, ni))
A = sp.csr_matrix(D.astype(np.float32)); At = A.T.tocsr()
Q = rng.standard_normal((ni, L)).astype(np.float32)
Y = np.empty((nu, L), np.float32); Z = np.empty((ni, L), np.float32)
M.spmm(A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data, Q, Y); M.orth(Y)
for _ in range(4):
    M.spmm(At.indptr.astype(np.int64), At.indices.astype(np.int32), At.data, Y, Z); M.orth(Z)
    M.spmm(A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data, Z, Y); M.orth(Y)
M.spmm(At.indptr.astype(np.int64), At.indices.astype(np.int32), At.data, Y, Z)
w, Ub = np.linalg.eigh(M.gram(Z)); o = np.argsort(w)[::-1][:k]
E = Z @ Ub[:, o]
_, s, Vt = np.linalg.svd(D, full_matrices=False); Gt = (Vt[:k].T * s[:k] ** 2) @ Vt[:k]
print("sv rand", np.round(np.sqrt(w[o][[0, 5, 10, 20, 23]]), 4), "true", np.round(s[[0, 5, 10, 20, 23]], 4))
print("rel err Gram vs best rank-k:", np.linalg.norm(E @ E.T - Gt) / np.linalg.norm(Gt))
