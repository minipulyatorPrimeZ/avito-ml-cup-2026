import sys, importlib, numpy as np, scipy.sparse as sp
sys.argv = ["x", "--threads", "4"]
sys.path.insert(0, r"D:/avitoTech/competition")
M = importlib.import_module("28_cfvec")
rng = np.random.default_rng(0)
nu, ni, L, k = 3000, 800, 40, 24
A = sp.random(nu, ni, density=0.02, random_state=1, format="csr", dtype=np.float32)
# сделать низкоранговую структуру + шум
U0 = rng.standard_normal((nu, 5)); V0 = rng.standard_normal((ni, 5))
A = A.multiply(np.abs(U0 @ V0.T) > 1.5).tocsr().astype(np.float32); A.eliminate_zeros()
At = A.T.tocsr()
Q = rng.standard_normal((ni, L)).astype(np.float32)
Y = np.empty((nu, L), np.float32); Z = np.empty((ni, L), np.float32)
M.spmm(A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data, Q, Y)
assert np.allclose(Y, A @ Q, atol=1e-4), "spmm"
M.orth(Y); assert np.allclose(Y.T @ Y, np.eye(L), atol=1e-4), "orth"
for _ in range(4):
    M.spmm(At.indptr.astype(np.int64), At.indices.astype(np.int32), At.data, Y, Z); M.orth(Z)
    M.spmm(A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data, Z, Y); M.orth(Y)
M.spmm(At.indptr.astype(np.int64), At.indices.astype(np.int32), At.data, Y, Z)
w, Ub = np.linalg.eigh(M.gram(Z)); o = np.argsort(w)[::-1][:k]
E = Z @ Ub[:, o]
s_true = np.linalg.svd(A.toarray(), compute_uv=False)[:k]
print("sv rand", np.round(np.sqrt(w[o][:6]), 3), "true", np.round(s_true[:6], 3))
G = (A.T @ A).toarray(); Gk = E @ E.T
_, s, Vt = np.linalg.svd(A.toarray(), full_matrices=False); Gt = (Vt[:k].T * s[:k] ** 2) @ Vt[:k]
print("rel err Gram vs best rank-k:", np.linalg.norm(Gk - Gt) / np.linalg.norm(Gt))
