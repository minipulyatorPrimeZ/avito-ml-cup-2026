"""04.12: ensemble asymptote of the student pool on val: mean NDCG of all z-sum subsets of size N, fit NDCG(N) = L - c/N.
Also the same for the hz7 teachers (gen-0 nets) for comparison."""
import itertools
import sys

import numpy as np

sys.path.insert(0, r"D:\avitoTech\competition")
_argv = sys.argv[:]
sys.argv = sys.argv[:1]
import paired_v2 as pv  # noqa: E402
sys.argv = _argv
from common import ndcg_per_feed  # noqa: E402

POOLS = {
    "students": ["nn_hz_lead_kd_e12_s93", "nn_hz_lead_kd_e10_s94", "nn_hz_lead_kd_all_e10_s95", "nn_hz_lead_kd_e10_s96",
                 "nn_hz_lead_kd_all_e10_s97", "nn_hz_lead_kd_b4_e10_s98", "nn_hz_lead_kd_all_e10_s99"],
}
if len(sys.argv) > 1:
    POOLS["teachers"] = sys.argv[1].split(",")
for name, runs in POOLS.items():
    zs = []
    for r in runs:
        f, y, z, it = pv.load(r, "val_pred.parquet")
        zs.append(z)
    n = len(runs)
    means = []
    for k in range(1, n + 1):
        vals = [ndcg_per_feed(f, sum(zs[i] for i in c), y)[1].mean() for c in itertools.combinations(range(n), k)]
        means.append(np.mean(vals))
        print(f"{name} N={k}: mean NDCG {np.mean(vals):.5f} (min {np.min(vals):.5f}, max {np.max(vals):.5f}, subsets {len(vals)})", flush=True)
    N = np.arange(1, n + 1)
    A = np.column_stack([np.ones(n), -1.0 / N])
    (L, c), *_ = np.linalg.lstsq(A, np.array(means), rcond=None)
    print(f"{name}: fit L - c/N: L = {L:.5f}, c = {c:.5f}; N={n} -> {L - c / n:.5f}; gain to infinity {c / n:.5f}; N=2n -> {L - c / (2 * n):.5f}")
