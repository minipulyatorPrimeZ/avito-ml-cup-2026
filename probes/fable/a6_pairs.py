import numpy as np
L = lambda n: np.load(f"res_{n}.npz")
A60 = L("n60000_pw0.0_both_tt0_s1"); day = A60["day"]
def rep(lbl, a, b, key="final"):
    d = a[key].astype(float) - b[key]; se = lambda x: x.std() / np.sqrt(len(x))
    print(f"{lbl:46s} {a[key].mean():.5f} vs {b[key].mean():.5f}: {d.mean():+.5f} ± {se(d):.5f} | д16 {d[day==16].mean():+.5f} ± {se(d[day==16]):.5f} | д18 {d[day==18].mean():+.5f} ± {se(d[day==18]):.5f}")
B60 = L("n60000_pw1.0_both_tt0_s1"); A30 = L("n30000_pw0.0_both_tt0_s1"); B30 = L("n30000_pw1.0_both_tt0_s1")
rep("псевдо (both) N=60k", B60, A60); rep("псевдо (own) N=60k", L("n60000_pw1.0_own_tt0_s1"), A60); rep("псевдо (batch) N=60k", L("n60000_pw1.0_batch_tt0_s1"), A60)
rep("псевдо + истории val/test (tt) N=60k", L("n60000_pw1.0_both_tt1_s1"), A60); rep("tt против both", L("n60000_pw1.0_both_tt1_s1"), B60)
rep("псевдо (both) N=30k, финал", B30, A30); rep("псевдо (both) N=30k, лучший шаг", B30, A30, "best")
rep("удвоение данных 30k->60k, финал", A60, A30); 
d = A60["final"].astype(float) - A30["best"]; print("удвоение данных, A60 финал − A30 лучший: %+.5f ± %.5f" % (d.mean(), d.std()/np.sqrt(len(d))))
d = B30["final"].astype(float) - A60["final"]; print("B30 финал − A60 финал: %+.5f ± %.5f" % (d.mean(), d.std()/np.sqrt(len(d))))
d = B30["best"].astype(float) - A60["final"]; print("B30 лучший − A60 финал: %+.5f ± %.5f" % (d.mean(), d.std()/np.sqrt(len(d))))
rep("потеря ce+lambda (mix)", L("n60000_pw0.0_both_tt0_s1_mix"), A60); rep("потеря GCE q=0.5", L("n60000_pw0.0_both_tt0_s1_gce"), A60)
