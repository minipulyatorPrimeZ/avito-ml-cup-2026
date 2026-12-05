import sys, time
sys.argv = ["x", "--n", "2000", "--pw", "1", "--steps", "0", "--name", "prof"]
src = open("a4_pseudo.py", encoding="utf-8").read().split("model = Net()")[0]
exec(src)
model = Net(); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
lens = (tr["off"][1:] - tr["off"][:-1])
ids = perm[:48]
t=time.time(); b = real_batch(tr, ids); print("real_batch", time.time()-t, b["cidx"].shape)
t=time.time(); pb = pseudo_batch(tr, ids, 2, "both"); print("pseudo_batch", time.time()-t, pb["cidx"].shape)
for nm, bb in [("real", b), ("pseudo", pb)]:
    t=time.time(); o = model(bb); t1=time.time()-t; t=time.time(); o.sum().backward(); print(nm, "fwd", t1, "bwd", time.time()-t)
import torch.autograd.profiler as P
with P.profile() as pr:
    o = model(b); o.sum().backward()
print(pr.key_averages().table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=40)[:3500])
t=time.time(); evaluate(model); print("eval", time.time()-t)
