exec(open(r"D:/avitoTech/tmp/test_hz.py", encoding="utf-8").read().split("assert M != H")[0])
def check(model, tag):
    model.eval()
    with torch.no_grad():
        r = model(tb)
        ds = []
        for i in range(6):
            r1 = model(one(i))[0]
            ds.append((r1 - r[i, :int(nc[i])]).abs().max().item())
    print(tag, ["%.1e" % x for x in ds], "nc", nc[:6].tolist(), "nh", nh[:6].tolist())
for name, upd in [("trans", dict(arch="trans", xcols=False)), ("trans+xcols", dict(arch="trans", xcols=True)), ("hz noret noxc", dict(xcols=False, hz_ret=0)), ("hz noxc", dict(xcols=False)), ("hz", {})]:
    c = dict(cfg); c.update(upd); torch.manual_seed(0); check(m.build_model(c), name)
