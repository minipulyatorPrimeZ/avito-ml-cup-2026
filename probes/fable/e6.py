"""E6: EMA — сырые веса против EMA 0.999 против усреднения двух снимков EMA (намёк на более длинное окно)."""
import fb, numpy as np, torch, sys
nr = fb.nr
run = sys.argv[1]
mb, cfg, sd_best = fb.load_model(run)                      # model.pt (EMA на лучшем шаге)
E = fb.setup(cfg)
B = fb.val_batches(E, cfg["hmax"])
ck = torch.load(fb.RUNS / run / "last.pt", map_location="cpu", weights_only=False)
bst = torch.load(fb.RUNS / run / "model.pt", map_location="cpu", weights_only=False)
print(f"{run}: model.pt шаг {bst['step']}, last.pt шаг {ck['step']}")
def ev(sd):
    m = nr.build_model(cfg); m.load_state_dict(sd); m.eval()
    return fb.predict(m, B)
r_ema = ev(ck["ema"]); feed, tgt = r_ema["feed_id"], r_ema["target"]
r_raw = ev(ck["state_dict"])
fb.paired("E6 EMA(last) против сырых весов(last)", feed, r_ema["score"], r_raw["score"], tgt)
avg = {k: (0.5 * (ck["ema"][k].float() + ck["state_dict"][k].float())).to(ck["ema"][k].dtype) if ck["ema"][k].is_floating_point() else ck["ema"][k] for k in ck["ema"]}
fb.paired("E6 среднее(EMA last, сырые last) против EMA(last)", feed, ev(avg)["score"], r_ema["score"], tgt)
if bst["step"] != ck["step"]:
    r_b = ev(sd_best)
    fb.paired("E6 EMA(last) против EMA(best, выбран по val)", feed, r_ema["score"], r_b["score"], tgt)
    avg = {k: (0.5 * (ck["ema"][k].float() + sd_best[k].float())).to(sd_best[k].dtype) if sd_best[k].is_floating_point() else sd_best[k] for k in sd_best}
    r_a = ev(avg)
    fb.paired("E6 среднее весов(EMA best, EMA last) против EMA(best)", feed, r_a["score"], r_b["score"], tgt)
    fb.paired("E6 среднее весов(EMA best, EMA last) против EMA(last)", feed, r_a["score"], r_ema["score"], tgt)
