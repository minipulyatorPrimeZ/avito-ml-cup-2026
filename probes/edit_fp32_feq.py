import os
import shutil

p = r"D:\avitoTech\competition\nn_rank.py"
shutil.copy(p, r"D:\avitoTech\tmp\nn_rank_before_fp32_feq.py")
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"


def rep(a, b):
    global t
    a = a.replace("\n", nl)
    b = b.replace("\n", nl)
    assert t.count(a) == 1, (a[:70], t.count(a))
    t = t.replace(a, b)


# --- fp32 для матрицы cos (аудит Fable, находка 1: einsum под autocast считает cos в bf16, шаг 0.0039)
rep('''def set_ist_eval_window(w):
''', '''FP32_SIM = False   # --fp32-sim: матрицы cos кандидат x история считать в fp32 (под autocast einsum идёт в bf16)


def cos_matrix(cn, hn):
    if FP32_SIM:
        with torch.autocast(device_type=cn.device.type, enabled=False):
            return torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
    return torch.einsum("bmd,bhd->bmh", cn, hn)


def set_ist_eval_window(w):
''')
rep('''        s_user = (cn * un[:, None, :]).sum(-1)
        S = torch.einsum("bmd,bhd->bmh", cn, hn)
''', '''        s_user = (cn * un[:, None, :]).sum(-1)
        S = cos_matrix(cn, hn)
''')
rep('''        S = torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()''', '''        S = cos_matrix(cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()''')
rep('''def need_pop(cfg, data, splits):
''', '''def need_pop(cfg, data, splits):
    global FP32_SIM
    FP32_SIM = bool(cfg.get("fp32_sim", False))
    if FP32_SIM:
        log("fp32-sim: матрицы cos в fp32")
''')
rep('''    cfg, sd, info = load_ckpt(out, args.ckpt)
    set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = build_model(cfg).to(dev)
    model.load_state_dict(sd)
    args.hmax = cfg["hmax"]
    need_pop(cfg, data, ["val", "test"])''', '''    cfg, sd, info = load_ckpt(out, args.ckpt)
    if getattr(args, "fp32_sim", False):
        cfg["fp32_sim"] = True       # инференс сети, обученной с bf16-cos, с точными cos (аудит: +0.0003 на сеть)
    set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = build_model(cfg).to(dev)
    model.load_state_dict(sd)
    args.hmax = cfg["hmax"]
    need_pop(cfg, data, ["val", "test"])''')
# --- равный вес лент в градиенте (аудит, подозрение 5: батч по max_tokens => вес ленты ~ её длине)
rep('''            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:''', '''            clip = 1.0
            if args.feed_eq > 0:             # лента в градиенте весит одинаково, а не пропорционально длине
                fq = tb["c_mask"].shape[0] / args.feed_eq
                loss = loss * fq
                clip = clip * fq
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            lv = loss.item()
            if not (math.isfinite(lv) and math.isfinite(float(gn))):   # нечисловой шаг пропускаем, веса и EMA не трогаем
                n_bad += 1
                opt.zero_grad(set_to_none=True)
                log(f"нечисловой loss/градиент на шаге {step} (всего {n_bad}) — шаг пропущен")
                if n_bad > 10:
                    raise RuntimeError("больше 10 нечисловых шагов — остановка, веса не портим")
                continue
            opt.step()
            sched.step()
            if ema is not None:''')
rep('''            step += 1
            run_loss += loss.item()
            run_n += 1''', '''            step += 1
            run_loss += lv / (fq if args.feed_eq > 0 else 1.0)
            run_n += 1''')
rep('''        skip = files_done if ep == ep0 else 0
        cur_file = skip
''', '''        skip = files_done if ep == ep0 else 0
        cur_file = skip
        n_bad = 0
''')
rep('''"aux_clean", "aux_fut", "fut_tau", "fut_col", "past"]}''', '''"aux_clean", "aux_fut", "fut_tau", "fut_col", "past", "fp32_sim", "feed_eq"]}''')
rep('''    ap.add_argument("--no-amp", dest="amp", action="store_false")''', '''    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--fp32-sim", action="store_true", help="матрицы cos кандидат x история в fp32 (при обучении; в predict — переопределяет чекпойнт)")
    ap.add_argument("--feed-eq", type=float, default=0.0,
                    help="равный вес лент в градиенте: потеря x (лент в батче / N); N ~ среднее число лент в батче (130); 0 = выкл")''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
