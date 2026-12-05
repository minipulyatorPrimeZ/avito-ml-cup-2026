"""Патч nn_rank.py (08.11): режим «дальний val» — --day-max (учиться только на днях <= N) и --ist-eval-window
(окно istat для val/test). По умолчанию поведение прежнее. Пишет копию, проверяет компиляцию, бэкап, os.replace."""
import os
import py_compile
import shutil

SRC = r"D:\avitoTech\competition\nn_rank.py"
NEW = r"D:\avitoTech\tmp\nn_rank_new.py"
BAK = r"D:\avitoTech\competition\nn_rank_backup_0811.py"
s = open(SRC, encoding="utf-8").read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)


rep('ISTAT_PATH = Path(r"D:\\avitoTech\\feats\\istats.npz")\n',
    'ISTAT_PATH = Path(r"D:\\avitoTech\\feats\\istats.npz")\n'
    'IST_EVAL_WINDOW = 3  # окно istat для val/test: 3 = A+B+C (весь train); 2 = A+B (режим «дальний val», --day-max 8)\n')

rep('def load_istat():\n',
    'def set_ist_eval_window(w):\n'
    '    global IST_EVAL_WINDOW\n'
    '    IST_EVAL_WINDOW = int(w)\n'
    '    if IST_EVAL_WINDOW != 3:\n'
    '        log(f"istat для val/test: окно {IST_EVAL_WINDOW} (1 = A, 2 = A+B, 3 = A+B+C)")\n'
    '\n'
    '\n'
    'def load_istat():\n')

rep('                self.ist_v = np.full(t.num_rows, 3)\n',
    '                self.ist_v = np.full(t.num_rows, IST_EVAL_WINDOW)\n')

rep('                 day_min=-1):\n',
    '                 day_min=-1, day_max=-1):\n')

rep('                sub = (blk.day >= day_min) if day_min >= 0 else None     # только поздние дни (дообучение)\n',
    '                sub = (blk.day >= day_min) if day_min >= 0 else None     # только поздние дни (дообучение)\n'
    '                if day_max >= 0:                                          # только ранние дни («дальний val»)\n'
    '                    sub = (blk.day <= day_max) if sub is None else (sub & (blk.day <= day_max))\n')

rep('    need_pop(cfg, data, ["train", "val", "test"])\n    if cfg["idemb"]:\n',
    '    cfg["day_max"] = args.day_max\n'
    '    cfg["ist_eval_window"] = args.ist_eval_window\n'
    '    set_ist_eval_window(args.ist_eval_window)\n'
    '    need_pop(cfg, data, ["train", "val", "test"])\n    if cfg["idemb"]:\n')

rep('        log(f"только дни >= {args.day_min}: доля лент {frac:.3f}, шагов ~{steps_est}")\n',
    '        log(f"только дни >= {args.day_min}: доля лент {frac:.3f}, шагов ~{steps_est}")\n'
    '    if args.day_max >= 0:\n'
    '        ts0 = pq.read_table(tr_files[0], columns=["timestamp"]).column("timestamp").to_numpy().astype(np.int64)\n'
    '        frac = float((((ts0 + 3 * 3600) // 86400 - 20702) <= args.day_max).mean())\n'
    '        steps_est = max(1, int(steps_est * frac))\n'
    '        log(f"только дни <= {args.day_max}: доля лент {frac:.3f}, шагов ~{steps_est}")\n')

rep('skip_files=skip, with_file=True, day_min=args.day_min):',
    'skip_files=skip, with_file=True, day_min=args.day_min, day_max=args.day_max):')

rep('    cfg, sd, info = load_ckpt(out, args.ckpt)\n    model = build_model(cfg).to(dev)\n',
    '    cfg, sd, info = load_ckpt(out, args.ckpt)\n'
    '    set_ist_eval_window(cfg.get("ist_eval_window", 3))\n'
    '    model = build_model(cfg).to(dev)\n')

rep('    cfg, init_sd, info = load_ckpt(args.init, args.init_ckpt)\n',
    '    cfg, init_sd, info = load_ckpt(args.init, args.init_ckpt)\n'
    '    set_ist_eval_window(cfg.get("ist_eval_window", 3))\n')

rep('                    help="train: только ленты с днём >= N (0 = 06.09; 11..13 = 17–19.09); -1 = все")\n',
    '                    help="train: только ленты с днём >= N (0 = 06.09; 11..13 = 17–19.09); -1 = все")\n'
    '    ap.add_argument("--day-max", type=int, default=-1,\n'
    '                    help="train: только ленты с днём <= N (8 = до 14.09: «дальний val» — val через 8–10 дней, как приват); -1 = все")\n'
    '    ap.add_argument("--ist-eval-window", type=int, default=3, choices=[1, 2, 3],\n'
    '                    help="istat для val/test: 3 = весь train (A+B+C); 2 = A+B (вместе с --day-max 8)")\n')

open(NEW, "w", encoding="utf-8").write(s)
py_compile.compile(NEW, doraise=True)
shutil.copyfile(SRC, BAK)
os.replace(NEW, SRC)
print("patched OK; backup:", BAK)
