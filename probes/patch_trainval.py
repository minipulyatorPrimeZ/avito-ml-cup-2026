"""22.11 спринт «топ-1 паблика»: --train-val K — ленты val (22–24.09, случайный порядок, канал f5 из потока тестового периода)
добавляются в обучение, каждый файл val K раз за эпоху. Для них: без PAL-сдвига (порядка показа нет), без головы ранкера,
окно будущего — как при оценке val («свой день», непрерывный поток). Эмбеддинги — таблица val.
Копия -> D:\\avitoTech\\tmp\\nn_rank_tv.py (подмена после CPU-теста)."""
import os

SRC = r"D:\avitoTech\competition\nn_rank.py"
DST = r"D:\avitoTech\tmp\nn_rank_tv.py"
s = open(SRC, "rb").read().decode("utf-8")
assert "\r\n" not in s and "train_val" not in s


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# 1. batch_stream: E может быть словарём {split: E}; у лент val при обучении — флаг vf и нулевой pos
rep('''                blk = Block(f, E, hmax)
                if shuffle and blk.ld is not None:''', '''                sp_ = Path(f).parent.parent.name
                blk = Block(f, E[sp_] if isinstance(E, dict) else E, hmax)
                if shuffle and blk.ld is not None:''')
rep('''                for feeds in blk.batches(max_tokens, max_bs, shuffle, frng[i], subset=sub):
                    q.put((blk.make(feeds), i))''', '''                for feeds in blk.batches(max_tokens, max_bs, shuffle, frng[i], subset=sub if sp_ == "train" else None):
                    bb = blk.make(feeds)
                    if shuffle and sp_ == "val":           # --train-val (22.11): лента val в обучении
                        bb["vf"] = np.ones(len(feeds), np.float32)
                        if "pos" not in bb:
                            bb["pos"] = np.zeros(bb["c_mask"].shape, np.int64)
                    q.put((bb, i))''')

# 2. список файлов обучения и оценка числа шагов
rep('''    steps_est = int(args.epochs * len(tr_files) * feeds_per_file * 90 / args.max_tokens * 1.15)
''', '''    steps_est = int(args.epochs * len(tr_files) * feeds_per_file * 90 / args.max_tokens * 1.15)
    if args.train_val > 0:
        # 22.11: ленты val в обучение (каждый файл val K раз за эпоху); оценка на val при этом нечестна — предсказывать с --ckpt last
        n_tr = len(tr_files)
        tr_files = list(tr_files) + list(va_files) * args.train_val
        steps_est = int(steps_est * (1 + args.train_val * 14423 / max(n_tr * feeds_per_file, 1)))
        log(f"--train-val {args.train_val}: + {len(va_files)} файлов val x {args.train_val}; оценка на val НЕЧЕСТНА")
''')
rep('''        for b, fi in batch_stream(tr_files, E_tr, args.hmax, args.max_tokens, args.max_bs, True, args.seed + ep,''',
    '''        for b, fi in batch_stream(tr_files, {"train": E_tr, "val": E_va} if args.train_val > 0 else E_tr, args.hmax, args.max_tokens, args.max_bs, True, args.seed + ep,''')

# 3. потери: у лент val нет PAL-сдвига и головы ранкера
rep('''                logit = rel + model.bias(tb["pos"], tb) if args.debias else rel
            fw = torch.exp''', '''                logit = rel + model.bias(tb["pos"], tb) if (args.debias and "vf" not in tb) else rel
            fw = torch.exp''')
rep('''            if prod is not None:
                hpos = tb["pos"]''', '''            if prod is not None and "vf" not in tb:
                hpos = tb["pos"]''')

# 4. флаг
rep('''    ap.add_argument("--day-min", type=int, default=-1,''', '''    ap.add_argument("--train-val", type=int, default=0, help="ленты val в обучение, каждый файл K раз за эпоху (22.11; предсказывать --ckpt last)")
    ap.add_argument("--day-min", type=int, default=-1,''')

assert not [c for c in s if ord(c) < 32 and c != chr(10)]
with open(DST + ".tmp", "wb") as fh:
    fh.write(s.encode("utf-8"))
os.replace(DST + ".tmp", DST)
print("ok", DST)
