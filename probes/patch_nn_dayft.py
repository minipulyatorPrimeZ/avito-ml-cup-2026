"""Патч nn_rank.py: --init-from (train начинается с весов готового запуска) и --day-min (только поздние дни train).
Пишет во временный файл, проверяет синтаксис; замену делает отдельной командой (os.replace)."""
import ast
from pathlib import Path

src = Path(r"D:\avitoTech\competition\nn_rank.py")
s = src.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old))
    s = s.replace(old, new)


rep("def batch_stream(files, E, hmax, max_tokens, max_bs, shuffle, seed, prefetch=6, skip_files=0, with_file=False):",
    "def batch_stream(files, E, hmax, max_tokens, max_bs, shuffle, seed, prefetch=6, skip_files=0, with_file=False,\n"
    "                 day_min=-1):")
rep("                blk = Block(f, E, hmax)\n                for feeds in blk.batches(max_tokens, max_bs, shuffle, frng[i]):",
    "                blk = Block(f, E, hmax)\n"
    "                sub = (blk.day >= day_min) if day_min >= 0 else None     # только поздние дни (дообучение)\n"
    "                for feeds in blk.batches(max_tokens, max_bs, shuffle, frng[i], subset=sub):")
rep("""    model = build_model(cfg).to(dev)
    log(f"параметров: {sum(p.numel() for p in model.parameters()):,}; устройство {dev}")
    E_tr = load_embeddings(data, "train", args.emb_ram)""",
    """    model = build_model(cfg).to(dev)
    log(f"параметров: {sum(p.numel() for p in model.parameters()):,}; устройство {dev}")
    if args.init_from is not None and (args.restart or not (out / "last.pt").exists()):
        # дообучение на train: старт с весов готового запуска (флаги модели должны совпадать)
        _, isd, info = load_ckpt(args.init_from, args.init_from_ckpt)
        model.load_state_dict(isd)
        log(f"старт с весов {args.init_from} ({info})")
    E_tr = load_embeddings(data, "train", args.emb_ram)""")
rep("""    steps_est = int(args.epochs * len(tr_files) * feeds_per_file * 90 / args.max_tokens * 1.15)
""", """    steps_est = int(args.epochs * len(tr_files) * feeds_per_file * 90 / args.max_tokens * 1.15)
    if args.day_min >= 0:
        ts0 = pq.read_table(tr_files[0], columns=["timestamp"]).column("timestamp").to_numpy().astype(np.int64)
        frac = float((((ts0 + 3 * 3600) // 86400 - 20702) >= args.day_min).mean())
        steps_est = max(1, int(steps_est * frac))
        log(f"только дни >= {args.day_min}: доля лент {frac:.3f}, шагов ~{steps_est}")
""")
rep("""        for b, fi in batch_stream(tr_files, E_tr, args.hmax, args.max_tokens, args.max_bs, True, args.seed + ep,
                                  skip_files=skip, with_file=True):""",
    """        for b, fi in batch_stream(tr_files, E_tr, args.hmax, args.max_tokens, args.max_bs, True, args.seed + ep,
                                  skip_files=skip, with_file=True, day_min=args.day_min):""")
rep("""    ap.add_argument("--restart", action="store_true", help="начать заново, игнорируя last.pt")
""", """    ap.add_argument("--restart", action="store_true", help="начать заново, игнорируя last.pt")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="train: начать с весов готового запуска (дообучение, например на поздних днях train)")
    ap.add_argument("--init-from-ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--day-min", type=int, default=-1,
                    help="train: только ленты с днём >= N (0 = 06.09; 11..13 = 17–19.09); -1 = все")
""")
ast.parse(s)
dst = Path(r"D:\avitoTech\tmp\nn_rank_new.py")
dst.write_text(s, encoding="utf-8")
print("ok", len(s))
