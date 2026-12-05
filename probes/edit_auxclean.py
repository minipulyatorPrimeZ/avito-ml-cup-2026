import os
p = r"D:\avitoTech\competition\nn_rank.py"
t = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in t else "\n"
def rep(a, b):
    global t
    a = a.replace("\n", nl); b = b.replace("\n", nl)
    assert t.count(a) == 1, (a, t.count(a))
    t = t.replace(a, b)
rep('''    if cfg.get("rnd_w", 1.0) != 1.0:
''', '''    if cfg.get("rnd_w", 1.0) != 1.0 or cfg.get("aux_clean", False):
''')
rep('''"pair_sel", "pair_jit", "pair_w"]}''', '''"pair_sel", "pair_jit", "pair_w", "aux_clean"]}''')
rep('''    ap.add_argument("--aux-pos", type=float, default=0.0, help="вес вспомогательной головы (порядок боевого ранкера), 0 = выкл")
''', '''    ap.add_argument("--aux-pos", type=float, default=0.0, help="вес вспомогательной головы (порядок боевого ранкера), 0 = выкл")
    ap.add_argument("--aux-clean", action="store_true",
                    help="вспомогательная голова не учится на случайных лентах train: вес её потери (1 - q), q из feats/rnd.npz; веса лент в основной потере не меняются")
''')
open(p + ".tmp", "w", encoding="utf-8", newline="").write(t)
os.replace(p + ".tmp", p)
print("ok")
