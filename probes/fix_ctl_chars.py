"""22.11: починка путей, испорченных схлопыванием обратной косой черты в heredoc (\\a -> BEL, \\t -> TAB, \\f -> FF, \\b -> BS, \\n -> перевод строки)."""
import os
import re

MAP = {chr(7): "\\a", chr(9): "\\t", chr(12): "\\f", chr(8): "\\b", chr(11): "\\v"}
files = [r"D:\avitoTech\competition\CHRONICLE.md", r"D:\avitoTech\competition\agents\INVENTORY.md",
         r"D:\avitoTech\competition\agents\REPORT_2211_fresh.md", r"D:\avitoTech\competition\CLAUDE.md",
         r"D:\avitoTech\competition\agents\HYPOTHESES.md", r"D:\avitoTech\competition\agents\CORE_BRIEF.md"]
for f in files:
    s = open(f, "rb").read().decode("utf-8")
    ctx = [s[max(0, i - 25):i + 15] for i, c in enumerate(s) if c in MAP]
    # перевод строки после «\» внутри пути: «tmp\<LF>n_rank» -> «tmp\nn_rank»
    nl = [m.start() for m in re.finditer(r"\\\n(?=[A-Za-z_0-9])", s)]
    print(os.path.basename(f), "управляющих:", len(ctx), "| «\\ + перевод строки»:", len(nl))
    for c in ctx:
        print("   ", repr(c))
    for i in nl:
        print("   LF:", repr(s[max(0, i - 40):i + 20]))
    s2 = "".join(MAP.get(c, c) for c in s)
    s2 = re.sub(r"\\\n(?=[A-Za-z_0-9])", lambda m: "\\n", s2)
    if s2 != s:
        open(f + ".tmp", "wb").write(s2.encode("utf-8"))
        os.replace(f + ".tmp", f)
        print("   исправлено")

p = r"D:\avitoTech\competition\CHRONICLE.md"
s = open(p, "rb").read().decode("utf-8")
old = "tmp" + chr(10) + "n_rank_backup_2211c.py"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "tmp" + chr(92) + "nn_rank_backup_2211c.py")
open(p + ".tmp", "wb").write(s.encode("utf-8")); os.replace(p + ".tmp", p)
print("LF исправлен")
