"""Починка пути lead_rnd в 26_lead.py (heredoc превратил \\a и \\f в управляющие символы)."""
p = r"D:\avitoTech\competition\26_lead.py"
s = open(p, encoding="utf-8").read()
bad = "D:\x07vitoTech\x0ceats\\lead_rnd"
good = r"D:\avitoTech\feats\lead_rnd"
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
assert all(ord(ch) >= 32 or ch in "\r\n\t" for ch in s), "остались управляющие символы"
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
