"""Починка пути по умолчанию --lead-dir в nn_rank.py (heredoc превратил \\a и \\f в управляющие символы)."""
p = r"D:\avitoTech\competition\nn_rank.py"
s = open(p, encoding="utf-8").read()
bad = "D:\x07vitoTech\x0ceats\\lead"
good = r"D:\avitoTech\feats\lead"
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, good)
assert all(ord(ch) >= 32 or ch in "\r\n\t" for ch in s), "остались управляющие символы"
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
