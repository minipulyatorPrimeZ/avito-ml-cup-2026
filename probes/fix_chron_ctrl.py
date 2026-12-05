"""Чинит CHRONICLE.md: следы схлопнутых обратных косых в путях (\a \f \v \t \r \n стали управляющими символами), CRLF → LF."""
import os
import re

p = r"D:\avitoTech\competition\CHRONICLE.md"
s = open(p, "rb").read().decode("utf-8").replace("\r\n", "\n")
n0 = len(s)
s = s.replace("\x07", "\\a").replace("\x0c", "\\f").replace("\x0b", "\\v").replace("\t", "\\t")
s, k1 = re.subn(r"(feats|runs)\n(n_)", r"\1\\n\2", s)
s, k2 = re.subn(r"\\tmp\n(un_)", r"\\tmp\\r\1", s)
print("исправлено переводов строк в путях:", k1, k2)
bad = [i for i, ch in enumerate(s) if ord(ch) < 32 and ch != "\n"]
assert not bad, [repr(s[i - 10:i + 10]) for i in bad[:5]]
for m in re.finditer(r"vitoTech", s):
    pass
print("примеры:", [s[m.start() - 3:m.start() + 20] for m in list(re.finditer(r"vitoTech", s))[:4]])
tmp = p + ".tmp"
with open(tmp, "wb") as fh:
    fh.write(s.encode("utf-8"))
os.replace(tmp, p)
print("длина", n0, "->", len(s))
