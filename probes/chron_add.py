"""Дописать абзац в CHRONICLE.md: текст берётся из файла-аргумента (UTF-8), LF, атомарно."""
import os
import sys

p = r"D:\avitoTech\competition\CHRONICLE.md"
add = open(sys.argv[1], encoding="utf-8").read().strip("\n")
s = open(p, "rb").read().decode("utf-8")
assert "\r" not in s
bad = [ch for ch in add if ord(ch) < 32 and ch != "\n"]
assert not bad, bad
tmp = p + ".tmp"
with open(tmp, "wb") as fh:
    fh.write((s.rstrip("\n") + "\n" + add + "\n").encode("utf-8"))
os.replace(tmp, p)
print("дописано", len(add), "символов")
