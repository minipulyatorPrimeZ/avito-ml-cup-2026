"""Что из старого CLAUDE.md не упомянуто в новом: флаги, скрипты, папки признаков, .bat, имена запусков (с числом упоминаний в старом)."""
import re
from collections import Counter

old = open(r"D:\avitoTech\competition\CLAUDE.md", encoding="utf-8").read()
new = open(r"D:\avitoTech\competition\CLAUDE_new.md", encoding="utf-8").read()
pats = {
    "флаги": r"--[a-z][a-z0-9-]+",
    "скрипты .py": r"[A-Za-z0-9_]+\.py",
    ".bat": r"[A-Za-z0-9_]+\.bat",
    "папки feats": r"feats[\\/][A-Za-z0-9_.]+",
    "запуски": r"\b(?:nn|far|eq|tr|near|cv|cb|blend|lgb)_[A-Za-z0-9_]+",
}
for nm, p in pats.items():
    co = Counter(re.findall(p, old))
    miss = [(k, v) for k, v in co.most_common() if k not in new]
    print(f"== {nm}: в старом {len(co)}, нет в новом {len(miss)}")
    print("   " + ", ".join(f"{k}({v})" for k, v in miss[:80]))
print(len(old.encode("utf-8")), len(new.encode("utf-8")))
