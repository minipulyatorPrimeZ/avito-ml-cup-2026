import os
import shutil

d = r"D:\avitoTech\competition"
old = open(os.path.join(d, "CLAUDE.md"), encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in old else "\n"
shutil.copy(os.path.join(d, "CLAUDE.md"), r"D:\avitoTech\tmp\CLAUDE_full_1114_backup.md")
head = ("# ХРОНИКА: полная версия CLAUDE.md до 14.11.2026 (сжата в CLAUDE.md). Здесь все эксперименты с числами;" + nl +
        "# искать через Grep по имени запуска, флагу или скрипту. Новые подробные итоги дописывать в конец." + nl + nl)
tmp = os.path.join(d, "CHRONICLE.md.tmp")
open(tmp, "w", encoding="utf-8", newline="").write(head + old)
os.replace(tmp, os.path.join(d, "CHRONICLE.md"))
new = open(os.path.join(d, "CLAUDE_new.md"), encoding="utf-8").read()
new = new.replace("\r\n", "\n").replace("\n", nl)
tmp = os.path.join(d, "CLAUDE.md.tmp")
open(tmp, "w", encoding="utf-8", newline="").write(new)
os.replace(tmp, os.path.join(d, "CLAUDE.md"))
os.remove(os.path.join(d, "CLAUDE_new.md"))
print(len(old.encode("utf-8")), len(new.encode("utf-8")), os.path.getsize(os.path.join(d, "CHRONICLE.md")))
