"""22.11: запись об архиве признаков на флешке E: в CLAUDE.md."""
import os

p = r"D:\avitoTech\competition\CLAUDE.md"
s = open(p, "rb").read().decode("utf-8")
OLD = "  + `PYTHONPATH`, **сначала спросить пользователя**.\n"
NEW = OLD + ("- **Архив на флешке E: (22.11, exFAT 58 ГБ):** `E:\\avitoTech_archive\\feats\\` — признаки закрытых линий (cfv, extra1, trprod, istats2, past_nn*, fut, "
             "teach_far, popularity_*, cpop*, itemf, cprior, istlag, covis_seq, lead_stk, idvocab, nn_* — OOF стека), 30 ГБ; опись с sha256 — `MANIFEST.json`. "
             "Нужен старый признак — скопировать обратно в `D:\\avitoTech\\feats\\<имя>`. На E: лежат и личные файлы пользователя — их не трогать.\n")
assert s.count(OLD) == 1, s.count(OLD)
s = s.replace(OLD, NEW)
assert not [c for c in s if ord(c) < 32 and c not in "\n\r"]
open(p + ".tmp", "wb").write(s.encode("utf-8"))
os.replace(p + ".tmp", p)
print("ok")
