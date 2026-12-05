"""02.12: корень признаков nn_rank.py из переменной окружения AVITO_FEATS (по умолчанию D:\\avitoTech\\feats — поведение дома не меняется).
Нужен для запуска на арендованной Linux-машине. Копия до правки — D:\\avitoTech\\tmp\\nn_rank_backup_0212b.py."""
import os
import re
import shutil

P = r"D:\avitoTech\competition\nn_rank.py"
B = r"D:\avitoTech\tmp\nn_rank_backup_0212b.py"
s = open(P, "rb").read().decode("utf-8")
assert "AVITO_FEATS" not in s
if not os.path.exists(B):
    shutil.copy2(P, B)
anchor = 'POP = {}          # split -> (log(cand_count + 0.5)'
assert s.count(anchor) == 1
s = s.replace(anchor, 'FEATS_ROOT = Path(os.environ.get("AVITO_FEATS", r"D:\\avitoTech\\feats"))  # 02.12: корень признаков (аренда: AVITO_FEATS)\n' + anchor)
n0 = s.count('Path(r"D:\\avitoTech\\feats')
s, n1 = re.subn(r'Path\(r"D:\\avitoTech\\feats\\([^"]+)"\)', lambda m: 'FEATS_ROOT / "' + m.group(1).replace("\\", "/") + '"', s)
s, n2 = re.subn(r'Path\(r"D:\\avitoTech\\feats"\)', "FEATS_ROOT", s)
print("было", n0, "заменено", n1, "+", n2)
assert n0 == n1 + n2
assert 'Path(r"D:' not in s.replace('Path(os.environ.get("AVITO_FEATS", r"D:\\avitoTech\\feats"))', "")
open(P + ".tmp", "wb").write(s.encode("utf-8"))
os.replace(P + ".tmp", P)
print("ok")
