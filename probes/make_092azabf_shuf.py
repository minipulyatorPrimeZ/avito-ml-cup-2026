"""21.11: контроль механизма головы ранкера (предложение красной команды): та же дальняя сеть, голова с целью — случайная перестановка внутри ленты
на каждом шаге (--aux-shuffle; плотный градиент без знания ранкера), s21. Вместе с far_imlp (голова) и far_nohead (без головы) разводит
«знание ранкера» и «плотность / регуляризация». Порядок: '092azabe' (wcat s22) < '092azabf' < '092azac'. Шаблон — 092azaa_far_futin.bat."""
import os

T = r"D:\avitoTech\competition\tasks"
CRLF = "\r\n"
src = open(os.path.join(T, "092azaa_far_futin.bat"), "rb").read().decode("ascii")
FUTCHK = r"if not exist D:\avitoTech\feats\fut\DONE (echo features not ready >> runs_far_futin.log & goto :eof)" + CRLF
assert src.count(FUTCHK) == 1 and src.count("--fut-in --seed 21") == 1

task, run = "092azabf_far_shufhead", "far_shufhead"
lines = src.split(CRLF)
lines[1] = ("REM 21.11 mechanism control: ranker head trained on a RANDOM permutation inside the feed each step (--aux-shuffle: dense gradient without "
            "ranker knowledge), seed 21, 3 ep (~1.1 h); compare with far_imlp (head) and far_nohead (no head); judge j_far_trim.py + val2 + far val")
body = CRLF.join(lines[2:]).replace(FUTCHK, "").replace("092azaa_far_futin", task).replace("far_futin", run)
body = body.replace("--fut-in --seed 21", "--aux-shuffle --seed 21")
assert "futin" not in body and "fut-in" not in body and body.count(run) >= 9 and "--aux-pos 1.0 --aux-tau 3" in body and "--aux-shuffle" in body
s = CRLF.join(lines[:2]) + CRLF + body
assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace(CRLF, "")
assert (chr(92) + "r" + chr(92) + "n") not in s
p = os.path.join(T, task + ".bat")
with open(p + ".tmp", "wb") as fh:
    fh.write(s.encode("ascii"))
os.replace(p + ".tmp", p)
print(s)
