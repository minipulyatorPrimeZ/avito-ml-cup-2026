"""Копирует пробы и судей из D:\avitoTech\tmp (*.py и fable\*.py) в probes\ репозитория — чтобы они версионировались.
Рабочие копии остаются в D:\avitoTech\tmp (на них ссылаются задачи и хроника); probes\ — их снимок. Запускать перед коммитом.
Копирует только новые и изменённые файлы; файлы, исчезнувшие из tmp, не удаляет, а перечисляет."""
import os
import shutil
import filecmp

SRC = r"D:\avitoTech\tmp"
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes")
SUBDIRS = ["", "fable"]
MAX_BYTES = 2_000_000  # код, а не данные

new = changed = same = 0
gone = []
for sub in SUBDIRS:
    s_dir, d_dir = os.path.join(SRC, sub), os.path.join(DST, sub)
    os.makedirs(d_dir, exist_ok=True)
    src_names = {f for f in os.listdir(s_dir) if f.endswith(".py") and os.path.isfile(os.path.join(s_dir, f))}
    dst_names = set(os.listdir(d_dir))
    for f in sorted(src_names):
        if not sub and f not in dst_names:
            # One-off writers and platform analyses are outside the versioned probe snapshot.
            if f.startswith(("note_", "rec_", "fix_", "add_sub")) or f in {"gap_predict.py", "lead_pub_est.py"}:
                continue
        s, d = os.path.join(s_dir, f), os.path.join(d_dir, f)
        if os.path.getsize(s) > MAX_BYTES:
            print("пропущен (большой):", s)
            continue
        if not os.path.exists(d):
            new += 1
        elif filecmp.cmp(s, d, shallow=False):
            same += 1
            continue
        else:
            changed += 1
        shutil.copy2(s, d)
    gone += [os.path.join(sub, f) for f in os.listdir(d_dir) if f.endswith(".py") and f not in src_names]
print(f"probes: новых {new}, изменённых {changed}, без изменений {same}")
if gone:
    print("нет в tmp (оставлены в probes):", ", ".join(gone[:20]), "..." if len(gone) > 20 else "")
