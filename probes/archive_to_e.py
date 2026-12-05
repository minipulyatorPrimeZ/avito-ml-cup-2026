"""22.11: перенос признаков закрытых линий с D: на флешку E: (exFAT) — освободить место.
Каждый файл: копия кусками с sha256 источника -> fsync -> перечитать копию и сверить sha256 и размер -> только тогда удалить оригинал.
Опись: E:\\avitoTech_archive\\MANIFEST.json (+ README.txt). Повторный запуск продолжает (уже перенесённые файлы пропускаются)."""
import hashlib
import json
import os
import sys
import time

SRC = r"D:\avitoTech\feats"
DST = r"E:\avitoTech_archive\feats"
ITEMS = ["cfv", "extra1", "trprod", "istats2.npz", "past_nn_nanbug", "past_nn", "fut", "teach_far",
         "popularity_val.npz", "popularity_train.npz", "popularity_test.npz", "cpop.npz", "cpop", "itemf.npz", "cprior",
         "istlag", "covis_seq", "lead_stk", "idvocab.npz",
         "nn_cv_e12", "nn_cv_e16", "nn_cv_e8", "nn_e12s3", "nn_e12s4", "nn_e8b", "nn_full", "nn_oof", "nn_pair12",
         "nn_pair12s33", "nn_pair24", "nn_quick", "nn_s36", "nn_s37", "nn_s38", "nn_s39"]
KEEP = {"istats.npz", "covis_pair", "covis_nn", "covis", "train", "val", "test", "lead", "lead_rnd", "rnd.npz", "distill", "dw.npz"}
assert not (set(ITEMS) & KEEP)
CH = 16 << 20
MAN = r"E:\avitoTech_archive\MANIFEST.json"
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:6.0f}s] {s}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(CH)
            if not b:
                return h.hexdigest()
            h.update(b)


def files_of(item):
    p = os.path.join(SRC, item)
    if os.path.isfile(p):
        return [p]
    out = []
    for root, _, fs in os.walk(p):
        out += [os.path.join(root, f) for f in fs]
    return sorted(out)


man = json.load(open(MAN, encoding="utf-8")) if os.path.exists(MAN) else {}
total = sum(os.path.getsize(f) for it in ITEMS if os.path.exists(os.path.join(SRC, it)) for f in files_of(it))
log(f"к переносу {total / 2**30:.1f} ГБ")
done_b = 0
t_hb = time.time()
for it in ITEMS:
    if not os.path.exists(os.path.join(SRC, it)):
        log(f"{it}: нет на D: (уже перенесён?) — пропуск")
        continue
    for f in files_of(it):
        rel = os.path.relpath(f, SRC)
        d = os.path.join(DST, rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        n = os.path.getsize(f)
        h = hashlib.sha256()
        with open(f, "rb") as fi, open(d + ".tmp", "wb") as fo:
            while True:
                b = fi.read(CH)
                if not b:
                    break
                h.update(b)
                fo.write(b)
                done_b += len(b)
                if time.time() - t_hb > 60:
                    log(f"{done_b / 2**30:.1f} / {total / 2**30:.1f} ГБ, {done_b / 2**20 / (time.time() - T0):.0f} МБ/с; {rel}")
                    t_hb = time.time()
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(d + ".tmp", d)
        hs = h.hexdigest()
        if os.path.getsize(d) != n or sha(d) != hs:
            log(f"ОШИБКА сверки: {rel} — оригинал НЕ удалён, стоп")
            sys.exit(1)
        man[rel.replace("\\", "/")] = {"size": n, "sha256": hs}
        with open(MAN + ".tmp", "w", encoding="utf-8") as fm:
            json.dump(man, fm, ensure_ascii=False, indent=0)
        os.replace(MAN + ".tmp", MAN)
        os.remove(f)
    p = os.path.join(SRC, it)
    if os.path.isdir(p):
        for root, dirs, fs in os.walk(p, topdown=False):
            assert not fs, (root, fs)
            os.rmdir(root)
    log(f"{it}: перенесён")
with open(r"E:\avitoTech_archive\README.txt", "w", encoding="utf-8") as fr:
    fr.write("Avito ML Cup 2026: архив признаков закрытых линий, перенесён с D:\\avitoTech\\feats 22.11.2026.\n"
             "Вернуть: скопировать папку feats\\<имя> обратно в D:\\avitoTech\\feats\\<имя>. MANIFEST.json — размеры и sha256 каждого файла.\n")
log(f"ГОТОВО: перенесено {done_b / 2**30:.1f} ГБ, файлов в описи {len(man)}")
