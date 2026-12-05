"""19.11: очередь на ~20 ч, чтобы GPU не простаивал (18.11 простоял ~32 ч — очередь кончилась). Каждая задача — эксперимент и член ансамбля.
091 трансформер GELU + канал (H10; val3 +0.0004 на 1 сиде), s65 — судья K/R против s50_w48, s54, s56.
092 pair 12 эп. + канал, --max-tokens 6000 (H07: вдвое больше шагов), s66 — судья K/R против s55, s57.
093 трансформер + канал на всех 512 файлах, s67 (второй сид к s62) — член ансамбля.
094 pair 12 эп. + канал на всех 512 файлах, s68 (второй сид к s61) — член ансамбля.
Рецепт 093/094 пересмотреть по итогам 090 (pair e16) и 091 (GELU), пока они не стартовали. CRLF, ASCII, атомарная запись."""
import os

T = r"D:\avitoTech\competition\tasks"


def make(src, old_task, old_run, old_seed, new_task, new_run, new_seed, extra, rem):
    b = open(os.path.join(T, src), "rb").read().decode("ascii")
    lines = b.split("\r\n")
    assert lines[1].startswith("REM "), lines[1]
    lines[1] = "REM " + rem
    b = "\r\n".join(lines)
    key = f"--seed {old_seed} "
    assert b.count(key) == 1 and b.count("--fp32-sim ") == 1
    b = b.replace(key, f"--seed {new_seed} ").replace("--fp32-sim ", "--fp32-sim " + (extra + " " if extra else ""))
    b = b.replace(old_task, new_task).replace(old_run, new_run)
    assert old_run not in b and f"tasks\\{new_task}.done" in b
    assert all(ord(ch) >= 32 or ch in "\r\n" for ch in b)
    p = os.path.join(T, new_task + ".bat")
    assert not os.path.exists(p), p
    with open(p + ".tmp", "wb") as fh:
        fh.write(b.encode("ascii"))
    os.replace(p + ".tmp", p)
    print("----", p)
    print(b)


make("088d_nn_cv_lead_s54.bat", "088d_nn_cv_lead_s54", "nn_cv_lead_s54", 54, "091_nn_cv_lead_gelu_s65", "nn_cv_lead_gelu_s65", 65, "--act gelu",
     "19.11 near transformer + tower + lead, GELU (H10), seed 65, 12 ep (~4 h); judge K/R vs s50_w48, s54, s56")
make("088j_nn_pair12_lead_e12_s57.bat", "088j_nn_pair12_lead_e12_s57", "nn_pair12_lead_e12_s57", 57, "092_nn_pair12_lead_e12_mt6k_s66",
     "nn_pair12_lead_e12_mt6k_s66", 66, "--max-tokens 6000", "19.11 near pair + tower + lead, 12 ep, max-tokens 6000 (H07, twice the steps), seed 66 (~4.5 h); judge K/R vs s55, s57")
make("089a_nn_cv_lead_all_s62.bat", "089a_nn_cv_lead_all_s62", "nn_cv_lead_all_s62", 62, "093_nn_cv_lead_all_s67", "nn_cv_lead_all_s67", 67, "",
     "19.11 transformer + tower + lead, 12 ep, all 512 files, seed 67 (~4.2 h): second all-files transformer")
make("089_nn_pair12_lead_e12_all_s61.bat", "089_nn_pair12_lead_e12_all_s61", "nn_pair12_lead_e12_all_s61", 61, "094_nn_pair12_lead_e12_all_s68",
     "nn_pair12_lead_e12_all_s68", 68, "", "19.11 pair + tower + lead, 12 ep, all 512 files, seed 68 (~3.6 h): second all-files pair")
