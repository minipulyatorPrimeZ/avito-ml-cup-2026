import os
TAB = b"%FEATS%" + bytes([9]) + b"rain"
GOOD = b"%FEATS%" + bytes([92]) + b"train"
for f in ["030_nn_aux_e12", "040_nn_hl2_e8", "050_nn_l3_e8"]:
    p = os.path.join(r"D:\avitoTech\competition\tasks", f + ".bat")
    b = open(p, "rb").read()
    print(f, "tab occurrences:", b.count(TAB), "good:", b.count(GOOD))
    if b.count(TAB):
        b2 = b.replace(TAB, GOOD)
        open(p + ".tmp", "wb").write(b2)
        os.replace(p + ".tmp", p)
        print("   after:", open(p, "rb").read().count(GOOD), "good,", open(p, "rb").read().count(TAB), "tab")
