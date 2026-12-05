"""21.11 03:40: H15 подтверждён по записанному порогу на 6 эп. (дальний val +0.0013, K-far +0.0004 2.2σ, val2 +0.0008) -> ближние сети с каналом
и учителем-отборщиком: 092aza pair e16 + ret (s71; база s64, s69), 092azb трансформер ReLU + ret (s72; база s50, s54, s56).
Встают после 092az (идёт) и до 092b: dir /on — '092az_' < '092aza' < '092azb' < '092b_'."""
import os

T = r"D:\avitoTech\competition\tasks"


def write(path, s):
    assert not [c for c in s if ord(c) < 32 and c not in "\r\n"] and all(ord(c) < 128 for c in s) and "\n" not in s.replace("\r\n", "")
    with open(path + ".tmp", "wb") as fh:
        fh.write(s.encode("ascii"))
    os.replace(path + ".tmp", path)
    print("====", os.path.basename(path))
    print(s)


def make(src_task, src_run, src_seed, task, run, seed, rem):
    src = open(os.path.join(T, src_task + ".bat"), "rb").read().decode("ascii")
    lines = src.split("\r\n")
    lines[1] = rem
    body = "\r\n".join(lines[2:])
    assert body.count(f"--seed {src_seed} ") == 1 and body.count("--fp32-sim") == 1
    body = body.replace(src_task, task).replace(src_run, run).replace(f"--seed {src_seed} ", f"--seed {seed} ")
    body = body.replace("--fp32-sim", "--fp32-sim --aux-ret 0.5 --ret-feat")
    assert src_run not in body and body.count(run) >= 6 and body.count(task) == 1, body
    write(os.path.join(T, task + ".bat"), "\r\n".join(lines[:2]) + "\r\n" + body)


make("095_nn_pair12_lead_e16_s69", "nn_pair12_lead_e16_s69", 69,
     "092aza_nn_pair12_lead_ret_e16_s71", "nn_pair12_lead_ret_e16_s71", 71,
     "REM 21.11 H15 near: pair + tower + lead + retriever teacher (--aux-ret 0.5 --ret-feat), 16 ep, seed 71 (~5 h); judge K/R/val vs pair e16 s64 (+ s69)")
make("088a_nn_cv_lead_s50", "nn_cv_lead_s50", 50,
     "092azb_nn_cv_lead_ret_s72", "nn_cv_lead_ret_s72", 72,
     "REM 21.11 H15 near: transformer ReLU + tower + lead + retriever teacher (--aux-ret 0.5 --ret-feat), 12 ep, seed 72 (~5 h); judge K/R/val vs s50, s54, s56")
