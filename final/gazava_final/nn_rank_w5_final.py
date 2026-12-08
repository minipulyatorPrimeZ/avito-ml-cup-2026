#!/usr/bin/env python3
"""
Avito ML Cup 2026 — нейросетевой ранкер (для GPU).

Идея: кандидаты ленты "смотрят" на всю историю пользователя (до 256 событий) через
cross-attention и друг на друга через self-attention. Плюс явные сходства
(кандидат·пользователь, max/top5 сходство с историей), которые сеть получает на вход.

Позиционный сдвиг train снимается "двухбашенной" схемой (PAL):
  logit_train = relevance(кандидат, пользователь, история) + bias(pos)
На val/test используется только relevance. Лосс по умолчанию — listwise softmax.

Вход: сырые данные (не признаки из 02_features). Выход в формате, совместимом с
04_blend.py: <out>/val_pred.parquet и <out>/submission.parquet.

Примеры:
  # быстрая проверка (1/16 train, 1 эпоха)
  python final/gazava_final/nn_rank_w5_final.py train --data ./competition --out runs/nn_quick --train-every 16
  # полный train
  python final/gazava_final/nn_rank_w5_final.py train --data ./competition --out runs/nn1 --epochs 2
  # предсказания лучшего чекпойнта (делается и автоматически в конце train)
  python final/gazava_final/nn_rank_w5_final.py predict --data ./competition --out runs/nn1
"""
import argparse
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

import sys
_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "common.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from common import L, find_root, ndcg, parts

FEATS = ["f1", "f2", "f3", "f4", "f5"]
NSIM = 6
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# =============================================================================== data
def load_embeddings(data, split, ram):
    d = Path(data) / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    shape = tuple(meta["shape"])
    if ram:
        t = time.time()
        E = np.fromfile(d / "data.memmap", dtype=meta["dtype"]).reshape(shape)
        log(f"эмбеддинги {split} в RAM: {E.nbytes / 1e9:.1f} GB за {time.time() - t:.0f}s")
        return E
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=shape, order=meta.get("order", "C"))


FEATS_ROOT = Path(os.environ.get("AVITO_FEATS", "./feats"))  # корень признаков (переопределяется через AVITO_FEATS)
POP = {}          # split -> (log(cand_count + 0.5), log(hist_count + 0.5)) по item_id; заполняет load_pop
POP_DIR = FEATS_ROOT


def load_pop(data, split):
    """Частоты item среди кандидатов и в историях своей части датасета (из 02_features.py)."""
    if split in POP:
        return
    nfeeds = sum(pq.ParquetFile(f).metadata.num_rows for f in parts(data, split))
    z = np.load(POP_DIR / f"popularity_{split}.npz")
    POP[split] = tuple(np.log(z[k].astype(np.float32) * nfeeds + 0.5).astype(np.float32) for k in ("cand", "hist"))
    log(f"популярность {split}: {nfeeds:,} лент")


ISTAT = None      # статистики train по корзинам времени (10_itemstats.py); заполняет load_istat
ISTAT_PATH = FEATS_ROOT / "istats.npz"
IST_EVAL_WINDOW = 3  # окно istat для val/test: 3 = A+B+C (весь train); 2 = A+B (режим «дальний val», --day-max 8)
NIST = 8          # число признаков istat на кандидата
K_SM = 3.0        # сглаживание CTR


IST_LAG = False      # --ist-lag: строки train получают статистики с отставанием как на тесте (C -> только A, B -> нет)


def set_ist_lag(v):
    global IST_LAG
    IST_LAG = bool(v)
    if IST_LAG:
        log("istat с отставанием: строки C (дни 11-13) видят только A (дни 0-4, отставание 7-9 дней), строки B — нет статистик")


FP32_SIM = False   # --fp32-sim: матрицы cos кандидат x история считать в fp32 (под autocast einsum идёт в bf16)


def cos_matrix(cn, hn):
    if FP32_SIM:
        with torch.autocast(device_type=cn.device.type, enabled=False):
            return torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
    return torch.einsum("bmd,bhd->bmh", cn, hn)


def set_ist_eval_window(w):
    global IST_EVAL_WINDOW
    IST_EVAL_WINDOW = int(w)
    if IST_EVAL_WINDOW != 3:
        log(f"istat для val/test: окно {IST_EVAL_WINDOW} (1 = A, 2 = A+B, 3 = A+B+C)")


def load_istat():
    """Окна «прошлого»: 1 = A (для строк train из B), 2 = A+B (для C), 3 = A+B+C (для val/test); 0 = нет.
    Счётчики нормированы на объём окна (в единицах «весь train»), чтобы масштаб не зависел от длины окна."""
    global ISTAT
    if ISTAT is not None:
        return
    z = np.load(ISTAT_PATH)
    res = {}
    for key in ("item", "user"):
        parts_ = {b: [z[f"{key}_{s}_{b}"].astype(np.float32) for s in "nye"] for b in "ABC"}
        tot = {b: float(z[f"item_n_{b}"].sum()) for b in "ABC"}
        full = sum(tot.values())
        res[key] = {}
        for v, bs in [(1, "A"), (2, "AB"), (3, "ABC")]:
            n = sum(parts_[b][0] for b in bs)
            y = sum(parts_[b][1] for b in bs)
            e = sum(parts_[b][2] for b in bs)
            scale = full / sum(tot[b] for b in bs)
            res[key][v] = (n * scale, y * scale, np.log((y + K_SM) / (e + K_SM)).astype(np.float32))
    ISTAT = res
    log(f"istat: загружено {ISTAT_PATH}")


ISTAT2 = None     # 10b_itemstats2.py: популярность в историях + пользователь x категория, по корзинам
ISTAT2_PATH = FEATS_ROOT / "istats2.npz"
NIST2 = 5         # [log1p hist_item, log1p n_ucat, logCTR_ucat, ucat встречалась, z(log hist) в ленте (считается в forward)]


def load_istat2():
    global ISTAT2
    if ISTAT2 is not None:
        return
    z = np.load(ISTAT2_PATH)
    ev = z["hist_events"]
    hist = {b: z[f"hist_{b}"].astype(np.float32) for b in "ABC"}
    ucat = {b: [z[f"ucat_{s}_{b}"].astype(np.float32) for s in "nye"] for b in "ABC"}
    tot_ev = float(ev.sum())
    tot_imp = {b: float(ucat[b][0].sum()) for b in "ABC"}
    res = {"keys": z["ucat_keys"], "hist": {}, "ucat": {}}
    for v, bs in [(1, "A"), (2, "AB"), (3, "ABC")]:
        idx = ["ABC".index(b) for b in bs]
        res["hist"][v] = (sum(hist[b] for b in bs) * (tot_ev / sum(ev[i] for i in idx))).astype(np.float32)
        n = sum(ucat[b][0] for b in bs)
        y = sum(ucat[b][1] for b in bs)
        e = sum(ucat[b][2] for b in bs)
        sc = sum(tot_imp.values()) / sum(tot_imp[b] for b in bs)
        res["ucat"][v] = ((n * sc).astype(np.float32), np.log((y + K_SM) / (e + K_SM)).astype(np.float32))
    ISTAT2 = res
    log(f"istat2: загружено {ISTAT2_PATH}, пар пользователь x категория {len(res['keys']):,}")


ITEMF = None      # 11_itemf.py: item_id -> (f4, f5) — свойства товара; для событий ИСТОРИИ (у них f-признаков нет)
ITEMF_PATH = FEATS_ROOT / "itemf.npz"
NHF = 5           # [|f4-ср.ист|, |f5-ср.ист|, |f4-ср.10|, |f5-ср.10|, доля известных] — считается в forward


def load_itemf():
    global ITEMF
    if ITEMF is not None:
        return
    z = np.load(ITEMF_PATH)
    ITEMF = (z["f4"], z["f5"], z["n"] > 0)
    log(f"itemf: загружено {ITEMF_PATH}, товаров с f4/f5 {int(ITEMF[2].sum()):,}")


IDV = None        # 12_idvocab.py: отсортированные item_id частых товаров (>= 20 показов в train) для --idemb
IDV_PATH = FEATS_ROOT / "idvocab.npz"
IDEMB_DIM = 32


def load_idv():
    global IDV
    if IDV is not None:
        return
    IDV = np.load(IDV_PATH)["ids"].astype(np.int64)
    log(f"idvocab: загружено {IDV_PATH}, товаров {len(IDV):,}")


def idv_lookup(ids):
    """item_id -> индекс в таблице эмбеддингов (1..V), 0 = товара нет в словаре."""
    x = ids.astype(np.int64)
    j = np.minimum(np.searchsorted(IDV, x), len(IDV) - 1)
    return np.where(IDV[j] == x, j + 1, 0).astype(np.int64)


CPOP = None       # 13_cpop.py: популярность в своём периоде по опорной выборке чужих лент
CPOP_PATH = FEATS_ROOT / "cpop.npz"
NCPOP = 5         # [log1p ch, log1p cc, ch>0, z(log1p ch) в ленте, z(log1p cc) в ленте] — z считаются в forward


def load_cpop():
    global CPOP
    if CPOP is not None:
        return
    z = np.load(CPOP_PATH)
    n_tbl = sum(1 for k in z.files if k.startswith("tbl_keys_"))
    CPOP = {"tables": [(z[f"tbl_keys_{k}"].astype(np.int64), z[f"tbl_ch_{k}"].astype(np.float32), z[f"tbl_cc_{k}"].astype(np.float32))
                       for k in range(n_tbl)],
            "train_tbl": z["train_tbl"], "val_tbl": int(z["val_tbl"][0]), "test_tbl": int(z["test_tbl"][0]),
            "test_ref": np.sort(z["test_ref"].astype(np.int64))}
    log(f"cpop: загружено {CPOP_PATH}, таблиц {n_tbl}")


COVIS = False     # 16_covis.py: совместная встречаемость товаров в историях train (флаг --covis)
COVIS_DIR = FEATS_ROOT / "covis_nn"
NCV = 4           # [log1p(1000 cv30), log1p(1000 cv256), log1p(nU), индекс есть] + 2 z-score в ленте (в forward)


COVIS_PAIR = False    # 19_covis_pair.py: covis для каждой пары (кандидат, событие истории); вход --arch pair
COVIS_PAIR_DIR = FEATS_ROOT / "covis_pair"


COVIS_SEQ = False     # 19b_covis_seq.py: последовательный covis (соседство в чужих историях на 1–2 / 3–8 позиций), флаг --covis-seq
COVIS_SEQ_DIR = FEATS_ROOT / "covis_seq"
NSEQ = 3              # c_seq: log1p сумм near (вся история), far (вся), near (10 последних); в forward ещё z-score near в ленте


CFV = None        # 28_cfvec.py: CF-векторы товаров по корзинам {1: P1, 2: P2, 3: P3} -> (ids, vec float16, lnu float16); флаг --cfv
CFV_DIR = FEATS_ROOT / "cfv"
NCFV = 9          # признаки кандидата из CF-сходств с историей (в forward)


def load_cfv():
    global CFV
    if CFV is None:
        cf = {}
        for v in (1, 2, 3):
            p = CFV_DIR / f"P{v}.npz"
            if p.exists():
                z = np.load(p)
                cf[v] = (z["ids"].astype(np.int64), z["vec"], z["lnu"].astype(np.float32))
        assert cf, f"нет {CFV_DIR}: сначала 28_cfvec.py"
        CFV = cf
        log(f"cfv: корзины {sorted(CFV)} из {CFV_DIR}, размерность {next(iter(CFV.values()))[1].shape[1]}, "
            f"товаров {', '.join(f'P{v} {len(CFV[v][0]):,}' for v in sorted(CFV))}")


def cfv_lookup(win, ids):
    """win — корзина каждой строки (0 — индекса нет), ids — item_id -> (vec [n, D] float16, has [n] bool, lnu [n] float32)"""
    D = next(iter(CFV.values()))[1].shape[1]
    vec = np.zeros((len(ids), D), np.float16)
    has = np.zeros(len(ids), bool)
    lnu = np.zeros(len(ids), np.float32)
    for v in np.unique(win):
        if v == 0:
            continue
        assert int(v) in CFV, f"cfv: нет корзины P{int(v)}"
        keys, vv, ll = CFV[int(v)]
        mk = np.nonzero(win == v)[0]
        x = ids[mk].astype(np.int64)
        j = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
        hit = keys[j] == x
        mh = mk[hit]
        jh = j[hit]
        vec[mh] = vv[jh]
        has[mh] = True
        lnu[mh] = ll[jh]
    return vec, has, lnu


def load_covis_seq():
    global COVIS_SEQ
    if not COVIS_SEQ:
        assert (COVIS_SEQ_DIR / "DONE").exists() or COVIS_SEQ_DIR.exists(), f"нет {COVIS_SEQ_DIR} — сначала 19b_covis_seq.py"
        COVIS_SEQ = True
        log(f"covis_seq: {COVIS_SEQ_DIR}")


def load_covis_pair():
    global COVIS_PAIR
    if not COVIS_PAIR:
        assert (COVIS_PAIR_DIR / "DONE").exists(), f"нет {COVIS_PAIR_DIR / 'DONE'} — сначала 19_covis_pair.py"
        COVIS_PAIR = True
        log(f"covis_pair: {COVIS_PAIR_DIR}")


def load_covis():
    global COVIS
    if not COVIS:
        assert (COVIS_DIR / "DONE").exists(), f"нет {COVIS_DIR / 'DONE'} — сначала 16_covis.py"
        COVIS = True
        log(f"covis: признаки из {COVIS_DIR}")


PAST = False      # 25_past.py: прошлые показы тому же пользователю в его более ранних лентах train (флаг --past)
PAST_DIR = FEATS_ROOT / "past_nn"
NPAST = 12        # см. 25_past.py; в forward ещё 2 z-score в ленте (max cos с пролистанными / с кликнутыми)


def load_past():
    global PAST
    if not PAST:
        assert (PAST_DIR / "DONE").exists(), f"нет {PAST_DIR / 'DONE'} — сначала 25_past.py"
        PAST = True
        log(f"past: признаки из {PAST_DIR}")


LEAD = False      # 26_lead.py: будущие показы товара в лентах ДРУГИХ пользователей (флаг --lead; разрешено организаторами)
LEAD_DIR = FEATS_ROOT / "lead"
LEAD_W = np.array([2.0, 6.0, 24.0, 48.0, 96.0], np.float32)    # окна, часов (как W в 26_lead.py)
NLEAD = 6         # [есть показ в окне, log1p n, 10·Δf5 первого, log1p ч до первого, 10·Δf5 последнего в окне, log1p(окно)/5]; + 2 z-score в forward
LEAD_HMAX = 96.0  # обучение: окно будущего ленты ~ U(0, 96 ч), не больше доступного; оценка: всё доступное (до 96 ч)
LEAD_VAL = "day"  # val: day — до конца своего дня (как последний день привата); full — 96 ч (поток val ∪ test с пропусками дней)
LEAD_CAP = None   # только оценка (eval_val2 --lead-cap K): будущее не дальше конца (свой день + K); эмуляция дней привата на val2
LEAD_ROUND_UP = 0.0  # 06.12, только оценка: > 0 — окно канала округляется вверх, не выше этого числа часов (48 / 96); 0 — как раньше (вниз)
VAL_FOLD = None      # 05.12 (--ft-val-fold k --ft-val-nfold n): (k, n) — val делится на фолды по пользователю
LEAD_FIXWIN = False  # 02.12 (--lead-fixwin): окно будущего ленты = U(0, 96 ч) по хешу feed_id — одинаково при обучении, у учителя (27_teacher) и в каждой эпохе
LEAD_FIXWIN_ALL = False  # 27_teacher.py --lead-fixwin: то же окно и при предсказании учителя на train
LEAD_OFF = False  # только оценка: окно будущего = 0 у всех лент (признаки канала нулевые) — разложение эффекта канала
LEAD_NOFUT = False  # только оценка: окно как обычно, но будущих показов нет ни у одной строки (обычное состояние строк привата)
LEAD_DROP = 0.0   # обучение (--lead-drop p): с вероятностью p окно ленты = 0 — сеть учится работать без будущего (трансформер с каналом терял честное качество)
CF_DROP = 0.0     # обучение (--cf-drop p, DropoutNet): у доли p кандидатов covis/istat товара/парный covis заменяются значениями «холодного» товара

TTH = False       # 08.12 (--tth K): подмешивать aux-hist псевдо-ленты из val+test K раз/эпоху (метки val обнулены)


HIST_NOEMB = False  # 05.12 (--hist-noemb): события истории без эмбеддинга (14% событий, 21% действий кроме клика) не выбрасывать
XIN = None        # 05.12 (--xin DIR, J7): доп. входы кандидата — DIR/<split>/<часть>.npy (float16, строки части по порядку; уже
XIN_DIR = None    # преобразованы и нормированы по train, xin_prep.py) + DIR/meta.json со списком столбцов; в сеть — значение и z-score в ленте


def load_xin(path):
    global XIN, XIN_DIR
    path = Path(path)
    if not path.exists():   # чекпойнт с другой машины — та же папка под FEATS_ROOT
        alt = FEATS_ROOT / str(path).replace("\\", "/").rstrip("/").split("/")[-1]
        if alt.exists():
            path = alt
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    XIN, XIN_DIR = meta, path
    cols = meta["cols"]
    log(f"xin: {len(cols)} доп. входов кандидата из {path}: {', '.join(cols[:12])}{' …' if len(cols) > 12 else ''}")
    return len(cols)


def load_lead():
    global LEAD
    if not LEAD:
        assert LEAD_DIR.exists(), f"нет {LEAD_DIR} — сначала 26_lead.py"
        if not (LEAD_DIR / "DONE").exists():
            log(f"lead: нет {LEAD_DIR / 'DONE'} — построение не закончено, отсутствующий файл признаков будет ошибкой")
        LEAD = True
        log(f"lead: признаки из {LEAD_DIR}, val-окно {LEAD_VAL}")


def lead_avail(ts, split):
    """Сколько часов будущего доступно ленте до конца непрерывного куска данных (как у ленты test до конца 29.09)."""
    d = (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702
    if split == "train":                       # train (и val2): куски дней 0–8 и 11–13
        end_day = np.where(d <= 8, 8, 13)
        if LEAD_CAP is not None:
            end_day = np.minimum(end_day, d + LEAD_CAP)
    elif split == "val":
        end_day = d if LEAD_VAL == "day" else d + 1000
    else:                                      # test: до конца 29.09 (день 23)
        end_day = np.full_like(d, 23)
    end = (end_day + 20702 + 1) * 86400 - 3 * 3600
    return np.clip((end - ts.astype(np.int64)) / 3600.0, 0.0, 1e4).astype(np.float32)


def user_parity(u):
    """Та же чётность, что в 13_cpop.py: строка train смотрит в выборку пользователей ДРУГОЙ чётности."""
    u = np.asarray(u).astype(np.uint64)
    return ((((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) >> np.uint64(7)) & np.uint64(1)).astype(np.int64)


DW = None         # 15_domain_weights.py: вес ленты train = доля её ячейки (история x длина ленты) в test / в train
DW_PATH = FEATS_ROOT / "dw.npz"


RND = None        # 18_rand_weights.py: вероятность, что лента train показана в случайном порядке (как val/test)
RND_PATH = FEATS_ROOT / "rnd.npz"
FUT = None        # 23_fut.py: цель «будущего намерения» (max cos кандидата с событиями пользователя после ленты); только train
FUT_DIR = FEATS_ROOT / "fut"
FUT_COL = 0       # 0 = все новые события, 1 = без 5 самых ранних (после клика)
FUT_IN = None     # --fut-in (21.11, H16 LUPI): те же max cos как привилегированный ВХОД учителя — только при обучении; на оценке нули
FUT_IN_DAY_MAX = -1
FUT_IN_EVAL = False  # только диагностика: давать привилегированный вход и в режиме eval
FUT_DAY_MAX = -1  # дальний режим: цель только если следующая лента тоже в днях обучения


TEACH = None      # 27_teacher.py: мягкая цель — сумма z-score учителей по кандидатам файла train (--distill); только train
TEACH_DIR = None
TEACH_A = 1.0     # масштаб логита учителя: logit = a * zsum (логистическая калибровка на val)


def load_teach(path):
    global TEACH, TEACH_DIR, TEACH_A
    path = Path(path)
    assert (path / "DONE").exists(), f"нет {path / 'DONE'} — сначала 27_teacher.py"
    meta = json.loads((path / "meta.json").read_text())
    TEACH, TEACH_DIR, TEACH_A = True, path, float(meta["a"])
    log(f"distill: учителя {meta['runs']}, a = {TEACH_A:.4f}, папка {path}")


def load_fut(col, day_max):
    global FUT, FUT_COL, FUT_DAY_MAX
    assert (FUT_DIR / "DONE").exists(), f"нет {FUT_DIR / 'DONE'} — сначала 23_fut.py"
    FUT, FUT_COL, FUT_DAY_MAX = True, int(col), int(day_max)
    log(f"fut: цель из {FUT_DIR}, столбец {FUT_COL} ({'все новые события' if FUT_COL == 0 else 'без 5 ранних'}), день следующей ленты <= {FUT_DAY_MAX}")


def load_fut_in(day_max):
    global FUT_IN, FUT_IN_DAY_MAX
    assert (FUT_DIR / "DONE").exists(), f"нет {FUT_DIR / 'DONE'} — сначала 23_fut.py"
    FUT_IN, FUT_IN_DAY_MAX = True, int(day_max)
    log(f"fut-in: привилегированный вход (max cos с событиями после ленты) из {FUT_DIR}, день следующей ленты <= {FUT_IN_DAY_MAX}; на оценке — нули")


def load_rnd():
    global RND
    if RND is not None:
        return
    z = np.load(RND_PATH)
    RND = (z["feed_id"], z["q"].astype(np.float32))
    log(f"rnd: загружено {RND_PATH}, средняя вероятность случайной ленты {float(RND[1].mean()):.3f}")


def load_dw():
    global DW
    if DW is not None:
        return
    z = np.load(DW_PATH)
    DW = (z["h_bins"], z["n_bins"], z["w"].astype(np.float32))
    log(f"dw: загружено {DW_PATH}, веса {float(DW[2].min()):.2f}..{float(DW[2].max()):.2f}")


def day_bucket(ts):
    d = (ts.astype(np.int64) + 3 * 3600) // 86400 - 20702          # день 0 = 06.09 (МСК)
    return np.digitize(d, [5, 9])                                  # 0 = A, 1 = B, 2 = C


def istat_lookup(table, ids):
    n, y, lr = table
    m = (ids >= 0) & (ids < len(n))
    j = np.where(m, ids, 0)
    nn_, yy, ll = n[j], y[j], lr[j]
    nn_[~m], yy[~m], ll[~m] = 0, 0, 0
    return nn_, yy, ll


def pop_lookup(arr, ids):
    out = np.full(len(ids), np.log(0.5), np.float32)
    m = (ids >= 0) & (ids < len(arr))
    out[m] = arr[ids[m]]
    return out


def pad_index(off, feeds, maxlen):
    """Индексы для упаковки списков выбранных лент в матрицу [B, Lmax]."""
    lens = np.minimum(off[feeds + 1] - off[feeds], maxlen)
    B = len(feeds)
    Lm = int(lens.max()) if B else 0
    r = np.repeat(np.arange(B), lens)
    c = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
    src = np.repeat(off[feeds], lens) + c
    return r, c, src, B, Lm


class Block:
    """Один parquet-файл в памяти: плоские массивы + смещения."""

    def __init__(self, path, E, hmax, split=None):
        t = path if isinstance(path, pa.Table) else pq.read_table(path)
        if split is None and not isinstance(path, pa.Table):
            split = Path(path).parent.parent.name          # .../<split>/impressions/part-*.parquet
        self.pop = POP.get(split)
        self.E = E
        # окно статистик для каждой ленты: train — только прошлые корзины, val/test — весь train
        if ISTAT is not None or ISTAT2 is not None or CFV is not None:
            if split == "train":
                self.ist_v = day_bucket(t.column("timestamp").to_numpy())     # 0 (A: нет), 1 (B: A), 2 (C: A+B)
                if IST_LAG:
                    self.ist_v = np.where(self.ist_v == 2, 1, 0)
            else:
                self.ist_v = np.full(t.num_rows, IST_EVAL_WINDOW)
        self.user_id = t.column("user_id").to_numpy()
        if CPOP is not None:
            # своя опорная таблица для каждой ленты + надо ли вычесть свою ленту (val/test: она в выборке)
            fid64 = t.column("feed_id").to_numpy().astype(np.int64)
            if split == "train":
                d = ((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702)
                d = np.clip(d, 0, len(CPOP["train_tbl"]) - 1)
                self.cp_tbl = CPOP["train_tbl"][d, user_parity(self.user_id)].astype(np.int64)
                self.cp_self = np.zeros(t.num_rows, np.float32)
            else:
                self.cp_tbl = np.full(t.num_rows, CPOP["val_tbl"] if split == "val" else CPOP["test_tbl"], np.int64)
                inref = np.ones(t.num_rows, bool) if split == "val" else np.isin(fid64, CPOP["test_ref"])
                self.cp_self = (inref & (self.user_id != 0)).astype(np.float32)
        # день ленты (0 = 06.09 МСК) — для весов по давности
        self.day = ((t.column("timestamp").to_numpy().astype(np.int64) + 3 * 3600) // 86400 - 20702).astype(np.int16)
        self.hmax = hmax
        self.n = t.num_rows
        self.feed_id = t.column("feed_id").to_numpy()
        self.user = L(t.column("user_embedding")).flat().reshape(-1, 128)
        ci = L(t.column("item_id"))
        self.coff = ci.off - ci.off[0]
        self.item = ci.flat()
        self.cemb = L(t.column("item_id__embedding_idx")).flat()
        self.ccat = L(t.column("category_id")).flat()
        self.cf = np.stack([L(t.column(k)).flat() for k in FEATS], 1).astype(np.float32)
        self.target = L(t.column("target")).flat() if "target" in t.column_names else None
        self.pos = L(t.column("pos")).flat() if "pos" in t.column_names else None
        hi = L(t.column("history__item_id__embedding_idx"))
        self.hoff = hi.off - hi.off[0]
        self.hemb = hi.flat()
        self.hitem = L(t.column("history__item_id")).flat() if (ITEMF is not None or IDV is not None or CFV is not None) else None
        self.hcat = L(t.column("history__category_id")).flat()
        self.het = L(t.column("history__event_type")).flat()
        self.hsrc = L(t.column("history__event_source")).flat()
        self.ncand = np.diff(self.coff)
        self.cv = None
        if COVIS:
            assert not isinstance(path, pa.Table), "covis: нужен путь к файлу"
            zc = np.load(COVIS_DIR / split / (Path(path).name + ".npz"))
            self.cv = zc["x"] if split == "train" else zc[f"x{max(IST_EVAL_WINDOW, 2)}"]
            assert len(self.cv) == len(self.item), (path, len(self.cv), len(self.item))
        self.cvp = None
        if COVIS_PAIR:
            zp = np.load(COVIS_PAIR_DIR / split / (Path(path).name + ".npz"))
            sfx = "" if split == "train" else str(max(IST_EVAL_WINDOW, 2))
            self.cvp = (zp["ptr" + sfx], zp["ev" + sfx], zp["v" + sfx].astype(np.float32))
            assert len(self.cvp[0]) == len(self.item) + 1, (path, len(self.cvp[0]), len(self.item))
        self.cvs = None
        if COVIS_SEQ:
            zs = np.load(COVIS_SEQ_DIR / split / (Path(path).name + ".npz"))
            sfx = "" if split == "train" else str(max(IST_EVAL_WINDOW, 2))
            self.cvs = (zs["ptr" + sfx], zs["ev" + sfx], zs["vn" + sfx].astype(np.float32), zs["vf" + sfx].astype(np.float32))
            assert len(self.cvs[0]) == len(self.item) + 1, (path, len(self.cvs[0]), len(self.item))
        self.past = None
        if PAST:
            assert not isinstance(path, pa.Table), "past: нужен путь к файлу"
            self.past = np.zeros((len(self.item), NPAST), np.float16)
            fp_ = PAST_DIR / split / (Path(path).name + ".npz")
            if fp_.exists():
                zq = np.load(fp_)
                sfx = "" if split == "train" else str(max(IST_EVAL_WINDOW, 2))
                self.past[zq["idx" + sfx]] = np.nan_to_num(zq["x" + sfx], nan=0.0, posinf=0.0, neginf=0.0)
            else:
                log(f"past: нет {fp_} — признаки нули (val2 для --past не годится)")
        self.ld = None
        self.ld_rng = None                     # задаёт batch_stream при обучении: случайное окно будущего на ленту
        self.tr_rng = None                     # задаёт batch_stream при обучении (--cf-drop)
        if LEAD:
            assert not isinstance(path, pa.Table), "lead: нужен путь к файлу"
            zl = np.load(LEAD_DIR / split / (Path(path).name + ".npz"))
            nr = len(self.item)
            assert int(zl["nrows"][0]) == nr, (path, int(zl["nrows"][0]), nr)
            li = zl["idx"]
            dt1 = np.full(nr, np.inf, np.float32)
            dt1[li] = zl["dt1"]
            d51 = np.zeros(nr, np.float32)
            d51[li] = zl["d51"]
            ln_ = np.zeros((nr, len(LEAD_W)), np.float32)
            ln_[li] = zl["n"]
            d5l = np.zeros((nr, len(LEAD_W)), np.float32)
            d5l[li] = zl["d5l"]
            self.ld = (dt1, np.nan_to_num(d51), ln_, np.nan_to_num(d5l))
            self.ld_avail = lead_avail(t.column("timestamp").to_numpy(), split)
        self.xin = None
        if XIN is not None:
            assert not isinstance(path, pa.Table), "xin: нужен путь к файлу"
            xa = np.load(XIN_DIR / split / (Path(path).name + ".npy"), mmap_mode="r")
            assert xa.shape[0] == len(self.item) and xa.shape[1] == len(XIN["cols"]), (path, xa.shape, len(self.item))
            self.xin = xa
        self.fut = None
        if FUT is not None and split == "train" and not isinstance(path, pa.Table):
            zf = np.load(FUT_DIR / "train" / (Path(path).name + ".npz"))
            fx = zf["x"][:, FUT_COL].astype(np.float32)
            assert len(fx) == len(self.item), (path, len(fx), len(self.item))
            if FUT_DAY_MAX >= 0:
                fx = np.where(zf["sday"] <= FUT_DAY_MAX, fx, np.nan)
            self.fut = fx
        self.futx = None
        if FUT_IN is not None and split == "train" and not isinstance(path, pa.Table):
            zf = np.load(FUT_DIR / "train" / (Path(path).name + ".npz"))
            fx = zf["x"].astype(np.float32)                     # [строк, 2]: fut_all, fut_late; NaN — нет следующей ленты
            assert len(fx) == len(self.item), (path, len(fx), len(self.item))
            if FUT_IN_DAY_MAX >= 0:
                fx[zf["sday"] > FUT_IN_DAY_MAX] = np.nan
            self.futx = fx
        self.tz = None
        if TEACH is not None and split == "train" and not isinstance(path, pa.Table):
            tzz = np.load(TEACH_DIR / (Path(path).name + ".npz"))["z"].astype(np.float32)
            assert len(tzz) == len(self.item), (path, len(tzz), len(self.item))
            self.tz = tzz
        self.rq = None
        if RND is not None and split == "train":
            ii = np.searchsorted(RND[0], self.feed_id)
            assert (RND[0][np.minimum(ii, len(RND[0]) - 1)] == self.feed_id).all(), path
            self.rq = RND[1][ii]
        self.dw = None
        if DW is not None and split == "train":
            hb, nb, wt = DW
            hl = np.minimum(np.diff(self.hoff), 256)
            self.dw = wt[np.digitize(hl, hb) - 1, np.digitize(self.ncand, nb) - 1].astype(np.float32)

    def batches(self, max_tokens, max_bs, shuffle, rng, subset=None):
        order = np.argsort(self.ncand, kind="stable")
        if subset is not None:
            order = order[subset[order]]
        out, cur, curmax = [], [], 0
        for f in order:
            m = max(curmax, self.ncand[f])
            if cur and (m * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
                out.append(np.array(cur))
                cur, m = [], self.ncand[f]
            cur.append(f)
            curmax = m
        if cur:
            out.append(np.array(cur))
        if shuffle:
            rng.shuffle(out)
        return out

    def gather_emb(self, idx_flat):
        e = np.zeros((len(idx_flat), 128), np.int8)
        ok = idx_flat >= 0
        if ok.any():
            e[ok] = self.E[idx_flat[ok]]
        return e

    def make(self, feeds):
        b = {}
        r, c, src, B, M = pad_index(self.coff, feeds, 10 ** 6)
        b["c_mask"] = np.zeros((B, M), bool)
        b["c_mask"][r, c] = True
        b["c_emb"] = np.zeros((B, M, 128), np.int8)
        b["c_emb"][r, c] = self.gather_emb(self.cemb[src])
        b["c_missing"] = np.zeros((B, M), np.float32)
        b["c_missing"][r, c] = (self.cemb[src] < 0)
        b["c_cat"] = np.zeros((B, M), np.int64)
        b["c_cat"][r, c] = self.ccat[src].astype(np.int64) + 128
        b["c_f"] = np.zeros((B, M, len(FEATS)), np.float32)
        b["c_f"][r, c] = self.cf[src]
        b["item_id"] = np.zeros((B, M), np.int64)
        b["item_id"][r, c] = self.item[src]
        if IDV is not None:
            b["c_idv"] = np.zeros((B, M), np.int64)
            b["c_idv"][r, c] = idv_lookup(self.item[src])
        if ISTAT is not None:
            # [log1p n_item, log1p y_item, logCTR_item, item встречался, log1p n_user, logCTR_user, окно есть, 0]
            b["c_ist"] = np.zeros((B, M, NIST), np.float32)
            vf = self.ist_v[feeds]                     # окно для каждой ленты батча
            vr = vf[r]                                 # ... для каждого кандидата
            ids = self.item[src]
            users = self.user_id[feeds]
            feat = np.zeros((len(ids), NIST), np.float32)
            for v in (1, 2, 3):
                mk = vr == v
                if mk.any():
                    n_, y_, l_ = istat_lookup(ISTAT["item"][v], ids[mk])
                    feat[mk, 0], feat[mk, 1], feat[mk, 2], feat[mk, 3] = np.log1p(n_), np.log1p(y_), l_, n_ > 0
                    un, _, ul = istat_lookup(ISTAT["user"][v], users[r[mk]])
                    feat[mk, 4], feat[mk, 5], feat[mk, 6] = np.log1p(un), ul, 1.0
            b["c_ist"][r, c] = feat
        if CPOP is not None:
            b["c_cpop"] = np.zeros((B, M, 3), np.float32)
            tb_ = self.cp_tbl[feeds][r]
            ids = self.item[src].astype(np.int64)
            ch = np.zeros(len(ids), np.float32)
            cc = np.zeros(len(ids), np.float32)
            for k in np.unique(tb_):
                mk = tb_ == k
                keys, tch, tcc = CPOP["tables"][int(k)]
                x = ids[mk]
                j = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
                hit = keys[j] == x
                ch[mk] = np.where(hit, tch[j], 0)
                cc[mk] = np.where(hit, tcc[j], 0)
            cc = np.maximum(cc - self.cp_self[feeds][r], 0)
            b["c_cpop"][r, c, 0] = np.log1p(ch)
            b["c_cpop"][r, c, 1] = np.log1p(cc)
            b["c_cpop"][r, c, 2] = ch > 0
        csrc, cr, cc_ = src, r, c            # src, r, c ниже переиспользуются для событий истории
        if CFV is not None:
            vec, has, lnu = cfv_lookup(self.ist_v[feeds][r], self.item[src])
            b["c_cfv"] = np.zeros((B, M, vec.shape[1]), np.float16)
            b["c_cfv"][r, c] = vec
            b["c_cfh"] = np.zeros((B, M, 2), np.float32)
            b["c_cfh"][r, c, 0] = has
            b["c_cfh"][r, c, 1] = lnu / 5.0
        if self.cv is not None:
            b["c_cv"] = np.zeros((B, M, NCV), np.float32)
            b["c_cv"][r, c] = self.cv[src]
        if self.past is not None:
            b["c_past"] = np.zeros((B, M, NPAST), np.float32)
            b["c_past"][r, c] = self.past[src]
        if self.ld is not None:
            # окно будущего ленты: при обучении случайное U(0, 96 ч), при оценке — всё доступное; квантуется вниз до окна из LEAD_W
            av = self.ld_avail[feeds]
            # при оценке окно не больше обученного: U(0, 96) с квантованием вниз никогда не даёт окно 96 ч; на test не влияет
            h = np.minimum(self.ld_rng.uniform(0.0, LEAD_HMAX, len(feeds)), av) if self.ld_rng is not None else np.minimum(av, LEAD_HMAX - 1e-3)
            if LEAD_FIXWIN and (self.ld_rng is not None or LEAD_FIXWIN_ALL):
                u = ((self.feed_id[feeds].astype(np.uint64) * np.uint64(2654435761) + np.uint64(12345)) % np.uint64(1000003)).astype(np.float64) / 1000003.0
                h = np.minimum(u * LEAD_HMAX, av)
            if LEAD_ROUND_UP and self.ld_rng is None:
                # 06.12 (только оценка): окно округляется ВВЕРХ до ближайшего W ≥ доступного, не выше LEAD_ROUND_UP ч;
                # за концом данных показов нет — окно «с запасом» возвращает показы, которые округление вниз выбрасывало
                cap_i = int(np.searchsorted(LEAD_W, LEAD_ROUND_UP, side="left"))
                ju = np.minimum(np.searchsorted(LEAD_W, np.minimum(av, LEAD_ROUND_UP), side="left"), cap_i)
                h = np.where(av > 0, LEAD_W[ju], 0.0)
            if LEAD_OFF:
                h = np.zeros_like(h)
            elif self.ld_rng is not None and LEAD_DROP > 0:
                h = np.where(self.ld_rng.random(len(feeds)) < LEAD_DROP, 0.0, h)
            jr = (np.searchsorted(LEAD_W, h, side="right") - 1)[r]          # -1: окна нет (меньше 2 ч)
            ok = jr >= 0
            jc = np.maximum(jr, 0)
            dt1, d51, ln_, d5l = self.ld
            n_ = np.where(ok, ln_[src, jc], 0.0)
            has = n_ > 0
            feat = np.zeros((len(src), NLEAD), np.float32)
            feat[:, 0] = has
            feat[:, 1] = np.log1p(n_)
            feat[:, 2] = np.where(has, 10.0 * d51[src], 0.0)
            feat[:, 3] = np.where(has, np.log1p(np.minimum(dt1[src], 1e4)), 0.0)
            feat[:, 4] = np.where(has, 10.0 * d5l[src, jc], 0.0)
            feat[:, 5] = np.where(ok, np.log1p(LEAD_W[jc]), 0.0) / 5.0
            if LEAD_NOFUT:
                feat[:, :5] = 0.0
            b["c_lead"] = np.zeros((B, M, NLEAD), np.float32)
            b["c_lead"][r, c] = feat
        if self.xin is not None:
            b["c_xin"] = np.zeros((B, M, self.xin.shape[1]), np.float32)
            b["c_xin"][r, c] = self.xin[src]
        if ISTAT2 is not None:
            b["c_ist2"] = np.zeros((B, M, NIST2 - 1), np.float32)
            vr = self.ist_v[feeds][r]
            ids = self.item[src]
            keys = self.user_id[feeds][r].astype(np.int64) * 128 + self.ccat[src].astype(np.int64)
            feat = np.zeros((len(ids), NIST2 - 1), np.float32)
            K = ISTAT2["keys"]
            j = np.minimum(np.searchsorted(K, keys), len(K) - 1)
            found = (K[j] == keys) & (keys >= 128)
            for v in (1, 2, 3):
                mk = vr == v
                if not mk.any():
                    continue
                h = ISTAT2["hist"][v]
                ii = ids[mk]
                okh = (ii >= 0) & (ii < len(h))
                feat[mk, 0] = np.where(okh, np.log1p(h[np.where(okh, ii, 0)]), 0)
                un, ul = ISTAT2["ucat"][v]
                jj, ff = j[mk], found[mk]
                feat[mk, 1] = np.where(ff, np.log1p(un[jj]), 0)
                feat[mk, 2] = np.where(ff, ul[jj], 0)
                feat[mk, 3] = ff & (un[jj] > 0)
            b["c_ist2"][r, c] = feat
        if self.pop is not None:
            b["c_pop"] = np.zeros((B, M, 2), np.float32)
            b["c_pop"][r, c, 0] = pop_lookup(self.pop[0], self.item[src])
            b["c_pop"][r, c, 1] = pop_lookup(self.pop[1], self.item[src])
        if self.target is not None:
            b["target"] = np.zeros((B, M), np.float32)
            b["target"][r, c] = self.target[src]
        if self.pos is not None:
            b["pos"] = np.zeros((B, M), np.int64)
            b["pos"][r, c] = np.clip(self.pos[src], 0, 300)
        r, c, src, B, H = pad_index(self.hoff, feeds, self.hmax)
        H = max(H, 1)
        b["h_mask"] = np.zeros((B, H), bool)
        b["h_mask"][r, c] = True
        b["h_emb"] = np.zeros((B, H, 128), np.int8)
        b["h_emb"][r, c] = self.gather_emb(self.hemb[src])
        if HIST_NOEMB:
            b["h_all"] = b["h_mask"].copy()   # все события (и без эмбеддинга): токены истории hz и счётчики категории / типа в xcols
        b["h_mask"][r, c] &= self.hemb[src] >= 0
        if CFV is not None:
            vec, has, _ = cfv_lookup(self.ist_v[feeds][r], self.hitem[src])
            b["h_cfv"] = np.zeros((B, H, vec.shape[1]), np.float16)
            b["h_cfv"][r, c] = vec
            b["h_cfh"] = np.zeros((B, H), bool)
            b["h_cfh"][r, c] = has
        if IDV is not None:
            b["h_idv"] = np.zeros((B, H), np.int64)
            b["h_idv"][r, c] = idv_lookup(self.hitem[src])
        if self.hitem is not None and ITEMF is not None:
            # f4, f5 товаров истории (по их показам кандидатами в train) + флаг «известно»
            hit = self.hitem[src].astype(np.int64)
            ok = (hit > 0) & (hit < len(ITEMF[0]))
            j = np.where(ok, hit, 0)
            kn = ok & ITEMF[2][j]
            b["h_f"] = np.zeros((B, H, 3), np.float32)
            b["h_f"][r, c, 0] = np.where(kn, ITEMF[0][j].astype(np.float32), 0)
            b["h_f"][r, c, 1] = np.where(kn, ITEMF[1][j].astype(np.float32), 0)
            b["h_f"][r, c, 2] = kn
        for k, arr, off in [("h_cat", self.hcat, 128), ("h_et", self.het, 0), ("h_src", self.hsrc, 0)]:
            b[k] = np.zeros((B, H), np.int64)
            b[k][r, c] = np.clip(arr[src].astype(np.int64) + off, 0, 255 if off else 31)
        b["user"] = self.user[feeds]
        b["feed_id"] = self.feed_id[feeds]
        b["day"] = self.day[feeds].astype(np.float32)
        if self.dw is not None:
            b["dw"] = self.dw[feeds]
        if self.rq is not None:
            b["rq"] = self.rq[feeds]
        if self.fut is not None:
            fv = np.full((B, M), np.nan, np.float32)
            fv[cr, cc_] = self.fut[csrc]
            b["fut_has"] = (np.isfinite(fv) | ~b["c_mask"]).all(1) & np.isfinite(fv).any(1)
            b["fut"] = np.nan_to_num(fv, nan=0.0)
        if self.futx is not None:
            fv = np.full((B, M, 2), np.nan, np.float32)
            fv[cr, cc_] = self.futx[csrc]
            b["futx"] = fv
        if self.tz is not None:
            tv = np.full((B, M), np.nan, np.float32)
            tv[cr, cc_] = self.tz[csrc]
            b["tz_has"] = (np.isfinite(tv) | ~b["c_mask"]).all(1) & np.isfinite(tv).any(1)
            b["tz"] = np.nan_to_num(tv, nan=0.0)
        if self.cvp is not None:
            H_ = b["h_mask"].shape[1]
            pm = np.zeros((B, M, H_), np.float32)
            pt, ev, va = self.cvp
            ln = pt[csrc + 1] - pt[csrc]
            tot = int(ln.sum())
            if tot:
                idx = np.repeat(pt[csrc], ln) + (np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln))
                ee = ev[idx].astype(np.int64)
                ok = ee < H_
                pm[np.repeat(cr, ln)[ok], np.repeat(cc_, ln)[ok], ee[ok]] = va[idx[ok]]
            b["pair_cv"] = pm
        if self.cvs is not None:
            # последовательный covis (19b_covis_seq.py): пара (кандидат, событие) -> [near, far]; суммы по истории -> c_seq
            H_ = b["h_mask"].shape[1]
            ps = np.zeros((B, M, H_, 2), np.float32)
            cs = np.zeros((B, M, 3), np.float32)
            pt, ev, vn, vf = self.cvs
            ln = pt[csrc + 1] - pt[csrc]
            tot = int(ln.sum())
            if tot:
                idx = np.repeat(pt[csrc], ln) + (np.arange(tot) - np.repeat(np.cumsum(ln) - ln, ln))
                ee = ev[idx].astype(np.int64)
                rr, cc2 = np.repeat(cr, ln), np.repeat(cc_, ln)
                ok = ee < H_
                ps[rr[ok], cc2[ok], ee[ok], 0] = vn[idx[ok]]
                ps[rr[ok], cc2[ok], ee[ok], 1] = vf[idx[ok]]
                np.add.at(cs, (rr[ok], cc2[ok], 0), vn[idx[ok]])
                np.add.at(cs, (rr[ok], cc2[ok], 1), vf[idx[ok]])
                l10 = ok & (ee < 10)
                np.add.at(cs, (rr[l10], cc2[l10], 2), vn[idx[l10]])
            b["pair_seq"] = ps
            b["c_seq"] = np.log1p(cs)
        if self.tr_rng is not None and CF_DROP > 0:
            # DropoutNet: часть кандидатов выглядит как новые объявления (нет в covis-индексе, не показывались в окне istat)
            mk = (self.tr_rng.random(b["c_mask"].shape) < CF_DROP) & b["c_mask"]
            if "c_cv" in b:
                b["c_cv"][mk] = np.array([0.0, 0.0, 0.0, 1.0], np.float32) * (b["c_cv"][mk][:, 3:4] > 0)
            if "c_ist" in b:
                b["c_ist"][mk, 0:4] = 0.0
            if "pair_cv" in b:
                b["pair_cv"][mk] = 0.0
        return b


def batch_stream(files, E, hmax, max_tokens, max_bs, shuffle, seed, prefetch=6, skip_files=0, with_file=False,
                 day_min=-1, day_max=-1):
    """Генератор батчей; файлы читаются и пакуются в фоновом потоке.
    skip_files — пропустить первые N файлов (продолжение после обрыва)."""
    q = queue.Queue(maxsize=prefetch)
    rng = np.random.default_rng(seed)
    files = list(files)
    if shuffle:
        rng.shuffle(files)
    frng = [np.random.default_rng(seed * 100003 + i) for i in range(len(files))]

    def worker():
        try:
            for i, f in enumerate(files):
                if i < skip_files:
                    continue
                sp_ = Path(f).parent.parent.name
                blk = Block(f, E[sp_] if isinstance(E, dict) else E, hmax)
                if shuffle and blk.ld is not None:
                    blk.ld_rng = np.random.default_rng(seed * 7919 + i)  # обучение: случайное окно будущего (--lead)
                if shuffle:
                    blk.tr_rng = np.random.default_rng(seed * 7907 + i)  # обучение: маскировка CF-признаков (--cf-drop)
                sub = (blk.day >= day_min) if day_min >= 0 else None     # только поздние дни (дообучение)
                if day_max >= 0:                                          # только ранние дни («дальний val»)
                    sub = (blk.day <= day_max) if sub is None else (sub & (blk.day <= day_max))
                vsub = None
                if VAL_FOLD is not None and sp_ == "val":                 # --ft-val-fold (05.12): фолды val по пользователю
                    fk, fn = VAL_FOLD
                    ukey = np.where(blk.user_id != 0, blk.user_id.astype(np.int64), blk.feed_id.astype(np.int64) + (1 << 40))
                    inf = fold_of(ukey, fn) == fk
                    vsub = ~inf if shuffle else inf                       # обучение — чужие фолды, оценка/предикт — свой
                for feeds in blk.batches(max_tokens, max_bs, shuffle, frng[i], subset=sub if sp_ == "train" else vsub):
                    bb = blk.make(feeds)
                    if shuffle and sp_ in ("val", "test"):  # --train-val (22.11) / --tth (08.12)
                        bb["vf"] = np.ones(len(feeds), np.float32)
                        if "pos" not in bb:
                            bb["pos"] = np.zeros(bb["c_mask"].shape, np.int64)
                        if TTH:                             # метки val НЕ используются; у test их нет
                            bb["target"] = np.zeros(bb["c_mask"].shape, np.float32)
                    q.put((bb, i))
        except Exception as e:  # noqa: BLE001
            q.put(e)
        q.put(None)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    while True:
        b = q.get()
        if b is None:
            break
        if isinstance(b, Exception):
            raise b
        yield b if with_file else b[0]



def _ns_orth(G, steps=5):
    """Ньютон–Шульц (квинтика): приближённая ортогонализация матрицы G (сингулярные числа -> ~[0.7, 1.2])."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    X = X / (X.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tr:
        X = X.T
    return X.to(G.dtype)


def _ns_orth_batched(G, steps=5):
    """То же, что _ns_orth, для пакета матриц одной формы G (n, r, c): нормировка и итерации по каждой матрице."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16) if G.is_cuda else G.float()
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-7)
    tr = X.shape[1] > X.shape[2]
    if tr:
        X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tr:
        X = X.transpose(1, 2)
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """--opt muon (23.11): группы kind='muon' — Muon; kind='adam' — AdamW. Один lr (LambdaLR масштабирует все группы)."""

    def __init__(self, groups, lr, momentum=0.95, betas=(0.9, 0.98), eps=1e-8):
        super().__init__(groups, dict(lr=lr, momentum=momentum, betas=betas, eps=eps, wd=0.0, kind="adam", split3=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            lr, wd = g["lr"], g["wd"]
            if g["kind"] == "muon":
                m = g["momentum"]
                blocks = {}                                       # форма -> [(параметр, номер блока, матрица)]
                ps = []
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "mb" not in st:
                        st["mb"] = torch.zeros_like(p)
                    buf = st["mb"]
                    buf.mul_(m).add_(p.grad)
                    u = p.grad.add(buf, alpha=m)                  # nesterov
                    parts_ = u.chunk(3, dim=0) if g["split3"] else (u,)
                    for j, x in enumerate(parts_):
                        blocks.setdefault(tuple(x.shape), []).append((len(ps), j, x))
                    ps.append((p, len(parts_)))
                outs = [[None] * k for _, k in ps]
                for shp, lst in blocks.items():               # пакетный Newton–Schulz по форме
                    o = _ns_orth_batched(torch.stack([x for _, _, x in lst]))
                    for (i, j, _), oi in zip(lst, o):
                        outs[i][j] = oi
                for (p, k), o in zip(ps, outs):
                    sc = 0.2 * math.sqrt(max(o[0].shape))
                    if wd > 0:
                        p.mul_(1 - lr * wd)
                    p.add_(torch.cat(o, 0) if k > 1 else o[0], alpha=-lr * sc)
            else:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                        st["t"] = 0
                    st["t"] += 1
                    t = st["t"]
                    st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    den = (st["v"] / (1 - b2 ** t)).sqrt_().add_(g["eps"])
                    if wd > 0:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(st["m"], den, value=-lr / (1 - b1 ** t))
        return None


def muon_groups(model, wd):
    """Разбиение параметров для MuonAdamW: 2D-матрицы линейных слоёв (min размер > 1, не эмбеддинги и не GRU) — Muon; in_proj_weight — с разрезом на Q, K, V."""
    emb = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    gru = {id(p) for m in model.modules() if isinstance(m, nn.GRU) for p in m.parameters()}
    mu, mu3, ad_w, ad_n = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and id(p) not in emb and id(p) not in gru and min(p.shape) > 1:
            (mu3 if n.endswith("in_proj_weight") else mu).append(p)
        elif p.ndim >= 2:
            ad_w.append(p)
        else:
            ad_n.append(p)
    gs = []
    if mu:
        gs.append(dict(params=mu, kind="muon", wd=wd, split3=False))
    if mu3:
        gs.append(dict(params=mu3, kind="muon", wd=wd, split3=True))
    if ad_w:
        gs.append(dict(params=ad_w, kind="adam", wd=wd))
    if ad_n:
        gs.append(dict(params=ad_n, kind="adam", wd=0.0))
    return gs, (sum(p.numel() for p in mu + mu3), sum(p.numel() for p in ad_w + ad_n))


class ItemTower(nn.Module):
    """--item-mlp: нелинейная «башня» содержания товара: Linear + MLP с остаточной связью; последний слой MLP — нули, на старте = Linear.
    Гипотеза (14.11): о незнакомых товарах сеть судит только по содержанию; новые ансамбли выигрывают именно на них."""

    def __init__(self, d, h=2, film=False):
        super().__init__()
        self.lin = nn.Linear(128, d)
        self.mlp = nn.Sequential(nn.Linear(128, h * d), nn.GELU(), nn.Linear(h * d, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        # --item-film (15.11): сдвиг скрытого слоя по категории — содержание «читается» по-своему в каждой категории; нули = как --item-mlp
        self.film = nn.Embedding(256, h * d) if film else None
        if film:
            nn.init.zeros_(self.film.weight)

    def forward(self, x, cat=None):
        if self.film is None or cat is None:
            return self.lin(x) + self.mlp(x)
        hid = self.mlp[1](self.mlp[0](x) + self.film(cat))
        return self.lin(x) + self.mlp[2](hid)


def make_pseudo(tb, n_own=24, n_oth=24, anchor="click", neg="rand"):
    """--aux-hist (H1): псевдо-ленты из кликов истории. Якорь k — событие истории (event_type 1, source 1:
    клик из ленты, то же целевое действие) с >= 5 более старыми событиями. Позитив — товар h[k]; история — события старше k
    (сдвинуты к началу; события того же товара, что позитив, убраны — как фильтр платформы); негативы — некликнутые кандидаты
    своей ленты и позитивы других якорей батча, которых нет во всей истории пользователя. f1..f5, istat, covis, эмбеддинг
    пользователя — нули, флаг is_pseudo = 1. Позитив — столбец 0. Только для обучения."""
    hm, het, hsrc = tb["h_mask"], tb["h_et"], tb["h_src"]
    B, H = hm.shape
    if H < 7:
        return None
    dev = hm.device
    older = hm.flip(1).long().cumsum(1).flip(1) - hm.long()          # число валидных событий старше позиции (новые первыми)
    # --hist-anchor (06.12): click — клик из ленты (et 1, src 1; дублирует метки train: 92% позитивов — в истории следующей ленты);
    # nonfeed — все прочие события (2/3 истории: новые цели, которых в метках нет); all — любые
    feed_click = (het == 1) & (hsrc == 1)
    if anchor == "click":
        kind = feed_click
    elif anchor == "nonfeed":
        kind = ~feed_click
    elif anchor == "nonfeed_clean":
        kind = (~feed_click) & (het != 4) & (het != 7) & (het != 9)
    else:
        kind = torch.ones_like(hm)
    ok = hm & kind & (older >= 5)
    rows = ok.any(1).nonzero().squeeze(1)
    A = rows.numel()
    if A < 4:
        return None
    ar = torch.arange(A, device=dev)
    k = torch.rand(A, H, device=dev).masked_fill(~ok[rows], -1.0).argmax(1)
    he = tb["h_emb"][rows]
    pe = he[ar, k]
    pc = tb["h_cat"][rows, k]
    src = k[:, None] + 1 + torch.arange(H, device=dev)[None, :]
    srcc = src.clamp(max=H - 1)
    hmr = hm[rows]
    hmp = hmr.gather(1, srcc) & (src < H)
    hep = he.gather(1, srcc[..., None].expand(-1, -1, he.shape[-1]))
    with torch.autocast(device_type=dev.type, enabled=False):
        pn = F.normalize(pe.float(), dim=-1)
        hmp = hmp & ~(torch.einsum("ad,ahd->ah", pn, F.normalize(hep.float(), dim=-1)) > 0.99999)
    out = {"h_mask": hmp, "h_emb": hep, "is_pseudo": torch.ones(A, device=dev)}
    for key in ("h_cat", "h_et", "h_src", "h_idv"):
        if key in tb:
            out[key] = tb[key][rows].gather(1, srcc)
    if "h_f" in tb:
        hf = tb["h_f"][rows]
        out["h_f"] = hf.gather(1, srcc[..., None].expand(-1, -1, hf.shape[-1]))
    cm = tb["c_mask"][rows]
    M = cm.shape[1]
    no = min(n_own, M)
    key_ = torch.rand(A, M, device=dev)
    if neg == "hard":                 # --hist-neg hard: сначала товары своей ленты той же категории, что позитив (задача «внутри категории», как в настоящей ленте)
        key_ = key_ + (tb["c_cat"][rows] == pc[:, None]).float()
    sv, si = key_.masked_fill(~(cm & (tb["target"][rows] < 0.5)), -1.0).topk(no, 1)
    own_ok = sv > -0.5
    own_e = tb["c_emb"][rows].gather(1, si[..., None].expand(-1, -1, tb["c_emb"].shape[-1]))
    own_c = tb["c_cat"][rows].gather(1, si)
    nb = min(n_oth, A - 1)
    perm = torch.randperm(A, device=dev)
    inv = torch.empty_like(perm)
    inv[perm] = ar
    oi = perm[(inv[:, None] + 1 + torch.arange(nb, device=dev)[None, :]) % A]
    oth_e, oth_c = pe[oi], pc[oi]
    hard_ok = None
    if neg == "hard":                 # чужие отрицательные — похожие товары той же категории из лент других пользователей батча (случайная треть пула, без почти-копий позитива)
        cb, cmb = tb["c_emb"], tb["c_mask"]
        Bc, Mc = cmb.shape
        fl = cmb.reshape(-1).nonzero().squeeze(1)
        fl = fl[torch.rand(fl.numel(), device=dev) < 0.34]
        k2 = min(n_oth, fl.numel())
        with torch.autocast(device_type=dev.type, enabled=False), torch.no_grad():
            pool = F.normalize(cb.reshape(Bc * Mc, -1)[fl].float(), dim=-1)
            cs = F.normalize(pe.float(), dim=-1) @ pool.T
            bad = (tb["c_cat"].reshape(-1)[fl][None, :] != pc[:, None]) | ((fl // Mc)[None, :] == rows[:, None]) | (cs > 0.97)
            vv, ii = cs.masked_fill(bad, -9.0).topk(k2, 1)
        hard_ok = vv > -8.0
        hi = fl[ii]
        oth_e, oth_c = cb.reshape(Bc * Mc, -1)[hi], tb["c_cat"].reshape(-1)[hi]
    with torch.autocast(device_type=dev.type, enabled=False):
        on = F.normalize(oth_e.float(), dim=-1)
        inh = (torch.einsum("abd,ahd->abh", on, F.normalize(he.float(), dim=-1)) > 0.99999) & hmr[:, None, :]
        oth_ok = ~inh.any(-1)
        if hard_ok is not None:
            oth_ok = oth_ok & hard_ok
    out["c_emb"] = torch.cat([pe[:, None], own_e, oth_e], 1)
    out["c_cat"] = torch.cat([pc[:, None], own_c, oth_c], 1)
    out["c_mask"] = torch.cat([torch.ones(A, 1, dtype=torch.bool, device=dev), own_ok, oth_ok], 1)
    C = out["c_mask"].shape[1]
    for key, v in tb.items():
        if key.startswith("c_") and key not in out and torch.is_tensor(v) and v.dim() >= 2:
            out[key] = torch.zeros((A, C) + tuple(v.shape[2:]), dtype=v.dtype, device=dev)
    if "pair_cv" in tb:
        out["pair_cv"] = torch.zeros((A, C, H), dtype=tb["pair_cv"].dtype, device=dev)
    out["user"] = torch.zeros_like(tb["user"][rows])
    return out



NXC = 41   # --xcols: число доп. столбцов (hz_xcols)
NCATCTX = 33   # --cat-ctx: внутрикатегорийные относительные признаки (f1..f5, sim, covis/istat/lead) и кластер S_cc


def hz_cat_xcols(b, cn, sim, c_mask, n_c):
    """--cat-ctx (08.12): 6 признаков кластера кандидатов (S_cc в категории и ленте), 17 внутрикатегорийных
    z-score (f1..f5, 6 сходств, covis[0:2], istat[0,2], lead[2,4]), 6 внутрикатегорийных перцентилей
    (f1,f2,f4,f5,s_user,s_max) и 4 отрыва от лучшего соперника в категории (s_user,s_max,f5,f4).
    На псевдо-лентах обнуляется (без утечки состава набора)."""
    B, M = c_mask.shape
    if "is_pseudo" in b:
        return torch.zeros(B, M, NCATCTX, dtype=torch.float32, device=cn.device), None, None
    with torch.no_grad(), torch.autocast(device_type=cn.device.type, enabled=False):
        cnf = cn.float()
        S_cc = torch.einsum("bmd,bnd->bmn", cnf, cnf)
        eye = torch.eye(M, dtype=torch.bool, device=cn.device)[None]
        same_cat = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :] & c_mask[:, :, None]
        same_oth = same_cat & ~eye
        n_cat = same_cat.sum(-1).float()
        n_oth = same_oth.sum(-1).float()
        has_oth = (n_oth > 0).float()
        w = c_mask.float()
        mean_cat_cos = (S_cc * same_oth.float()).sum(-1) / n_oth.clamp(min=1.0) * has_oth
        s_masked = S_cc.masked_fill(~same_oth, -2.0)
        max_cat_cos = torch.where(n_oth > 0, s_masked.max(-1).values, torch.zeros_like(mean_cat_cos))
        k5 = min(5, M)
        t5v = s_masked.topk(k5, dim=-1).values
        t5m = (t5v > -1.5).float()
        top5_cat_cos = (t5v.clamp(min=-1.0) * t5m).sum(-1) / t5m.sum(-1).clamp(min=1.0) * has_oth
        feed_oth = c_mask[:, None, :] & c_mask[:, :, None] & ~eye
        mean_feed_cos = (S_cc * feed_oth.float()).sum(-1) / (n_c - 1.0).clamp(min=1.0) * w
        ndup85_cat = ((S_cc > 0.85) & same_oth).sum(-1).float().log1p()
        log_cat_n = n_cat.log1p() / 5.0 * w
        g1 = torch.stack([mean_cat_cos, max_cat_cos, top5_cat_cos, mean_feed_cos, ndup85_cat, log_cat_n], -1)
        f = b["c_f"].float()
        z2 = torch.zeros(B, M, 2, dtype=torch.float32, device=cn.device)
        cv2 = b["c_cv"][..., :2].float() if "c_cv" in b else z2
        is2 = b["c_ist"][..., [0, 2]].float() if "c_ist" in b else z2
        ld2 = b["c_lead"][..., [2, 4]].float() if "c_lead" in b else z2
        raw = torch.cat([f, sim.float(), cv2, is2, ld2], -1)
        scf = same_cat.float()
        nc = n_cat[..., None].clamp(min=1.0)
        mu_c = torch.einsum("bmn,bnk->bmk", scf, raw) / nc
        var_c = (torch.einsum("bmn,bnk->bmk", scf, raw * raw) / nc - mu_c * mu_c).clamp(min=0.0)
        z_c = ((raw - mu_c) / (var_c.sqrt() + 1e-3)).clamp(-5.0, 5.0) * has_oth[..., None]
        pf = torch.stack([f[..., 0], f[..., 1], f[..., 3], f[..., 4], sim[..., 0].float(), sim[..., 1].float()], -1)
        gt = (pf[:, :, None, :] > pf[:, None, :, :]).float()
        eq = (pf[:, :, None, :] == pf[:, None, :, :]).float()
        pct_c = (((gt + 0.5 * eq) * scf[..., None]).sum(2) - 0.5) / n_oth[..., None].clamp(min=1.0) * has_oth[..., None]
        mf = torch.stack([sim[..., 0].float(), sim[..., 1].float(), f[..., 4], f[..., 3]], -1)
        best_oth = mf[:, None, :, :].expand(B, M, M, 4).masked_fill(~same_oth[..., None], -1e4).max(2).values
        margin = (mf - best_oth).clamp(-2.0, 2.0) * has_oth[..., None]
        out = torch.cat([g1, z_c, pct_c, margin], -1) * w[..., None]
        return out, same_cat, S_cc


NCATLOC = 11   # --cat-local (08.12 Wave 2, поверх --cat-ctx): 7 локальных подкластер-разниц двойников + 4 same-cat hist/pcv


def hz_cat_local(b, cn, S_hz, sim, c_mask, h_mask, same_cat=None, S_cc=None):
    """--cat-local (08.12 Wave 2): (1) 7 локальных разниц к ближайшим двойникам в категории по softmax(S_cc/0.1)
    для f1, f2, f4, f5, s_user, s_max, s_mean (снимает парадокс Симпсона по f2); (2) 4 остаточных признака
    same-cat истории и pair_cv (cos_samecat_max, cos_samecat_mean, cat_z(cos_samecat_max), log1p(pcv_nnz));
    плюс возвращает cat_z_f [B,M,5] для покатегорийного наклона cat_fcat_w. На псевдо-лентах — нули."""
    B, M = c_mask.shape
    if "is_pseudo" in b:
        return (torch.zeros(B, M, NCATLOC, dtype=torch.float32, device=cn.device),
                torch.zeros(B, M, 5, dtype=torch.float32, device=cn.device), None, None)
    with torch.no_grad(), torch.autocast(device_type=cn.device.type, enabled=False):
        cnf = cn.float()
        if S_cc is None:
            S_cc = torch.einsum("bmd,bnd->bmn", cnf, cnf)
        if same_cat is None:
            same_cat = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :] & c_mask[:, :, None]
        eye = torch.eye(M, dtype=torch.bool, device=cn.device)[None]
        same_oth = same_cat & ~eye
        n_cat = same_cat.sum(-1).float()
        n_oth = same_oth.sum(-1).float()
        has_oth = (n_oth > 0).float()
        w = c_mask.float()
        scf = same_cat.float()
        nc = n_cat[..., None].clamp(min=1.0)
        f = b["c_f"].float()
        simf = sim.float()
        f_mu = torch.einsum("bmn,bnk->bmk", scf, f) / nc
        f_sd = (torch.einsum("bmn,bnk->bmk", scf, f * f) / nc - f_mu * f_mu).clamp(min=0.0).sqrt()
        cat_z_f = ((f - f_mu) / (f_sd + 1e-3)).clamp(-5.0, 5.0) * has_oth[..., None]
        # 7 local sub-cluster twin differences
        loc_raw = torch.stack([f[..., 0], f[..., 1], f[..., 3], f[..., 4], simf[..., 0], simf[..., 1], simf[..., 4]], -1)
        loc_mu = torch.einsum("bmn,bnk->bmk", scf, loc_raw) / nc
        loc_sd = (torch.einsum("bmn,bnk->bmk", scf, loc_raw * loc_raw) / nc - loc_mu * loc_mu).clamp(min=0.0).sqrt()
        lw = torch.softmax((S_cc.float() / 0.10).masked_fill(~same_oth, -1e4), dim=-1) * same_oth.float()
        loc_nb = torch.einsum("bmn,bnk->bmk", lw, loc_raw)
        g_loc = ((loc_raw - loc_nb) / (loc_sd + 1e-3)).clamp(-5.0, 5.0) * has_oth[..., None]
        # 4 same-cat history cos + pair_cv nonzero count
        sc_h = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]) & h_mask[:, None, :]
        sc_any = sc_h.any(-1)
        sc_cnt = sc_h.sum(-1).float().clamp(min=1.0)
        sc_max = torch.where(sc_any, S_hz.float().masked_fill(~sc_h, -2.0).max(-1).values, torch.full((B, M), -1.0, device=cn.device))
        sc_mean = (S_hz.float() * sc_h.float()).sum(-1) / sc_cnt * sc_any.float()
        scm_mu = (scf @ sc_max[..., None])[..., 0] / nc[..., 0]
        scm_sd = ((scf @ (sc_max * sc_max)[..., None])[..., 0] / nc[..., 0] - scm_mu * scm_mu).clamp(min=0.0).sqrt()
        sc_max_z = ((sc_max - scm_mu) / (scm_sd + 1e-3)).clamp(-5.0, 5.0) * has_oth
        pcv_nnz = (b["pair_cv"] > 0).sum(-1).float().log1p() if "pair_cv" in b else torch.zeros(B, M, device=cn.device)
        g_hist = torch.stack([sc_max, sc_mean, sc_max_z, pcv_nnz], -1)
        out = torch.cat([g_loc, g_hist], -1) * w[..., None]
        return out, cat_z_f * w[..., None], same_cat, S_cc


def hz_xcols(b, S, sim, c_mask, h_mask, n_c, n_h, h_all=None):
    """--xcols (25.11): z-score f1..f5 и 6 явных сходств в ленте (11), перцентиль f в ленте (5), max cos кандидата по каждому из 10 типов
    событий (10), log-счёт и доля событий категории кандидата в истории (2), log-счёт по типам (10), давность последнего события той же
    категории и флаг (2), доля категории в ленте (1). Всё без градиента (входы — сырые эмбеддинги и признаки)."""
    with torch.no_grad(), torch.autocast(device_type=S.device.type, enabled=False):
        S = S.float()
        B, M, H = S.shape
        w = c_mask[..., None].float()
        f = b["c_f"].float()
        raw = torch.cat([f, sim.float()], -1)
        nc3 = n_c[..., None]
        mu = (raw * w).sum(1, keepdim=True) / nc3
        sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(nc3).sqrt()
        z = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
        vm = c_mask[:, None, :, None].float()
        gt = (f[:, :, None, :] > f[:, None, :, :]).float()
        eq = (f[:, :, None, :] == f[:, None, :, :]).float()
        pct = (((gt + 0.5 * eq) * vm).sum(2) - 0.5) / (nc3 - 1).clamp(min=1.0) * w
        hm = h_mask[:, None, :]
        ha = hm if h_all is None else h_all[:, None, :]   # --hist-noemb: счётчики категории / типа по всем событиям, косинусы — по событиям с эмбеддингом
        et = b["h_et"]
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]) & ha
        mx, bt = [], []
        for t in range(1, 11):
            mt = (et == t)[:, None, :] & hm
            v = S.masked_fill(~mt, -2.0).max(-1).values
            mx.append(torch.where(mt.any(-1), v, torch.full_like(v, -1.0)))
            bt.append((same & (et == t)[:, None, :]).sum(-1).float().log1p())
        cnt = same.sum(-1).float()
        share = cnt / n_h.clamp(min=1.0)
        has = same.any(-1)
        first = torch.where(has, same.float().argmax(-1).float(), torch.full_like(cnt, 256.0))
        rec = first.log1p() / math.log(257.0)
        samef = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :]
        share_f = samef.sum(-1).float() / n_c
        out = torch.cat([z, pct, torch.stack(mx, -1), torch.stack([cnt.log1p(), share], -1), torch.stack(bt, -1),
                         torch.stack([rec, has.float(), share_f], -1)], -1)
        return out * w


NXCAT = 17   # --hz-cat: столбцы внутри (ленты, категории)


def hz_catcols(b, sim, c_mask):
    """--hz-cat (08.12, H39): место кандидата среди товаров ЕГО категории в ленте: z-score f1..f5 и 6 сходств (11), перцентиль f (5),
    log числа товаров категории (1). Раньше все относительные столбцы (hz_xcols) считались по всей ленте. В псевдо-лентах — нули (состав набора выдаёт позитив)."""
    with torch.no_grad(), torch.autocast(device_type=sim.device.type, enabled=False):
        w = c_mask[..., None].float()
        f = b["c_f"].float()
        raw = torch.cat([f, sim.float()], -1) * w
        g = ((b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :] & c_mask[:, :, None]).float()      # [B, M, M]
        n = g.sum(-1, keepdim=True).clamp(min=1.0)
        mu = g @ raw / n
        sd = (g @ (raw * raw) / n - mu * mu).clamp(min=0.0).sqrt()
        z = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * (n > 1.5).float()
        cmp = (f[:, :, None, :] > f[:, None, :, :]).float() + 0.5 * (f[:, :, None, :] == f[:, None, :, :]).float()
        pct = ((cmp * g[..., None]).sum(2) - 0.5) / (n - 1.0).clamp(min=1.0)
        out = torch.cat([z, pct, n.log() / 5.0], -1) * w
        return out * 0.0 if "is_pseudo" in b else out


class HzAttn(nn.Module):
    """Многоголовое внимание (25.11, arch hz): Q, K, V — отдельные матрицы; аддитивное смещение логитов по головам (cos-приор);
    выход каждой головы умножается на sigmoid(W·запрос) (гейт) до выходной проекции."""

    def __init__(self, d, heads, dropout, gate=True):
        super().__init__()
        self.h, self.dh, self.drop = heads, d // heads, dropout
        self.q, self.k, self.v, self.o = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.g = nn.Linear(d, d) if gate else None

    def forward(self, xq, xkv, valid, bias=None):
        B, M, d = xq.shape
        N = xkv.shape[1]
        q = self.q(xq).view(B, M, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        m = torch.zeros(B, 1, 1, N, device=xq.device).masked_fill(~valid[:, None, None, :], -1e4)
        if bias is not None:
            m = m + bias
        else:
            m = m.expand(B, self.h, M, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=m.to(q.dtype), dropout_p=self.drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, M, d)
        if self.g is not None:
            out = out * torch.sigmoid(self.g(xq))
        return self.o(out)


class HistoryBiGRU(nn.Module):
    """--hist-bigru (08.12, Слагаемое 4): двунаправленный GRU по [user, history] вместо self-attention.
    Перенос механизма половины B (b1-ctrl-bigru) с безопасной компактизацией валидных токенов влево:
    дырки в h_mask (например hemb < 0 или make_pseudo) и правый паддинг не искажают рекуррентные состояния."""

    def __init__(self, d):
        super().__init__()
        assert d % 2 == 0, "--hist-bigru требует чётного d"
        self.newest_first = nn.GRU(d, d // 2, batch_first=True)
        self.oldest_first = nn.GRU(d, d // 2, batch_first=True)
        self.output = nn.Linear(d, d)

    def forward(self, _xq, xkv, valid, _bias=None):
        B, L, D = xkv.shape
        dev = xkv.device
        order = (~valid).to(torch.int8).argsort(dim=1, stable=True)
        n_valid = valid.sum(dim=1, keepdim=True)
        slots = torch.arange(L, device=dev)[None, :]
        cmask = slots < n_valid
        ord_d = order[..., None].expand(B, L, D)
        compact = xkv.gather(1, ord_d).masked_fill(~cmask[..., None], 0.0)
        rev_slots = torch.where(cmask, (n_valid - 1 - slots).clamp(min=0), slots)
        rev_d = rev_slots[..., None].expand(B, L, D)
        with torch.autocast(device_type=dev.type, enabled=False):
            x32 = compact.float()
            newest, _ = self.newest_first(x32)
            oldest, _ = self.oldest_first(x32.gather(1, rev_d))
        oldest = oldest.gather(1, rev_slots[..., None].expand(B, L, oldest.size(-1)))
        upd = self.output(torch.cat([newest, oldest], dim=-1))
        upd = upd.masked_fill(~cmask[..., None], 0.0).to(xkv.dtype)
        out = torch.zeros_like(xkv)
        out.scatter_(1, ord_d, upd)
        return out


class HzLayer(nn.Module):
    """Слой pre-norm: внимание (к себе или к памяти) или HistoryBiGRU + FFN ширины ffn·d, GELU."""

    def __init__(self, d, heads, dropout, ffn=2, gate=True, bigru=False):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = HistoryBiGRU(d) if bigru else HzAttn(d, heads, dropout, gate)
        self.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.dr = nn.Dropout(dropout)

    def forward(self, x, mem, valid, bias=None):
        h = self.n1(x)
        x = x + self.dr(self.att(h, h if mem is None else mem, valid, bias))
        return x + self.dr(self.ff(self.n2(x)))


class HzRetrieval(nn.Module):
    """Поиск в духе TabR (25.11): для кандидата k событий истории с max cos (связанные covis — первыми, если есть pair_cv);
    вес = softmax(−‖k_c − k_h‖² + a·cos + β[тип события], обучаемый «сток»), k = Linear(128→64) от сырых эмбеддингов;
    значение = LN(E_тип + E_источник + E_давность[⌊log2(1+j)⌋] + MLP(k_c − k_h)); выход — Linear(d, d) с нулевой инициализацией."""

    def __init__(self, d, k=16, kd=64, quota=0):
        super().__init__()
        self.kn = k
        self.quota = int(quota)
        self.key = nn.Linear(128, kd, bias=False)
        self.a = nn.Parameter(torch.tensor(4.0))
        self.beta = nn.Embedding(32, 1)
        nn.init.zeros_(self.beta.weight)
        self.sink = nn.Parameter(torch.zeros(()))
        self.et, self.src, self.recb = nn.Embedding(32, d), nn.Embedding(32, d), nn.Embedding(10, d)
        self.diff = nn.Sequential(nn.Linear(kd, 128), nn.ReLU(), nn.Linear(128, d))
        self.vn = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cn, hn, S, h_mask, het, hsrc, prio=None):
        B, M, H = S.shape
        k = min(self.kn, H)
        with torch.no_grad():
            ks = S.float().masked_fill(~h_mask[:, None, :], -3.0)
            if prio is not None:
                ks = ks + prio
            if self.quota > 0 and k > self.quota:
                q = self.quota
                k_main = k - q
                idx1 = ks.topk(k_main, -1).indices                             # [B, M, k-q]
                pos_h = torch.arange(H, device=S.device)[None, :]
                rare = h_mask & ((het != 1) | (pos_h >= 96))                   # [B, H]
                ks_q = ks + rare[:, None, :].float() * 10.0
                ks_q = ks_q.masked_fill(~h_mask[:, None, :], -50.0)
                ks_q = ks_q.scatter(-1, idx1, -1e4)
                idx2 = ks_q.topk(q, -1).indices                                # [B, M, q]
                idx = torch.cat([idx1, idx2], dim=-1)                          # [B, M, k]
            else:
                idx = ks.topk(k, -1).indices                                   # [B, M, k]
        bi = torch.arange(B, device=S.device)[:, None, None]
        ok = h_mask[bi, idx]
        et_s, src_s = het[bi, idx], hsrc[bi, idx]
        with torch.autocast(device_type=S.device.type, enabled=False):
            kc = self.key(cn.float())
            kh = self.key(hn.float())
            dl = kc[:, :, None, :] - kh[bi, idx]                              # [B, M, k, kd]
            lg = -(dl ** 2).sum(-1) + self.a * S.float().gather(-1, idx) + self.beta(et_s)[..., 0]
            lg = torch.cat([lg.masked_fill(~ok, -1e4), self.sink.expand(B, M, 1)], -1)
            wt = torch.softmax(lg, -1)[..., :k]
        rb = torch.log2(1.0 + idx.float()).floor().long().clamp(max=9)
        val = self.vn(self.et(et_s) + self.src(src_s) + self.recb(rb) + self.diff(dl))
        z = (wt[..., None].to(val.dtype) * val).sum(2)
        return self.out(z)


class HzRivalRetrieval(nn.Module):
    """--rival-ret K (08.12): TabR-поиск по K ближайшим соперникам той же категории в ленте (кандидат x двойник).
    В отличие от скалярных средних (--cat-ctx/--cat-local), сравнивает кандидата с каждым из K ближайших
    двойников попарно по разности эмбеддингов (key_i - key_j) и 18 признакам (f1..f5, sim, covis, istat, lead, S_cc).
    Нулевая инициализация выхода; на псевдо-лентах пропускается."""

    def __init__(self, d, k=8, kd=64):
        super().__init__()
        self.kn = k
        self.key = nn.Linear(128, kd, bias=False)
        self.a = nn.Parameter(torch.tensor(4.0))
        self.fw = nn.Linear(18, 1, bias=False)
        nn.init.zeros_(self.fw.weight)
        self.sink = nn.Parameter(torch.zeros(()))
        self.diff = nn.Sequential(nn.Linear(kd + 18, 128), nn.GELU(), nn.Linear(128, d))
        self.vn = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cn, b, sim, c_mask, same_cat=None, S_cc=None):
        B, M = c_mask.shape
        if M <= 1:
            return torch.zeros(B, M, self.out.out_features, dtype=cn.dtype, device=cn.device)
        k = min(self.kn, M - 1)
        with torch.no_grad(), torch.autocast(device_type=cn.device.type, enabled=False):
            cnf = cn.float()
            S = S_cc.float() if S_cc is not None else torch.einsum("bmd,bnd->bmn", cnf, cnf)
            sc = same_cat if same_cat is not None else (
                (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :] & c_mask[:, :, None]
            )
            eye = torch.eye(M, dtype=torch.bool, device=cn.device)[None]
            same_oth = sc & ~eye
            ks = S.masked_fill(~same_oth, -3.0)
            idx = ks.topk(k, -1).indices                                       # [B, M, k]
            bi = torch.arange(B, device=cn.device)[:, None, None]
            mi = torch.arange(M, device=cn.device)[None, :, None]
            ok = same_oth[bi, mi, idx]
            s_ij = S[bi, mi, idx].masked_fill(~ok, 0.0)
            z2 = torch.zeros(B, M, 2, dtype=torch.float32, device=cn.device)
            cv2 = b["c_cv"][..., :2].float() if "c_cv" in b else z2
            is2 = b["c_ist"][..., [0, 2]].float() if "c_ist" in b else z2
            ld2 = b["c_lead"][..., [2, 4]].float() if "c_lead" in b else z2
            feat = torch.cat([b["c_f"].float(), sim.float(), cv2, is2, ld2], -1) # [B, M, 17]
            dfeat = (feat[:, :, None, :] - feat[bi, idx]).clamp(-5.0, 5.0)
            pair_f = torch.cat([dfeat, s_ij[..., None]], -1) * ok[..., None].float()  # [B, M, k, 18]
        with torch.autocast(device_type=cn.device.type, enabled=False):
            kc = self.key(cn.float())                                          # [B, M, kd]
            dl = (kc[:, :, None, :] - kc[bi, idx]) * ok[..., None].float()     # [B, M, k, kd]
            lg = -(dl ** 2).sum(-1) + self.a * s_ij + self.fw(pair_f)[..., 0]
            lg = torch.cat([lg.masked_fill(~ok, -1e4), self.sink.expand(B, M, 1)], -1)
            wt = torch.softmax(lg, -1)[..., :k]
            val = self.vn(self.diff(torch.cat([dl, pair_f], -1)))
            z = (wt[..., None] * val).sum(2)
            out = self.out(z) * c_mask[..., None].float()
        return out


# =============================================================================== model
class Ranker(nn.Module):
    def __init__(self, d=128, layers=2, hist_layers=1, heads=4, dropout=0.1, xf=False, aux=False, nxt=False,
                 xf_mode="both", istat=False, catf=False, bias_mlp=False, istat2=False, hf=False, fcat=False, idemb_n=0, cpop=False, covis=False, act="relu", hist_norm=False, arch="trans", pair_hist=False, pair_topk=0, pair_last=0, pair_cv=False, pair_stages=1, pair_heads=1, pair_sel="cos", pair_jit=False, pair_w=1, fut=False, past=False, aux_hist=False, item_mlp=False, lead=False, covis_seq=False, ret=(False, False), fut_in=(False, 0.0), cfv=False, xcols=False, hz=None, xin_k=0, hist_noemb=False, cat_ctx=False, pseudo_head=False, cat_local=False, hist_bigru=False, rival_ret=0, ret_quota=0):
        super().__init__()
        self.xcols = bool(xcols)   # --xcols (25.11): доп. столбцы в ленте (hz_xcols) + линейный обход в скор
        self.cat_ctx = bool(cat_ctx)
        self.pseudo_head = bool(pseudo_head)
        self.cat_local = bool(cat_local)
        self.hist_bigru = bool(hist_bigru)
        self._num = None
        # --fut-in (21.11, H16 LUPI): привилегированный вход — max cos кандидата с событиями пользователя после ленты (23_fut.py);
        # только при обучении (self.training и есть b["futx"]), с вероятностью fut_in_drop ленте его не дают; на оценке — нули
        self.fut_in, self.fut_in_drop = bool(fut_in[0]), float(fut_in[1])
        # учитель-отборщик (20.11, --aux-ret / --ret-feat): вектор пользователя (4 запроса внимания по истории + эмбеддинг
        # пользователя) и вектор товара (содержание + категория); цель — «товар попал в ленту этого пользователя» против
        # товаров той же категории из чужих лент батча. --ret-feat: cos(пользователь, кандидат) и его z-score в ленте — признак кандидата
        self.ret_aux, self.ret_feat = bool(ret[0]), bool(ret[1])
        self.ret = self.ret_aux or self.ret_feat
        self.ret_out = None
        if self.ret:
            self.ret_q = nn.Parameter(torch.randn(4, d) * 0.02)
            self.ret_uin = nn.Linear(128, d)
            self.ret_u = nn.Sequential(nn.Linear(5 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.ret_v = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            self.ret_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.lead = lead
        self.xin_k = int(xin_k)      # --xin (05.12, J7): число доп. входов кандидата
        self.hist_noemb = bool(hist_noemb)   # --hist-noemb (05.12): события без эмбеддинга — токены истории с обучаемой меткой
        if self.hist_noemb:
            assert arch == "hz", "--hist-noemb сделан только для --arch hz"
            self.noemb = nn.Parameter(torch.zeros(d))
        self.cfv = cfv                # --cfv (22.11, H11): CF-сходства кандидата с историей (28_cfvec.py)
        self._cf_pair = None
        self.covis_seq = covis_seq
        self.aux_hist = aux_hist
        self.cpop = cpop
        self.covis = covis
        self.past = past
        self.idemb_n = idemb_n
        if idemb_n:   # эмбеддинги id частых товаров: старт с нуля = сеть начинает как без них
            self.idemb = nn.Embedding(idemb_n, IDEMB_DIM, padding_idx=0)
            nn.init.zeros_(self.idemb.weight)
            self.idproj_c = nn.Linear(IDEMB_DIM, d)
            self.idproj_h = nn.Linear(IDEMB_DIM, d)
        self.istat2 = istat2
        self.hf = hf
        self.fcat = fcat
        self.d = d
        self.xf = xf
        self.xf_mode = xf_mode
        self.istat = istat
        self.catf = catf
        self.bias_mlp = bias_mlp
        self.aux = aux
        self.nxt = nxt
        self.nxt_loss = None
        im = item_mlp if isinstance(item_mlp, tuple) else (bool(item_mlp), 2, False)   # (вкл, ширина скрытого слоя / d, film)
        self.item = ItemTower(d, im[1], im[2]) if im[0] else nn.Linear(128, d)
        self.item_film = bool(im[0] and im[2])
        self.cat = nn.Embedding(256, d)
        self.et = nn.Embedding(32, d)
        self.src = nn.Embedding(32, d)
        self.rec = nn.Embedding(257, d)
        self.user = nn.Linear(128, d)
        nx = {"both": 3 + len(FEATS), "pop": 3, "fz": len(FEATS)}[xf_mode] if xf else 0
        nx += (NIST + 2) if istat else 0
        nx += 4 if catf else 0
        nx += NIST2 if istat2 else 0
        nx += NHF if hf else 0
        nx += NCPOP if cpop else 0
        nx += (NCV + 2) if covis else 0
        nx += (NPAST + 2) if past else 0
        nx += (NLEAD + 2) if lead else 0
        nx += 2 * xin_k
        nx += (NSEQ + 1) if covis_seq else 0
        nx += 1 if aux_hist else 0
        nx += 2 if self.ret_feat else 0
        nx += NCFV if cfv else 0
        nx += 4 if self.fut_in else 0
        nx += NXC if self.xcols else 0
        nx += NCATCTX if self.cat_ctx else 0
        nx += NCATLOC if self.cat_local else 0
        self.hz_cat = bool((hz or {}).get("cat", False)) and arch == "hz" and self.xcols
        nx += NXCAT if self.hz_cat else 0
        self.cnum =nn.Sequential(nn.Linear(len(FEATS) + 1 + NSIM + 2 + nx, d), nn.GELU(), nn.Linear(d, d))
        self.user_type = nn.Parameter(torch.zeros(d))
        if self.hist_bigru and arch != "hz":
            self.hist_enc = nn.ModuleList([HzLayer(d, heads, dropout, 2, True, bigru=True) for _ in range(hist_layers)])
            self.hist_enc_n = nn.LayerNorm(d) if hist_norm else None
        else:
            enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation=act, batch_first=True, norm_first=True)
            self.hist_enc = nn.TransformerEncoder(enc, hist_layers, norm=nn.LayerNorm(d) if hist_norm else None, enable_nested_tensor=False)
            self.hist_enc_n = None
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, activation=act, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.norm = nn.LayerNorm(d)
        self.arch = arch
        self.pair_hist = pair_hist
        self.pair_topk = pair_topk
        self.pair_last = pair_last
        self.pair_cv = pair_cv
        self.pair_stages = pair_stages
        self.pair_heads = pair_heads
        self.pair_sel = pair_sel
        self.pair_jit = pair_jit       # обучение: число отбираемых событий случайно на каждом батче (k/2..2k), инференс — как задано
        self.sel_loss = None
        if arch in ("pair", "hybrid") and pair_sel == "learn":
            # обучаемая мера «это событие говорит о кандидате»: cos(A c, A h) + бонус за категорию; старт с сырого cos (A = I).
            # Учится только своей вспомогательной потерей (ранкер «мягкий максимум сходства»), отбор по ней недифференцируем.
            self.sel_A = nn.Parameter(torch.eye(128))
            self.sel_cw = nn.Parameter(torch.zeros(()))
            self.sel_lt = nn.Parameter(torch.tensor(math.log(0.05)))
            self.sel_scale = nn.Parameter(torch.tensor(20.0))
        if arch in ("pair", "hybrid"):   # вторая архитектура: явные парные взаимодействия кандидат x событие истории (target attention), без трансформера по истории
            p, q = 48 * pair_w, 32 * pair_w          # pair_w — множитель ширины парного MLP (1 = как было)
            qh = 24                 # при нескольких головах: размер вектора одной головы
            gout = 1 + q if pair_heads == 1 else pair_heads * (1 + qh)
            zdim = 2 * q if pair_heads == 1 else pair_heads * qh
            self.pair_qh = qh
            self.pair_c = nn.Linear(d, p)
            self.pair_h = nn.Linear(d, p)
            # вход пары: c, h, c*h, явные сходства. Только c*h не даёт сети важность события самого по себе (тип, давность)
            self.pair_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0) + (2 if cfv else 0), 128 * pair_w), nn.GELU(), nn.Dropout(dropout), nn.Linear(128 * pair_w, gout))
            self.pair_user = nn.Linear(128, d)
            self.pair_out = nn.Sequential(nn.Linear(d + d + zdim + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
            if self.cat_local:
                self.pair_ctx = HzLayer(d, heads, dropout, 2, gate=True)
                self.pair_ctx_n = nn.LayerNorm(d)
                self.pair_scat = nn.Parameter(torch.linspace(0.0, 6.0, heads))
                scos_p = torch.tensor([0.0, 4.0, 0.0, 6.0][:heads] + [0.0] * max(0, heads - 4))
                self.pair_scos = nn.Parameter(scos_p)
                self.pair_seye = nn.Parameter(torch.zeros(heads))
            else:
                ctx = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
                self.pair_ctx = nn.TransformerEncoder(ctx, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
            if arch == "hybrid":   # гибрид: трансформер и парное внимание в одной сети, смешение их представлений кандидата
                self.hyb_mix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
            if pair_stages > 1:   # второй проход: кандидат, уточнённый первым проходом и соседями по ленте, заново смотрит на те же события
                self.pair2_c = nn.Linear(d, p)
                self.pair2_hp = nn.Linear(p, p)      # проекции событий считаются один раз (pair_h), второй проход переводит их в своё пространство
                self.pair2_g = nn.Sequential(nn.Linear(3 * p + 4 + (2 if pair_cv else 0) + (2 if covis_seq else 0) + (2 if cfv else 0), 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, gout))
                self.pair2_out = nn.Sequential(nn.Linear(d + d + zdim + 1, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
                if self.cat_local:
                    self.pair2_ctx = HzLayer(d, heads, dropout, 2, gate=True)
                    self.pair2_ctx_n = nn.LayerNorm(d)
                else:
                    ctx2 = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
                    self.pair2_ctx = nn.TransformerEncoder(ctx2, 1, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
        if self.pseudo_head:
            self.head_pseudo = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
        if self.cat_local:
            self.cat_fcat_w = nn.Embedding(256, len(FEATS) * d)
            nn.init.zeros_(self.cat_fcat_w.weight)
        if self.xcols:   # линейный обход: скор += Linear(все числовые столбцы), старт с нуля
            self.lin_by = nn.Linear(len(FEATS) + 1 + NSIM + 2 + nx, 1)
            nn.init.zeros_(self.lin_by.weight)
            nn.init.zeros_(self.lin_by.bias)
        if arch == "hz":   # 25.11: трансформер в стиле hivaze (свой код)
            hz = dict(hz or {})
            ffn, nb, rk, gate = hz.get("ffn", 2), hz.get("blocks", 2), hz.get("ret", 16), hz.get("gate", True)
            self.hz_hn, self.hz_cn, self.hz_mn = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
            self.hz_eu = nn.Linear(128, d)                                  # e_кандидата ⊙ e_пользователя
            self.hz_enc = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate, bigru=self.hist_bigru) for _ in range(hist_layers)])
            self.hz_ret = HzRetrieval(d, rk, quota=ret_quota) if rk > 0 else None
            self.hz_rret = HzRivalRetrieval(d, int(rival_ret)) if int(rival_ret) > 0 else None
            self.hz_cross = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate) for _ in range(nb)])
            self.hz_self = nn.ModuleList([HzLayer(d, heads, dropout, ffn, gate) for _ in range(nb)])
            self.hz_prior = nn.Parameter(torch.linspace(0.0, 8.0, heads))   # cos-приор логитов cross-attention, своя сила у головы
            if self.cat_ctx:
                self.hz_scat = nn.Parameter(torch.linspace(0.0, 6.0, heads))
                scos_init = torch.tensor([0.0, 4.0, 0.0, 6.0][:heads] + [0.0] * max(0, heads - 4))
                self.hz_scos = nn.Parameter(scos_init)
                self.hz_seye = nn.Parameter(torch.zeros(heads))
            if self.hz_cat:   # внимание кандидат × кандидат: свои у голов надбавки «та же категория» и «похожесть» (как cos-приор у внимания к истории)
                self.hz_sc = nn.Parameter(torch.linspace(0.0, 3.0, heads))
                self.hz_ss = nn.Parameter(torch.linspace(0.0, 4.0, heads))
            del self.dec, self.hist_enc, self.hist_enc_n
        if nxt:   # самообучение: по истории без последнего события предсказать это событие (InfoNCE)
            self.nxt_q = nn.Linear(d, d)
            self.nxt_k = nn.Linear(d, d)
        if aux:   # вспомогательная голова: порядок боевого ранкера (дистилляция pos)
            self.head_prod = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
        self.fut = fut
        self.fut_out = None
        if fut:   # вспомогательная голова: «будущее намерение» (на что пользователь смотрел после ленты), только при обучении
            self.head_fut = nn.Sequential(nn.Linear(d + NSIM, d), nn.GELU(), nn.Linear(d, 1))
        self.pos_bias = nn.Embedding(301, 1)
        nn.init.zeros_(self.pos_bias.weight)
        if fcat:   # свой «наклон» по каждому f (z-score в ленте) для каждой категории: «в мебели ближе = лучше»
            self.fcat_w = nn.Embedding(256, len(FEATS) * d)
            nn.init.zeros_(self.fcat_w.weight)
        if hf:   # f4/f5 событий истории -> добавка к токену истории
            self.hf_proj = nn.Linear(3, d)
            nn.init.zeros_(self.hf_proj.weight)
            nn.init.zeros_(self.hf_proj.bias)
        if bias_mlp:   # сдвиг зависит не только от позиции: длина ленты, длина истории, относительная позиция
            self.bias_net = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.bias_net[2].weight)
            nn.init.zeros_(self.bias_net[2].bias)

    @staticmethod
    def sims(cn, un, hn, hmask):
        """Явные сходства кандидата с пользователем и историей: [B, M, NSIM]."""
        s_user = (cn * un[:, None, :]).sum(-1)
        S = cos_matrix(cn, hn)
        neg = torch.finfo(S.dtype).min
        Sm = S.masked_fill(~hmask[:, None, :], neg)
        has = hmask.any(1)[:, None]
        s_max = torch.where(has, Sm.max(-1).values, torch.full_like(s_user, -1))
        k20 = min(20, Sm.shape[-1])
        h20 = hmask[:, :k20].any(1)[:, None]
        s_max20 = torch.where(h20, Sm[:, :, :k20].max(-1).values, torch.full_like(s_user, -1))
        k5 = min(5, Sm.shape[-1])
        top5 = Sm.topk(k5, dim=-1).values
        top5 = torch.where(top5 > neg / 2, top5, torch.full_like(top5, -1)).mean(-1)
        hm = (hn * hmask[..., None]).sum(1) / hmask.sum(1, keepdim=True).clamp(min=1)
        s_mean = (cn * F.normalize(hm, dim=-1)[:, None, :]).sum(-1)
        cnt = (Sm > 0.8).sum(-1).float().log1p()
        return torch.stack([s_user, s_max, s_max20, top5, s_mean, cnt], -1)

    def _encode_hist(self, mem, mmask):
        if self.hist_bigru:
            for L in self.hist_enc:
                mem = L(mem, None, mmask)
            return self.hist_enc_n(mem) if self.hist_enc_n is not None else mem
        return self.hist_enc(mem, src_key_padding_mask=~mmask)

    def _pair_forward(self, b, cn, hn, un, cand, hist, c_mask, h_mask, cat_same=None, S_cc=None):
        """Для каждой пары (кандидат, событие) MLP считает вес внимания и вектор; пулинг по истории — внимание двух температур и счётчик совпадений."""
        S = cos_matrix(cn.float(), hn.float())
        same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]).float()
        cvp = b["pair_cv"].float() if self.pair_cv else None
        csq = b["pair_seq"].float() if self.covis_seq else None
        cfp = self._cf_pair if self.cfv else None
        if self.pair_hist:                    # контекст истории: событие видит соседние события (иначе пары независимы)
            utok = (self.user(un) + self.user_type)[:, None, :]
            mm = torch.cat([torch.ones(hist.shape[0], 1, dtype=torch.bool, device=hist.device), h_mask], 1)
            hist = self._encode_hist(torch.cat([utok, hist], 1), mm)[:, 1:]
        hp = self.pair_h(hist)
        hm = h_mask[:, None, :]
        self.sel_loss = None
        Sl = None
        if self.pair_sel == "learn":
            with torch.autocast(device_type=cn.device.type, enabled=False):
                cl = F.normalize(cn.float() @ self.sel_A, dim=-1)
                hl = F.normalize(hn.float() @ self.sel_A, dim=-1)
                Sl = torch.einsum("bmd,bhd->bmh", cl, hl) + self.sel_cw * same
                if self.training and "target" in b:
                    has = h_mask.any(1)[:, None]
                    tau = self.sel_lt.exp()
                    r = torch.where(has, tau * torch.logsumexp(Sl.masked_fill(~hm, -1e4) / tau, -1), torch.zeros((), device=Sl.device))
                    r = (r * self.sel_scale).masked_fill(~c_mask, -1e4)
                    y = b["target"].float() * c_mask.float()
                    ok = y.sum(1) > 0
                    if ok.any():
                        lp = r - torch.logsumexp(r, 1, keepdim=True)
                        self.sel_loss = -((lp * y).sum(1)[ok] / y.sum(1)[ok]).mean()
        ktop, klast = self.pair_topk, self.pair_last
        if self.training and self.pair_jit and ktop > 0:
            ktop = int(torch.randint(max(1, ktop // 2), 2 * ktop + 1, ()).item())
            klast = int(torch.randint(max(0, klast // 2), 2 * klast + 1, ()).item())
        if ktop > 0 and hist.shape[1] > ktop + klast:
            # жёсткий отбор (как SIM): события, ближайшие к кандидату по cos, плюс всегда последние — внимание считаем только по ним
            bb, mm_, hh = S.shape
            if self.pair_sel == "learn":
                # отбор по обученной мере; связанные covis события — в первую очередь, как в отборе по cos
                ks = (Sl.detach() + ((cvp > 0).float() if cvp is not None else 0.0)).masked_fill(~hm, -2.0).clone()
            elif self.pair_sel == "cat":
                # отбор как в SIM (hard search по категории): события той же категории, что кандидат, от свежих к старым; затем остальные по свежести
                rec = 1.0 - torch.arange(hh, device=S.device, dtype=S.dtype)[None, None, :] / hh
                ks = (2.0 * same + rec).masked_fill(~hm, -2.0).clone()
            else:
                ks = (S + (cvp > 0).float()).masked_fill(~hm, -2.0).clone() if cvp is not None else S.masked_fill(~hm, -2.0).clone()   # связанные covis события — в первую очередь
            ks[:, :, :klast] = -3.0                 # последние события берём отдельно, без дублей
            top = ks.topk(ktop, -1).indices
            last = torch.arange(klast, device=S.device)[None, None, :].expand(bb, mm_, -1)
            idx = torch.cat([last, top], -1)
            S = S.gather(-1, idx)
            same = same.gather(-1, idx)
            cvp = cvp.gather(-1, idx) if cvp is not None else None
            csq = csq.gather(2, idx[..., None].expand(-1, -1, -1, 2)) if csq is not None else None
            cfp = (cfp[0].gather(-1, idx), cfp[1].gather(-1, idx)) if cfp is not None else None
            hm = hm.expand(-1, mm_, -1).gather(-1, idx)
            hp = hp[torch.arange(bb, device=S.device)[:, None, None], idx]
        else:
            hp = hp[:, None, :, :].expand(-1, cand.shape[1], -1, -1)
        fs = [S, torch.exp(-((S - 0.9) / 0.05) ** 2), torch.exp(-((S - 0.75) / 0.1) ** 2), same]
        if cvp is not None:
            fs += [cvp / 8.0, (cvp > 0).float()]
        if csq is not None:
            fs += [csq[..., 0] / 8.0, csq[..., 1] / 8.0]
        if cfp is not None:
            fs += [cfp[0], cfp[1].float()]
        ext = torch.stack(fs, -1).to(cand.dtype)
        hsel = hp
        u = self.pair_user(un)[:, None, :].expand(-1, cand.shape[1], -1)

        pbias = None
        if self.cat_local:
            M_ = cand.shape[1]
            if "is_pseudo" in b:
                pbias = torch.zeros(1, 1, M_, M_, device=cand.device).masked_fill(
                    ~torch.eye(M_, dtype=torch.bool, device=cand.device)[None, None], -1e4)
            elif cat_same is not None:
                with torch.autocast(device_type=cand.device.type, enabled=False):
                    eye_f = torch.eye(M_, dtype=torch.float32, device=cand.device)[None, None]
                    pbias = (self.pair_scat.float()[None, :, None, None] * cat_same.float()[:, None]
                             + self.pair_scos.float()[None, :, None, None] * S_cc.float()[:, None]
                             + self.pair_seye.float()[None, :, None, None] * eye_f).masked_fill(
                        ~c_mask[:, None, None, :], -1e4)

        def stage(cin, fc, fh, fg, fout, fctx, fctx_n=None):
            """Один проход: для каждой пары вес внимания и вектор; пулинг двумя температурами и счётчик совпадений."""
            hv = fh(hsel) if fh is not None else hsel
            cpe = fc(cin)[:, :, None, :].expand(-1, -1, hv.shape[2], -1)
            out = fg(torch.cat([cpe, hv, cpe * hv, ext], -1))
            nh = self.pair_heads
            if nh == 1:
                a = out[..., 0].float()
                v = out[..., 1:].float()
                al = a.masked_fill(~hm, -1e4)
                z1 = (torch.softmax(al, -1)[..., None] * v).sum(2)
                z2 = (torch.softmax(al * 3.0, -1)[..., None] * v).sum(2)
                zs = torch.cat([z1, z2], -1)
            else:                                    # несколько независимых голов: каждая выбирает свой аспект истории
                a = out[..., :nh].float()
                v = out[..., nh:].float().view(*out.shape[:-1], nh, self.pair_qh)
                al = a.masked_fill(~hm[..., None], -1e4)
                zs = (torch.softmax(al, 2)[..., None] * v).sum(2).flatten(-2)
                a = a[..., 0]
            cnt = (torch.sigmoid(a) * hm.float()).sum(-1, keepdim=True).log1p()
            x = fout(torch.cat([cin, u.to(cin.dtype), zs.to(cin.dtype), cnt.to(cin.dtype)], -1))
            if self.cat_local:
                return fctx_n(fctx(x, None, c_mask, pbias))
            if "is_pseudo" in b:
                diag = ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
                return fctx(x, mask=diag)
            return fctx(x, src_key_padding_mask=~c_mask)

        x = stage(cand, self.pair_c, None, self.pair_g, self.pair_out, self.pair_ctx, getattr(self, "pair_ctx_n", None))
        if self.pair_stages > 1:
            x = x + stage(x, self.pair2_c, self.pair2_hp, self.pair2_g, self.pair2_out, self.pair2_ctx, getattr(self, "pair2_ctx_n", None))
        return x

    def forward(self, b, both=False):
        c_mask, h_mask = b["c_mask"], b["h_mask"]
        h_all = b["h_all"] if (self.hist_noemb and "h_all" in b) else h_mask   # --hist-noemb: и события без эмбеддинга
        cn = F.normalize(b["c_emb"].float(), dim=-1)
        hn = F.normalize(b["h_emb"].float(), dim=-1)
        un = F.normalize(b["user"].float(), dim=-1)
        sim = self.sims(cn, un, hn, h_mask)
        B, M = c_mask.shape
        H = h_mask.shape[1]
        n_c = c_mask.sum(1, keepdim=True).float()
        n_h = h_mask.sum(1, keepdim=True).float()
        ctx = torch.stack([n_c.log1p().expand(B, M), n_h.log1p().expand(B, M)], -1) / 6
        num = torch.cat([b["c_f"], b["c_missing"][..., None], sim, ctx], -1)
        if self.hf:
            # насколько кандидат по f4/f5 (свойства товара) похож на то, что человек обычно смотрит
            hfv = b["h_f"].float()
            kn = hfv[..., 2] * h_mask.float()                                   # [B, H]
            k10 = kn.clone()
            k10[:, 10:] = 0
            mu = (hfv[..., :2] * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)     # [B, 2]
            mu10 = (hfv[..., :2] * k10[..., None]).sum(1) / k10.sum(1, keepdim=True).clamp(min=1)
            cf45 = b["c_f"][..., 3:5].float()                                    # f4, f5 кандидатов
            has = (kn.sum(1) > 0).float()[:, None, None]
            has10 = (k10.sum(1) > 0).float()[:, None, None]
            frac = (kn.sum(1, keepdim=True) / n_h.clamp(min=1)).expand(B, M)
            hfx = torch.cat([(cf45 - mu[:, None, :]).abs() * has, (cf45 - mu10[:, None, :]).abs() * has10,
                             frac[..., None]], -1)
            num = torch.cat([num, hfx], -1)
        if self.cpop:
            # популярность в своём периоде (чужие ленты опорной выборки) + z-score в ленте
            cp = b["c_cpop"].float()
            w = c_mask[..., None].float()
            raw = cp[..., :2]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zc = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, cp, zc], -1)
        if self.covis:
            # совместная встречаемость кандидата с историей (16_covis.py) + z-score cv30/cv256 в ленте
            cvf = b["c_cv"].float()
            w = c_mask[..., None].float()
            raw = cvf[..., :2]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zc = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, cvf, zc], -1)
        if self.past:
            # прошлые показы тому же пользователю (25_past.py) + z-score в ленте: max cos с пролистанными / с кликнутыми
            pf = b["c_past"].float()
            w = c_mask[..., None].float()
            raw = pf[..., [4, 7]]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zq = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w * pf[..., :1]
            num = torch.cat([num, pf, zq], -1)
        if self.istat2:
            # популярность в историях train (прошлое) + CTR пользователя в категории кандидата (прошлое)
            i2 = b["c_ist2"].float()
            w = c_mask[..., None].float()
            raw = i2[..., :1]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zh = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, i2, zh], -1)
        if self.catf:
            # явные «категорийные» признаки: доля категории кандидата в истории, в последних 10 событиях,
            # среди кликов из ленты (event_type 1, source 1), доля категории в самой ленте
            same = (b["c_cat"][:, :, None] == b["h_cat"][:, None, :]) & h_mask[:, None, :]
            share_h = same.sum(-1).float() / n_h.clamp(min=1)
            last10 = same[:, :, :10].any(-1).float()
            clk = ((b["h_et"] == 1) & (b["h_src"] == 1))[:, None, :]
            in_clk = (same & clk).any(-1).float()
            samef = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]) & c_mask[:, None, :]
            share_f = samef.sum(-1).float() / n_c
            num = torch.cat([num, torch.stack([share_h, last10, in_clk, share_f], -1)], -1)
        if self.istat:
            # статистики train из прошлого (10_itemstats.py) + z-score в ленте для log n и logCTR товара
            ist = b["c_ist"].float()
            w = c_mask[..., None].float()
            raw = ist[..., [0, 2]]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zi = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, ist, zi], -1)
        if self.xf:
            # z-score внутри ленты: популярность (кандидаты, истории своей части датасета) и f1..f5
            raw = {"both": lambda: torch.cat([b["c_pop"], b["c_f"]], -1), "pop": lambda: b["c_pop"],
                   "fz": lambda: b["c_f"]}[self.xf_mode]().float()
            w = c_mask[..., None].float()
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zf = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            seen = (b["c_pop"][..., 1:2] > -0.6).float() if "c_pop" in b else None   # встречался в историях
            num = torch.cat([num, zf] + ([seen] if self.xf_mode != "fz" else []), -1)
        if self.lead:
            # будущие показы товара у других пользователей (26_lead.py) + z-score в ленте для Δf5 первого и последнего показа
            lf = b["c_lead"].float() if "c_lead" in b else torch.zeros(B, M, NLEAD, device=cn.device)
            w = c_mask[..., None].float()
            raw = lf[..., [2, 4]]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zl = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, lf, zl], -1)
        if self.xin_k:
            # доп. входы кандидата (--xin): значение (уже нормировано по train) и z-score внутри ленты
            xv = b["c_xin"].float() if "c_xin" in b else torch.zeros(B, M, self.xin_k, device=cn.device)
            w = c_mask[..., None].float()
            mu = (xv * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((xv - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zx = ((xv - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, xv * w, zx], -1)
        if self.covis_seq:
            # последовательный covis (19b_covis_seq.py): log1p сумм near / far / near по 10 последним + z-score near в ленте
            sq = b["c_seq"].float() if "c_seq" in b else torch.zeros(B, M, NSEQ, device=cn.device)
            w = c_mask[..., None].float()
            raw = sq[..., :1]
            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]
            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            zq = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
            num = torch.cat([num, sq, zq], -1)
        if self.aux_hist:     # флаг псевдо-ленты (--aux-hist); у настоящих лент 0
            pf = b["is_pseudo"] if "is_pseudo" in b else torch.zeros(B, device=cn.device)
            num = torch.cat([num, pf.to(num.dtype)[:, None, None].expand(B, M, 1)], -1)
        if self.fut_in:
            # fut_all, fut_late, z-score fut_all в ленте, флаг «вход есть»; на оценке (и у лент без следующей) — нули
            if (self.training or FUT_IN_EVAL) and "futx" in b:
                fx = b["futx"].float()
                has = torch.isfinite(fx[..., 0]) & c_mask
                keep = has.any(1)
                if self.fut_in_drop > 0:
                    keep = keep & (torch.rand(B, device=fx.device) >= self.fut_in_drop)
                has = has & keep[:, None]
                fx = torch.where(has[..., None], torch.nan_to_num(fx, nan=0.0), torch.zeros_like(fx))
                w = has.float()
                n_h = w.sum(1, keepdim=True).clamp(min=1.0)
                raw = fx[..., 0]
                mu = (raw * w).sum(1, keepdim=True) / n_h
                sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_h).sqrt()
                zfi = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w
                fi = torch.cat([fx, zfi[..., None], w[..., None]], -1)
            else:
                fi = torch.zeros(B, M, 4, device=cn.device)
            num = torch.cat([num, fi.to(num.dtype)], -1)
        self._cf_pair = None
        if self.cfv:
            # CF-сходства кандидата с событиями истории (28_cfvec.py; у ленты одна корзина -> общий базис)
            with torch.autocast(device_type=cn.device.type, enabled=False):
                chas = b["c_cfh"][..., 0] > 0.5
                valid = chas[:, :, None] & (b["h_cfh"] & h_mask)[:, None, :]
                Scf = torch.einsum("bmd,bhd->bmh", b["c_cfv"].float(), b["h_cfv"].float()).masked_fill(~valid, 0.0)
                vf = valid.float()
                anyv = valid.any(-1)
                neg = Scf.masked_fill(~valid, -2.0)
                s_mx = torch.where(anyv, neg.max(-1).values, torch.zeros_like(Scf[..., 0]))
                t5 = neg.topk(min(5, neg.shape[-1]), -1).values
                t5v = (t5 > -1.5).float()
                s_t5 = (t5.clamp(min=-1.0) * t5v).sum(-1) / t5v.sum(-1).clamp(min=1.0)
                nv = vf.sum(-1)
                s_mean = Scf.sum(-1) / nv.clamp(min=1.0)
                k30 = min(30, Scf.shape[-1])
                s_m30 = Scf[..., :k30].sum(-1) / vf[..., :k30].sum(-1).clamp(min=1.0)
                n_hi = ((Scf > 0.5) & valid).float().sum(-1).log1p()
                frac = nv / h_mask.sum(1, keepdim=True).float().clamp(min=1.0)
                w = c_mask.float() * chas.float()
                nc_ = w.sum(1, keepdim=True).clamp(min=1.0)
                mu = (s_mx * w).sum(1, keepdim=True) / nc_
                sd = (((s_mx - mu) ** 2) * w).sum(1, keepdim=True).div(nc_).sqrt()
                zc = ((s_mx - mu) / (sd + 1e-3)).clamp(-5, 5) * w
                cff = torch.stack([s_mx, s_t5, s_mean, s_m30, n_hi, frac, zc, b["c_cfh"][..., 0].float(), b["c_cfh"][..., 1].float()], -1)
                self._cf_pair = (Scf, valid)
            num = torch.cat([num.float(), cff], -1)
        S_hz = None
        if self.xcols or self.arch == "hz" or self.cat_local:
            with torch.autocast(device_type=cn.device.type, enabled=False):
                S_hz = torch.einsum("bmd,bhd->bmh", cn.float(), hn.float())
        cat_same, S_cc = None, None
        if self.xcols:
            num = torch.cat([num.float(), hz_xcols(b, S_hz, sim, c_mask, h_mask, n_c, h_all.sum(1, keepdim=True).float(),
                                                   h_all if self.hist_noemb else None)]
                            + ([hz_catcols(b, sim, c_mask)] if self.hz_cat else []), -1)
        cat_z_f = None
        if self.cat_ctx:
            cat_x, cat_same, S_cc = hz_cat_xcols(b, cn, sim, c_mask, n_c)
            num = torch.cat([num.float(), cat_x], -1)
        if self.cat_local:
            loc_x, cat_z_f, cat_same, S_cc = hz_cat_local(b, cn, S_hz, sim, c_mask, h_mask, cat_same, S_cc)
            num = torch.cat([num.float(), loc_x], -1)
        if self.xcols:
            self._num = num
        icont = self.item_fn(cn, b["c_cat"]) + self.cat(b["c_cat"])
        rec = torch.arange(H, device=hn.device).clamp(max=256)[None, :]
        hist = self.item_fn(hn, b["h_cat"]) + self.cat(b["h_cat"]) + self.et(b["h_et"]) + self.src(b["h_src"]) + self.rec(rec)
        if self.hist_noemb:
            hist = hist + self.noemb * (h_all & ~h_mask)[..., None].to(hist.dtype)
        if self.hf:
            hist = hist + self.hf_proj(b["h_f"].float())
        if self.idemb_n:
            hist = hist + self.idproj_h(self.idemb(b["h_idv"]))
        self.ret_out = None
        if self.ret:
            with torch.autocast(device_type=hn.device.type, enabled=False):
                hf32 = hist.float()
                att = torch.einsum("bhd,qd->bqh", hf32, self.ret_q.float()) / math.sqrt(self.d)
                att = att.masked_fill(~h_mask[:, None, :], -1e4)
                pooled = (torch.softmax(att, -1) @ hf32) * h_mask.any(1).float()[:, None, None]      # [B, 4, d]
                uvec = F.normalize(self.ret_u(torch.cat([pooled.flatten(1), self.ret_uin(un)], -1)), dim=-1)
                vvec = F.normalize(self.ret_v(icont.float()), dim=-1)                                 # [B, M, d]
                if self.training and self.ret_aux:
                    self.ret_out = (uvec, vvec, self.ret_scale.exp().clamp(max=50.0))
                if self.ret_feat:
                    s_own = torch.einsum("bd,bmd->bm", uvec, vvec)
                    w = c_mask.float()
                    mu = (s_own * w).sum(1, keepdim=True) / n_c
                    sd = (((s_own - mu) ** 2) * w).sum(1, keepdim=True).div(n_c).sqrt()
                    zr = ((s_own - mu) / (sd + 1e-3)).clamp(-5, 5) * w
                    num = torch.cat([num.float(), (s_own * w)[..., None], zr[..., None]], -1)
        cand = icont + self.cnum(num)
        if self.cat_local and "is_pseudo" not in b:
            Wc = self.cat_fcat_w(b["c_cat"]).view(B, M, len(FEATS), self.d)
            cand = cand + (cat_z_f.to(Wc.dtype)[..., None] * Wc).sum(2)
        if self.fcat:
            fr = b["c_f"].float()
            wm = c_mask[..., None].float()
            fmu = (fr * wm).sum(1, keepdim=True) / n_c[..., None]
            fsd = (((fr - fmu) ** 2) * wm).sum(1, keepdim=True).div(n_c[..., None]).sqrt()
            fz = ((fr - fmu) / (fsd + 1e-3)).clamp(-5, 5) * wm                           # [B, M, 5]
            W = self.fcat_w(b["c_cat"]).view(B, M, len(FEATS), self.d)                    # [B, M, 5, d]
            cand = cand + (fz[..., None] * W).sum(2)
        if self.idemb_n:
            cand = cand + self.idproj_c(self.idemb(b["c_idv"]))
        if self.arch == "pair":
            self.nxt_loss = None
            x = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask, cat_same=cat_same, S_cc=S_cc)
        elif self.arch == "hz":
            self.nxt_loss = None
            utok = (self.user(un) + self.user_type)[:, None, :]
            mem = torch.cat([utok, self.hz_hn(hist)], 1)
            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_all], 1)
            for L in self.hz_enc:
                mem = L(mem, None, mmask)
            mem = self.hz_mn(mem)
            x = self.hz_cn(cand + self.hz_eu(cn * un[:, None, :]))
            if self.hz_ret is not None:
                prio = (b["pair_cv"] > 0).float() if (self.pair_cv and "pair_cv" in b) else None
                x = x + self.hz_ret(cn, hn, S_hz, h_mask, b["h_et"], b["h_src"], prio)
            if self.hz_rret is not None and "is_pseudo" not in b:
                x = x + self.hz_rret(cn, b, sim, c_mask, cat_same, S_cc).to(x.dtype)
            with torch.autocast(device_type=cn.device.type, enabled=False):
                su = (cn.float() * un.float()[:, None, :]).sum(-1, keepdim=True)
                bias = self.hz_prior.float()[None, :, None, None] * torch.cat([su, S_hz], -1)[:, None]   # [B, h, M, 1+H]
            # псевдо-лента (--aux-hist): кандидаты не видят друг друга — состав набора выдаёт позитив (как в pair)
            sbias = None
            if "is_pseudo" in b:
                sbias = torch.zeros(1, 1, M, M, device=x.device).masked_fill(
                    ~torch.eye(M, dtype=torch.bool, device=x.device)[None, None], -1e4)
            elif self.cat_ctx and cat_same is not None:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    eye_f = torch.eye(M, dtype=torch.float32, device=x.device)[None, None]
                    sbias = (self.hz_scat.float()[None, :, None, None] * cat_same.float()[:, None]
                             + self.hz_scos.float()[None, :, None, None] * S_cc.float()[:, None]
                             + self.hz_seye.float()[None, :, None, None] * eye_f)
            elif self.hz_cat:
                with torch.autocast(device_type=cn.device.type, enabled=False):
                    cc = torch.einsum("bmd,bnd->bmn", cn.float(), cn.float())
                    sc = (b["c_cat"][:, :, None] == b["c_cat"][:, None, :]).float()
                    sbias = (self.hz_sc.float()[None, :, None, None] * sc[:, None] + self.hz_ss.float()[None, :, None, None] * cc[:, None]).masked_fill(
                        ~c_mask[:, None, None, :], -1e4)
            for Lc, Ls in zip(self.hz_cross, self.hz_self):
                x = Lc(x, mem, mmask, bias)
                x = Ls(x, None, c_mask, sbias)
        elif self.arch == "hybrid":
            self.nxt_loss = None
            xp = self._pair_forward(b, cn, hn, un, cand, hist, c_mask, h_mask, cat_same=cat_same, S_cc=S_cc)
            utok = (self.user(un) + self.user_type)[:, None, :]
            mem = torch.cat([utok, hist], 1)
            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)
            mem = self._encode_hist(mem, mmask)
            xt = self.dec(cand, mem, tgt_key_padding_mask=~c_mask, memory_key_padding_mask=~mmask)
            x = xt + xp + self.hyb_mix(torch.cat([xt, xp], -1))
        else:
            utok = (self.user(un) + self.user_type)[:, None, :]
            mem = torch.cat([utok, hist], 1)
            mmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), h_mask], 1)
            mem = self._encode_hist(mem, mmask)
            self.nxt_loss = self._next_event_loss(hn, b, utok) if (self.nxt and self.training and H > 1) else None
            x = self.dec(cand, mem, tgt_key_padding_mask=~c_mask, memory_key_padding_mask=~mmask)
        x = self.norm(x)
        # голова в fp32: в bf16 у скора 8 бит мантиссы -> много ничьих в ленте (метрика их штрафует)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = torch.cat([x.float(), sim.float()], -1)
            if self.pseudo_head and "is_pseudo" in b:
                rel = self.head_pseudo(z).squeeze(-1)
            else:
                rel = self.head(z).squeeze(-1)
                if self.xcols:
                    rel = rel + self.lin_by(self._num.float()).squeeze(-1)
            self.fut_out = self.head_fut(z).squeeze(-1) if (self.fut and self.training) else None
            if both:
                return rel, (self.head_prod(z).squeeze(-1) if self.aux else None)
        return rel

    def item_fn(self, x, cat):
        return self.item(x, cat) if self.item_film else self.item(x)

    def _next_event_loss(self, hn, b, utok):
        """История без самого свежего события (индекс 0) -> вектор пользователя -> угадать событие 0 среди событий 0
        других лент батча. Позиции давности сдвинуты: самое свежее из оставшихся получает 0."""
        h_mask = b["h_mask"]
        Hs = hn.shape[1] - 1
        rec = torch.arange(Hs, device=hn.device).clamp(max=256)[None, :]
        hs = (self.item_fn(hn[:, 1:], b["h_cat"][:, 1:]) + self.cat(b["h_cat"][:, 1:]) + self.et(b["h_et"][:, 1:])
              + self.src(b["h_src"][:, 1:]) + self.rec(rec))
        ms = h_mask[:, 1:]
        B = hn.shape[0]
        mm = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hn.device), ms], 1)
        u = self._encode_hist(torch.cat([utok, hs], 1), mm)[:, 0]
        ok = h_mask[:, 0] & ms.any(1)
        if ok.sum() < 2:
            return None
        with torch.autocast(device_type=hn.device.type, enabled=False):
            q = F.normalize(self.nxt_q(u[ok].float()), dim=-1)
            k = F.normalize(self.nxt_k((self.item_fn(hn[ok, 0], b["h_cat"][ok, 0]) + self.cat(b["h_cat"][ok, 0])).float()), dim=-1)
            logits = q @ k.T / 0.07
            return F.cross_entropy(logits, torch.arange(len(q), device=q.device))

    def bias(self, pos, b=None):
        out = self.pos_bias(pos).squeeze(-1)
        if self.bias_mlp and b is not None:
            n_c = b["c_mask"].sum(1, keepdim=True).float().expand_as(out)
            n_h = b["h_mask"].sum(1, keepdim=True).float().expand_as(out)
            p = pos.float()
            x = torch.stack([p.log1p() / 6, n_c.log1p() / 6, n_h.log1p() / 6, p / n_c.clamp(min=1)], -1)
            with torch.autocast(device_type=pos.device.type, enabled=False):
                out = out.float() + self.bias_net(x.float()).squeeze(-1)
        return out


def ret_loss_fn(ret_out, c_mask, c_cat, c_iid, neg="cat"):
    """--aux-ret: InfoNCE «товар попал в ленту этого пользователя». Позитивы — все кандидаты ленты; негативы — кандидаты
    чужих лент батча (той же категории при neg="cat"), кроме товаров, которые есть и в своей ленте (по id). Средняя по
    позитивам ленты, затем по лентам. Возвращает (потеря, доля позитивов с негативами)."""
    uvec, vvec, scale = ret_out
    B = c_mask.shape[0]
    fb, mi = c_mask.nonzero(as_tuple=True)
    N = fb.numel()
    if N < 2 or B < 2:
        return None, 0.0
    V = vvec[fb, mi]                                        # [N, d]
    S = (uvec @ V.T) * scale                                 # [B, N]
    iid = c_iid[fb, mi]
    uq, uinv = torch.unique(iid, return_inverse=True)
    pres = torch.zeros(B, len(uq), dtype=torch.bool, device=S.device)
    pres[fb, uinv] = True
    negm = ~pres[:, uinv]                                    # [B, N]: столбец j — допустимый негатив для ленты f
    m = S.detach().max(1, keepdim=True).values
    E = torch.exp(S - m) * negm.float()
    if neg == "cat":
        cu, cinv = torch.unique(c_cat[fb, mi], return_inverse=True)
        Z = torch.zeros(B, len(cu), device=S.device, dtype=S.dtype).index_add_(1, cinv, E)
        zpos = Z[fb, cinv]
    else:
        zpos = E.sum(1)[fb]
    spos = S[fb, torch.arange(N, device=S.device)]
    ok = (zpos > 0).float()
    lse = torch.log(zpos.clamp(min=1e-30)) + m[fb, 0]
    li = F.softplus(lse - spos)
    cnt = torch.zeros(B, device=S.device).index_add_(0, fb, ok)
    w = ok / cnt[fb].clamp(min=1.0)
    nf = (cnt > 0).float().sum()
    if nf < 1:
        return None, 0.0
    return (w * li).sum() / nf, ok.mean()


def save_durable(obj, path):
    """torch.save с fsync: после отключения света файл не окажется нулями (данные на диске до переименования)."""
    with open(path, "wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())


def to_dev(b, dev):
    out = {}
    for k, v in b.items():
        if k in ("feed_id", "item_id"):
            continue
        out[k] = torch.from_numpy(np.ascontiguousarray(v)).to(dev, non_blocking=True)
    return out


def loss_fn(logit, y, mask, kind, w=None):
    """w — вес ленты (например, по давности: свежие дни важнее); None = все ленты равны."""
    logit = logit.float().masked_fill(~mask, -1e4)
    ypos = y * mask
    has = ypos.sum(1) > 0
    losses = []
    if kind in ("listwise", "both"):
        lp = F.log_softmax(logit, 1)
        lw = -(lp * ypos).sum(1) / ypos.sum(1).clamp(min=1)
        if w is None:
            losses.append(lw[has].mean() if has.any() else lw.sum() * 0)
        else:
            ww = w.float() * has.float()
            losses.append((lw * ww).sum() / ww.sum().clamp(min=1e-6))
    if kind == "excl":                # каждый позитив против негативов ленты: другие позитивы не мешают друг другу
        lneg = torch.logsumexp(logit.masked_fill(~(mask & (y == 0)), -1e4), 1, keepdim=True)
        lw = ((torch.logaddexp(logit, lneg.expand_as(logit)) - logit) * ypos).sum(1) / ypos.sum(1).clamp(min=1)
        if w is None:
            losses.append(lw[has].mean() if has.any() else lw.sum() * 0)
        else:
            ww = w.float() * has.float()
            losses.append((lw * ww).sum() / ww.sum().clamp(min=1e-6))
    if kind in ("bce", "both"):
        bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        losses.append((bce * mask).sum() / mask.sum())
    return sum(losses)


def prod_loss_pl(prod, pos, mask, k=5, w=None):
    """Плакетт–Льюс по первым k местам боевого ранкера: последовательный выбор «лучший, затем лучший из оставшихся».
    -sum_j [s(pi_j) - logsumexp(s по всем, кто ещё не выбран)], j = 1..k; ленты короче k берут сколько есть."""
    p = pos.float().masked_fill(~mask, 1e6)
    order = p.argsort(1)                                            # по возрастанию позиции
    s = prod.float().masked_fill(~mask, -1e4).gather(1, order)      # логиты в порядке ранкера
    m = mask.gather(1, order)
    suf = torch.logcumsumexp(s.flip(1), 1).flip(1)                  # logsumexp по ещё не выбранным
    kk = min(k, s.shape[1])
    term = (s[:, :kk] - suf[:, :kk]) * m[:, :kk].float()
    cnt = m[:, :kk].float().sum(1).clamp(min=1.0)
    l = -term.sum(1) / cnt
    if w is None:
        return l.mean()
    return (l * w.float()).sum() / w.float().sum().clamp(min=1e-6)


def prod_loss_wcat(prod, pos, cat, mask, tau=3.0, w=None):
    """--aux-wcat (21.11, H19): ListNet головы ранкера ВНУТРИ (лента, категория): цель в группе ~ exp(-ранг в категории / tau),
    предсказание — log_softmax выхода головы по своей группе. Лента = среднее CE по группам из >= 2 кандидатов; ленты без таких групп
    не учитываются. Тот же выход головы, что у глобального ListNet: порядок ранкера описывается и по верху ленты, и внутри категорий."""
    B, M = prod.shape
    dev = prod.device
    same = (cat[:, :, None] == cat[:, None, :]) & mask[:, :, None] & mask[:, None, :]       # B,M,M: i и j в одной группе
    p = pos.float().masked_fill(~mask, 1e6)
    idx = torch.arange(M, device=dev)
    before = (p[:, None, :] < p[:, :, None]) | ((p[:, None, :] == p[:, :, None]) & (idx[None, None, :] < idx[None, :, None]))
    wrank = (same & before).sum(2).float()                                                   # ранг i в своей группе (0 = выше всех)
    gsize = same.sum(2).float()
    same_l = same | torch.eye(M, dtype=torch.bool, device=dev)[None]                          # с собой: у паддинга конечная сумма
    tlog = -wrank / tau
    tgt = torch.exp(tlog - torch.logsumexp(tlog[:, None, :].expand(B, M, M).masked_fill(~same_l, -1e4), 2))
    pr = prod.float()
    lp = pr - torch.logsumexp(pr[:, None, :].expand(B, M, M).masked_fill(~same_l, -1e4), 2)
    valid = mask & (gsize >= 2)
    ce = (-(tgt * lp) * valid.float()).sum(1)                                                # сумма CE групп ленты
    ngrp = (valid.float() / gsize.clamp(min=1.0)).sum(1)                                     # число групп из >= 2 кандидатов
    has = (ngrp > 0.5).float()
    l = ce / ngrp.clamp(min=1.0)
    wf = has if w is None else has * w.float()
    return (l * wf).sum() / wf.sum().clamp(min=1e-6)


def prod_loss(prod, pos, mask, tau=10.0, w=None):
    """ListNet: целевое распределение ~ exp(-ранг позиции в ленте / tau) — боевой ранкер ставит наверх."""
    p = pos.float().masked_fill(~mask, 1e6)
    rank = p.argsort(1).argsort(1).float()
    tgt = torch.softmax((-rank / tau).masked_fill(~mask, -1e4), 1)
    lp = F.log_softmax(prod.float().masked_fill(~mask, -1e4), 1)
    l = -(tgt * lp).sum(1)
    if w is None:
        return l.mean()
    return (l * w.float()).sum() / w.float().sum().clamp(min=1e-6)


@torch.no_grad()
def predict_split(model, files, E, args, dev):
    model.eval()
    feeds, items, scores, targets, prods = [], [], [], [], []
    amp = dev.type == "cuda" and args.amp
    for b in batch_stream(files, E, args.hmax, args.eval_tokens, args.max_bs, False, 0):
        tb = to_dev(b, dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
            rel, prod = model(tb, both=True)
        rel = rel.float().cpu().numpy()
        if prod is not None:
            prods.append(prod.float().cpu().numpy()[b["c_mask"]])
        m = b["c_mask"]
        feeds.append(np.repeat(b["feed_id"], m.sum(1)))
        items.append(b["item_id"][m])
        scores.append(rel[m])
        if "target" in b:
            targets.append(b["target"][m])
    model.train()
    res = {"feed_id": np.concatenate(feeds), "item_id": np.concatenate(items), "score": np.concatenate(scores)}
    if prods:
        res["prod"] = np.concatenate(prods)
    if targets:
        res["target"] = np.concatenate(targets)
    return res


def build_model(cfg):
    return Ranker(cfg["d"], cfg["layers"], cfg["hist_layers"], cfg["heads"], cfg["dropout"], cfg.get("xf", False),
                  cfg.get("aux_pos", 0) > 0, cfg.get("aux_next", 0) > 0, cfg.get("xf_mode", "both"),
                  cfg.get("istat", False), cfg.get("catf", False), cfg.get("bias_mlp", False), cfg.get("istat2", False),
                  cfg.get("hf", False), cfg.get("fcat", False), cfg.get("idemb_n", 0) if cfg.get("idemb", False) else 0,
                  cfg.get("cpop", False), cfg.get("covis", False), cfg.get("act", "relu"), cfg.get("hist_norm", False), cfg.get("arch", "trans"), cfg.get("pair_hist", False), cfg.get("pair_topk", 0), cfg.get("pair_last", 0), cfg.get("pair_cv", False), cfg.get("pair_stages", 1), cfg.get("pair_heads", 1), cfg.get("pair_sel", "cos"), cfg.get("pair_jit", False), cfg.get("pair_w", 1), cfg.get("aux_fut", 0) > 0, cfg.get("past", False), cfg.get("aux_hist", 0) > 0, (cfg.get("item_mlp", False), cfg.get("item_mlp_h", 2), cfg.get("item_film", False)), lead=cfg.get("lead", False), covis_seq=cfg.get("covis_seq", False),
                  ret=(cfg.get("aux_ret", 0) > 0, cfg.get("ret_feat", False)),
                  fut_in=(cfg.get("fut_in", False), cfg.get("fut_in_drop", 0.0)), cfv=cfg.get("cfv", False),
                  xcols=cfg.get("xcols", False), hz=dict(ffn=cfg.get("hz_ffn", 2), blocks=cfg.get("hz_blocks", 2), ret=cfg.get("hz_ret", 16), gate=not cfg.get("hz_nogate", False), cat=cfg.get("hz_cat", False)),
                  xin_k=cfg.get("xin_k", 0), hist_noemb=cfg.get("hist_noemb", False),
                  cat_ctx=cfg.get("cat_ctx", False), pseudo_head=cfg.get("pseudo_head", False), cat_local=cfg.get("cat_local", False),
                  hist_bigru=cfg.get("hist_bigru", False), rival_ret=cfg.get("rival_ret", 0), ret_quota=cfg.get("ret_quota", 0))


def need_pop(cfg, data, splits):
    global FP32_SIM, LEAD_DIR, HIST_NOEMB
    FP32_SIM = bool(cfg.get("fp32_sim", False))
    HIST_NOEMB = bool(cfg.get("hist_noemb", False))
    if HIST_NOEMB:
        log("hist-noemb: события истории без эмбеддинга остаются токенами (метка noemb), счётчики категории / типа — по всем событиям")
    if FP32_SIM:
        log("fp32-sim: матрицы cos в fp32")
    if cfg.get("istat", False):
        load_istat()
    if cfg.get("istat2", False):
        load_istat2()
    if cfg.get("hf", False):
        load_itemf()
    if cfg.get("idemb", False):
        load_idv()
    if cfg.get("cpop", False):
        load_cpop()
    if cfg.get("covis", False):
        load_covis()
    if cfg.get("xin_k", 0):
        load_xin(cfg["xin_dir"])
    if cfg.get("cfv", False):
        load_cfv()
    if cfg.get("past", False):
        load_past()
    if cfg.get("lead", False):
        if cfg.get("lead_dir"):
            LEAD_DIR = Path(cfg["lead_dir"])
            if not LEAD_DIR.exists():   # 02.12: чекпойнт с другой машины (Windows <-> Linux) — та же папка под FEATS_ROOT
                alt = FEATS_ROOT / str(cfg["lead_dir"]).replace("\\", "/").rstrip("/").split("/")[-1]
                if alt.exists():
                    LEAD_DIR = alt
        load_lead()
    if cfg.get("dw", False):
        load_dw()
    if cfg.get("rnd_w", 1.0) != 1.0 or cfg.get("aux_clean", False):
        load_rnd()
    if cfg.get("pair_cv", False):
        load_covis_pair()
    if cfg.get("covis_seq", False):
        load_covis_seq()
    if cfg.get("xf", False) and cfg.get("xf_mode", "both") != "fz":
        for s in splits:
            load_pop(data, s)


# =============================================================================== commands
def cmd_train(args, data, dev):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: getattr(args, k) for k in ["d", "layers", "hist_layers", "heads", "dropout", "hmax", "loss", "xf", "xf_mode", "aux_pos", "aux_next", "istat", "catf", "bias_mlp", "istat2", "hf", "fcat", "idemb", "cpop", "dw", "covis", "act", "hist_norm", "rnd_w", "exposed", "arch", "pair_hist", "pair_topk", "pair_last", "pair_cv", "pair_stages", "pair_heads", "pair_sel", "pair_jit", "pair_w", "aux_clean", "aux_fut", "fut_tau", "fut_col", "past", "fp32_sim", "feed_eq", "aux_hist", "hist_own", "hist_oth", "hist_anchor", "hist_k", "hist_neg", "item_mlp", "item_mlp_h", "item_film", "distill", "distill_tau", "lead", "lead_drop", "covis_seq", "cf_drop", "aux_ret", "ret_feat", "ret_neg", "fut_in", "fut_in_drop", "aux_wcat", "wcat_tau", "aux_shuffle", "cfv", "opt", "sched", "cooldown", "muon_mom", "xcols", "hz_ret", "hz_blocks", "hz_ffn", "hz_nogate", "hz_cat", "hist_noemb", "cat_ctx", "pseudo_head", "cat_local", "hist_bigru", "rival_ret", "ret_quota"]}
    cfg["distill_dir"] = None if args.distill_dir is None else str(args.distill_dir)
    cfg["lead_dir"] = str(args.lead_dir) if args.lead else None
    if args.distill > 0:
        load_teach(args.distill_dir)
    cfg["day_max"] = args.day_max
    cfg["ist_eval_window"] = args.ist_eval_window
    set_ist_eval_window(args.ist_eval_window)
    if args.aux_fut > 0:
        load_fut(args.fut_col, args.day_max)
    if args.fut_in:
        load_fut_in(args.day_max)
    cfg["ist_lag"] = bool(args.ist_lag)
    set_ist_lag(args.ist_lag)
    cfg["xin_k"], cfg["xin_dir"] = 0, None
    if args.xin is not None:
        cfg["xin_dir"] = str(args.xin)
        cfg["xin_k"] = len(json.loads((Path(args.xin) / "meta.json").read_text(encoding="utf-8"))["cols"])
    need_pop(cfg, data, ["train", "val", "test"])
    if cfg["idemb"]:
        cfg["idemb_n"] = len(IDV) + 1
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(args.seed)
    model = build_model(cfg).to(dev)
    log(f"параметров: {sum(p.numel() for p in model.parameters()):,}; устройство {dev}")
    if args.init_from is not None and (args.restart or not (out / "last.pt").exists()):
        # дообучение на train: старт с весов готового запуска (флаги модели должны совпадать)
        _, isd, info = load_ckpt(args.init_from, args.init_from_ckpt)
        model.load_state_dict(isd)
        log(f"старт с весов {args.init_from} ({info})")
    E_tr = load_embeddings(data, "train", args.emb_ram)
    E_va = load_embeddings(data, "val", True)
    tr_files = parts(data, "train")[args.train_offset::args.train_every]
    if args.exclude_dir:
        # для стекинга: не учиться на файлах, для которых построены признаки бустинга (их скор будет out-of-fold)
        ex = {p.name for p in Path(args.exclude_dir).glob("*.parquet")}
        tr_files = [f for f in tr_files if f.name not in ex]
        log(f"исключено файлов train (для OOF): {len(ex)}; учимся на {len(tr_files)}")
    va_files = parts(data, "val")
    feeds_per_file = 6150
    steps_est = int(args.epochs * len(tr_files) * feeds_per_file * 90 / args.max_tokens * 1.15)
    if args.ft_val_fold >= 0:
        # 05.12: дообучение только на val (фолды по пользователю); оценка и предикт val — только свой фолд (OOF), test — как обычно
        tr_files = list(va_files) * max(args.train_val, 1)
        steps_est = int(args.epochs * len(tr_files) * (14423 / len(va_files)) * (1 - 1 / args.ft_val_nfold) * 96 / args.max_tokens * 1.15)
        log(f"--ft-val-fold {args.ft_val_fold}/{args.ft_val_nfold}: учимся только на val (чужие фолды), {len(tr_files)} файлов за эпоху")
    elif args.train_val > 0:
        # 22.11: ленты val в обучение (каждый файл val K раз за эпоху); оценка на val при этом нечестна — предсказывать с --ckpt last
        n_tr = len(tr_files)
        tr_files = list(tr_files) + list(va_files) * args.train_val
        steps_est = int(steps_est * (1 + args.train_val * 14423 / max(n_tr * feeds_per_file, 1)))
        log(f"--train-val {args.train_val}: + {len(va_files)} файлов val x {args.train_val}; оценка на val НЕЧЕСТНА")
    E_te = None
    tth_rate, tth_acc, tth_pass, tth_gen = 0.0, 0.0, 0, None
    if args.tth > 0:
        assert args.aux_hist > 0 and args.pseudo_head, "--tth требует --aux-hist > 0 и --pseudo-head"
        assert args.loss in ("listwise", "excl"), "--tth допустим только с listwise/excl"
        assert args.train_val == 0 and args.ft_val_fold < 0 and args.day_max < 0
        E_te = load_embeddings(data, "test", True)
        tth_files = list(va_files) + list(parts(data, "test"))
        tth_rate = (43018.0 * args.tth) / max(len(tr_files) * feeds_per_file, 1) * 1.24
        log(f"--tth {args.tth}: injected aux-hist из val+test ({len(tth_files)} ф.), rate={tth_rate:.4f}/шаг, 0% меток val")

        def next_tth():
            nonlocal tth_gen, tth_pass
            while True:
                if tth_gen is None:
                    tth_pass += 1
                    tth_gen = batch_stream(tth_files, {"val": E_va, "test": E_te}, args.hmax, args.max_tokens, args.max_bs, True, args.seed + 7919 * tth_pass, prefetch=2)
                try:
                    return next(tth_gen)
                except StopIteration:
                    tth_gen = None
    if args.day_min >= 0:
        ts0 = pq.read_table(tr_files[0], columns=["timestamp"]).column("timestamp").to_numpy().astype(np.int64)
        frac = float((((ts0 + 3 * 3600) // 86400 - 20702) >= args.day_min).mean())
        steps_est = max(1, int(steps_est * frac))
        log(f"только дни >= {args.day_min}: доля лент {frac:.3f}, шагов ~{steps_est}")
    if args.day_max >= 0:
        ts0 = pq.read_table(tr_files[0], columns=["timestamp"]).column("timestamp").to_numpy().astype(np.int64)
        frac = float((((ts0 + 3 * 3600) // 86400 - 20702) <= args.day_max).mean())
        steps_est = max(1, int(steps_est * frac))
        log(f"только дни <= {args.day_max}: доля лент {frac:.3f}, шагов ~{steps_est}")
    if args.opt == "muon":                     # 23.11: Muon на матрицах, AdamW на остальном
        gs, (n_mu, n_ad) = muon_groups(model, args.wd)
        opt = MuonAdamW(gs, lr=args.lr, momentum=args.muon_mom)
        log(f"оптимизатор Muon + AdamW: Muon {n_mu:,} параметров, AdamW {n_ad:,}; wd {args.wd}, момент {args.muon_mom}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # 25.11: оценка шагов завышена на ~10% (у 12 эп. 278 тыс. против ~305 тыс.) — охлаждение WSD обрывалось на lr 0.28 от пика.
    # Теперь после первой эпохи число шагов = шаги эпохи 1 x число эпох (wsd["total"]); значение хранится в last.pt
    wsd = {"total": steps_est, "fixed": False}
    if args.sched == "wsd":                    # 23.11: разогрев -> константа -> охлаждение последних --cooldown долей шагов

        def _wsd(s_):
            w = min(1.0, (s_ + 1) / args.warmup)
            c0 = (1.0 - args.cooldown) * wsd["total"]
            if s_ < c0:
                return w
            pr = min(1.0, (s_ - c0) / max(1.0, wsd["total"] - c0))
            return w * (0.03 + 0.97 * (1.0 - math.sqrt(pr)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _wsd)
        log(f"расписание WSD: разогрев {args.warmup}, константа до шага {int((1.0 - args.cooldown) * steps_est)}, охлаждение до {steps_est} (уточнится после эпохи 1)")
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_est)))))
    amp = dev.type == "cuda" and args.amp
    best, step, bad, ep0, files_done = -1.0, 0, 0, 0, 0
    hist = []
    # EMA весов: оценка и предсказание по скользящему среднему (обычно стабильнее и чуть точнее)
    ema = None
    if args.ema > 0:
        import copy
        ema = copy.deepcopy(model).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
    # ---- продолжение после обрыва (свет, перезагрузка): last.pt сохраняется каждые --ckpt-min минут
    last = out / "last.pt"
    last_prev = out / "last_prev.pt"
    ck = None
    if not args.restart:
        # 21.11: при отключении света last.pt оказался нулями (данные не дошли до диска, переименование дошло) —
        # теперь запись с fsync и запасной last_prev.pt; испорченный файл откладывается в *.bad
        for cand in (last, last_prev):
            if not cand.exists():
                continue
            try:
                ck = torch.load(cand, map_location="cpu", weights_only=False)
                if cand != last:
                    log(f"last.pt испорчен или отсутствует — продолжаю с запасного {cand.name}")
                break
            except Exception as e:  # noqa: BLE001
                log(f"{cand.name} не читается ({type(e).__name__}: {e}) — отложен в {cand.name}.bad")
                os.replace(cand, cand.with_name(cand.name + ".bad"))
    if ck is not None:
        model.load_state_dict(ck["state_dict"])
        if ema is not None:
            ema.load_state_dict(ck.get("ema") or ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, step, bad, ep0, files_done, hist = ck["best"], ck["step"], ck["bad"], ck["epoch"], ck["files_done"], ck["hist"]
        if ck.get("wsd"):
            wsd.update(ck["wsd"])
        log(f"ПРОДОЛЖАЮ с эпохи {ep0}, файл {files_done}/{len(tr_files)}, шаг {step}, лучший val {best:.5f}")
    run_loss, run_n, t_last, t_ckpt = 0.0, 0, time.time(), time.time()
    run_h, run_hn = 0.0, 0
    run_r, run_rok, run_rn = 0.0, 0.0, 0
    run_w, run_pg, run_wn = 0.0, 0.0, 0

    def save_last(ep, fdone):
        tmp = out / "last.tmp"
        save_durable({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "best": best, "step": step, "bad": bad, "epoch": ep, "files_done": fdone, "hist": hist,
                      "ema": None if ema is None else ema.state_dict(), "wsd": dict(wsd)}, tmp)
        if last.exists():
            os.replace(last, last_prev)
        os.replace(tmp, last)

    def evaluate():
        nonlocal best, bad
        em = model if ema is None else ema
        p = predict_split(em, va_files, E_va, args, dev)
        if ema is not None:
            ema.eval()                       # predict_split переключает в train()
        score = ndcg(p["feed_id"], p["score"], p["target"])
        hist.append({"step": step, "val_ndcg": score})
        msg = f"step {step}: val NDCG = {score:.5f}"
        if score > best:
            best, bad = score, 0
            tmp = out / "model.tmp"
            save_durable({"state_dict": em.state_dict(), "cfg": cfg, "step": step, "val_ndcg": score}, tmp)
            os.replace(tmp, out / "model.pt")
            msg += "  (лучший, сохранён)"
        else:
            bad += 1
        log(msg)
        (out / "history.json").write_text(json.dumps(hist, indent=2))

    stop = False
    for ep in range(ep0, args.epochs):
        skip = files_done if ep == ep0 else 0
        cur_file = skip
        n_bad = 0
        for b, fi in batch_stream(tr_files, {"train": E_tr, "val": E_va} if (args.train_val > 0 or args.ft_val_fold >= 0) else E_tr, args.hmax, args.max_tokens, args.max_bs, True, args.seed + ep,
                                  skip_files=skip, with_file=True, day_min=args.day_min, day_max=args.day_max):
            if fi != cur_file:                 # файл fi-1 полностью пройден
                cur_file = fi
                if time.time() - t_ckpt >= args.ckpt_min * 60:
                    save_last(ep, fi)
                    t_ckpt = time.time()
                    log(f"чекпойнт для продолжения: эпоха {ep}, файл {fi}/{len(tr_files)}")
            tb = to_dev(b, dev)
            if model.ret_aux:
                tb["c_iid"] = torch.from_numpy(np.ascontiguousarray(b["item_id"])).to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                rel, prod = model(tb, both=True)
                logit = rel + model.bias(tb["pos"], tb) if (args.debias and "vf" not in tb) else rel
            fw = torch.exp((tb["day"] - 14.0) / args.recency_tau) if args.recency_tau > 0 else None
            if "dw" in tb:                    # веса лент под распределение test (--dw)
                fw = tb["dw"] if fw is None else fw * tb["dw"]
            pw = fw
            if "rq" in tb:                    # случайные ленты (как val/test) важнее; в них порядок не несёт сигнала ранкера
                rw = 1.0 + (args.rnd_w - 1.0) * tb["rq"]
                pw = (1.0 - tb["rq"]) if fw is None else fw * (1.0 - tb["rq"])
                fw = rw if fw is None else fw * rw
            lmask = tb["c_mask"]
            if args.exposed:                  # негативы только выше последнего клика: ниже него показ не гарантирован
                lastp = (tb["pos"].float() * tb["target"].float() * lmask.float()).max(1, keepdim=True).values
                lmask = lmask & (tb["pos"].float() <= lastp)
            loss = loss_fn(logit, tb["target"], lmask, args.loss, fw)
            if args.main_w != 1.0:              # R-pre (22.11): 0 = учим только вспомогательные цели (этап 1 предобучения на голове ранкера)
                loss = args.main_w * loss
            if prod is not None and "vf" not in tb:
                hpos = tb["pos"]
                if args.aux_shuffle:          # контроль механизма (21.11): цель головы — новая случайная перестановка внутри ленты на каждом шаге
                    hpos = torch.rand(tb["pos"].shape, device=tb["pos"].device)
                if args.aux_loss == "pl":
                    loss = loss + args.aux_pos * prod_loss_pl(prod, hpos, tb["c_mask"], args.aux_k, pw)
                else:
                    lpg = prod_loss(prod, hpos, tb["c_mask"], args.aux_tau, pw)
                    loss = loss + args.aux_pos * lpg
                    if args.aux_wcat > 0:
                        run_pg = run_pg + lpg.detach()
                if args.aux_wcat > 0:
                    lw_ = prod_loss_wcat(prod, hpos, tb["c_cat"], tb["c_mask"], args.wcat_tau if args.wcat_tau > 0 else args.aux_tau, pw)
                    loss = loss + args.aux_wcat * lw_
                    run_w = run_w + lw_.detach()
                    run_wn += 1
            if model.nxt_loss is not None:
                loss = loss + args.aux_next * model.nxt_loss
            if model.fut_out is not None and "fut" in tb:
                # без булевой выборки (она синхронизирует GPU на каждом шаге): взвешенное среднее по лентам с целью
                wf = tb["fut_has"].float()
                m_ = tb["c_mask"]
                tgt = torch.softmax((tb["fut"].float() / args.fut_tau).masked_fill(~m_, -1e4), 1)
                lpf = F.log_softmax(model.fut_out.float().masked_fill(~m_, -1e4), 1)
                lf = -(tgt * lpf).sum(1)
                loss = loss + args.aux_fut * (lf * wf).sum() / wf.sum().clamp(min=1.0)
            if args.distill > 0 and "tz" in tb:
                # мягкая цель ансамбля-учителя по всем кандидатам ленты (на rel, без смещения позиции: учитель — тоже rel)
                wt = tb["tz_has"].float()
                m_ = tb["c_mask"]
                tgt = torch.softmax((tb["tz"].float() * (TEACH_A / args.distill_tau)).masked_fill(~m_, -1e4), 1)
                lpd = F.log_softmax((rel.float() / args.distill_tau).masked_fill(~m_, -1e4), 1)
                ld = -(tgt * lpd).sum(1)
                loss = loss + args.distill * (ld * wt).sum() / wt.sum().clamp(min=1.0)
            if getattr(model, "sel_loss", None) is not None:
                loss = loss + args.pair_sel_w * model.sel_loss
            if args.aux_ret > 0 and model.ret_out is not None:
                lr_, okr = ret_loss_fn(model.ret_out, tb["c_mask"], tb["c_cat"], tb["c_iid"], args.ret_neg)
                if lr_ is not None:
                    loss = loss + args.aux_ret * lr_
                    run_r = run_r + lr_.detach()
                    run_rok = run_rok + okr.detach()
                    run_rn += 1
            clip = 1.0
            fq = 1.0
            if args.feed_eq > 0:             # лента в градиенте весит одинаково, а не пропорционально длине
                fq = tb["c_mask"].shape[0] / args.feed_eq
                clip = clip * fq
            opt.zero_grad(set_to_none=True)
            loss_scaled = loss * fq if args.feed_eq > 0 else loss
            loss_scaled.backward()
            lv = float(loss_scaled.detach().item())
            del loss_scaled, loss, rel, prod, logit
            model.fut_out = None
            model.ret_out = None
            model.nxt_loss = None
            model._num = None
            model._cf_pair = None
            if hasattr(model, "sel_loss"):
                model.sel_loss = None
            if args.aux_hist > 0:
                pbs = []
                for _ in range(args.hist_k):     # --hist-k (W5 seq-backward): 1 граф в VRAM вместо 1+k (~5.5-6 ГБ экономии на d=384 k=3, точный градиент)
                    pb = make_pseudo(tb, args.hist_own, args.hist_oth, args.hist_anchor, args.hist_neg)
                    if pb is None:
                        break
                    pbs.append(pb)
                if pbs:
                    w_h = (args.aux_hist * fq) / len(pbs)
                    lh_sum = 0.0
                    for pb in pbs:
                        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                            prel = model(pb)
                        lh_i = -F.log_softmax(prel.float().masked_fill(~pb["c_mask"], -1e4), 1)[:, 0].mean()
                        (w_h * lh_i).backward()
                        lh_sum += float(lh_i.detach().item())
                        del prel, lh_i
                    lh_mean = lh_sum / len(pbs)
                    lv += args.aux_hist * fq * lh_mean
                    run_h = run_h + lh_mean
                    run_hn += 1
                del pbs
                if args.tth > 0:
                    tth_acc += tth_rate
                    while tth_acc >= 1.0:
                        tth_acc -= 1.0
                        bt = next_tth()
                        tbt = to_dev(bt, dev)
                        fqt = (tbt["c_mask"].shape[0] / args.feed_eq) if args.feed_eq > 0 else 1.0
                        pbt = []
                        for _ in range(args.hist_k):
                            pb_ = make_pseudo(tbt, args.hist_own, args.hist_oth, args.hist_anchor, args.hist_neg)
                            if pb_ is None:
                                break
                            pbt.append(pb_)
                        if pbt:
                            wt_h = (args.aux_hist * fqt) / len(pbt)
                            for pb_ in pbt:
                                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                                    prel = model(pb_)
                                lh_i = -F.log_softmax(prel.float().masked_fill(~pb_["c_mask"], -1e4), 1)[:, 0].mean()
                                (wt_h * lh_i).backward()
                                del prel, lh_i
                        del pbt, tbt, bt
                model.fut_out = model.ret_out = model.nxt_loss = model._num = model._cf_pair = None
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if not (math.isfinite(lv) and math.isfinite(float(gn))):   # нечисловой шаг пропускаем, веса и EMA не трогаем
                n_bad += 1
                opt.zero_grad(set_to_none=True)
                log(f"нечисловой loss/градиент на шаге {step} (всего {n_bad}) — шаг пропущен")
                if n_bad > 10:
                    raise RuntimeError("больше 10 нечисловых шагов — остановка, веса не портим")
                continue
            opt.step()
            sched.step()
            if ema is not None:
                with torch.no_grad():
                    dcy = min(args.ema, (1 + step) / (10 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            step += 1
            run_loss += lv / (fq if args.feed_eq > 0 else 1.0)
            run_n += 1
            if step % args.log_every == 0 or time.time() - t_last > args.heartbeat:
                el = time.time() - T0
                log(f"эп {ep + 1}/{args.epochs} файл {fi + 1}/{len(tr_files)} шаг {step}/{steps_est}~ "
                    f"loss {run_loss / max(run_n, 1):.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{run_n / max(time.time() - t_last, 1e-9):.1f} it/s"
                    + (f" | псевдо {float(run_h) / max(run_hn, 1):.3f}" if args.aux_hist > 0 else "")
                    + (f" | отбор {float(run_r) / max(run_rn, 1):.3f} (с негативами {float(run_rok) / max(run_rn, 1):.2f}, "
                       f"масштаб {float(model.ret_scale.exp()):.1f})" if args.aux_ret > 0 else "")
                    + (f" | голова: по ленте {float(run_pg) / max(run_wn, 1):.3f}, в категории {float(run_w) / max(run_wn, 1):.3f}"
                       if args.aux_wcat > 0 else ""))
                run_loss, run_n, t_last = 0.0, 0, time.time()
                run_h, run_hn = 0.0, 0
                run_r, run_rok, run_rn = 0.0, 0.0, 0
                run_w, run_pg, run_wn = 0.0, 0.0, 0
            if step % args.eval_every == 0:
                evaluate()
                if args.patience and bad >= args.patience:
                    stop = True
                    break
        if stop:
            log("early stopping")
            break
        files_done = 0
        if args.sched == "wsd" and ep == 0 and not wsd["fixed"] and step > 0:
            wsd["total"], wsd["fixed"] = step * args.epochs, True
            log(f"WSD: шагов в эпохе 1 — {step}; всего {wsd['total']} (оценка была {steps_est}); охлаждение с шага {int((1.0 - args.cooldown) * wsd['total'])}")
        save_last(ep + 1, 0)
    evaluate()
    save_last(args.epochs, 0)
    log(f"лучший val NDCG = {best:.5f}")
    if args.debias:
        pb = model.pos_bias.weight.detach().cpu().numpy().ravel()
        log("выученный позиционный сдвиг (pos 0,1,2,5,10,20,50,100,200): " +
            " ".join(f"{pb[i]:+.2f}" for i in [0, 1, 2, 5, 10, 20, 50, 100, 200]))
    if args.exclude_dir and not getattr(args, "skip_oof_export", False):
        predict_oof_train(args, data, dev, E_tr)
    del E_tr, E_va
    if E_te is not None:
        del E_te
    cmd_predict(args, data, dev)


def predict_oof_train(args, data, dev, E_tr):
    """Скор сети (лучший чекпойнт) для исключённых из обучения файлов train -> <out>/oof_train/<имя>.parquet."""
    cfg, sd, info = load_ckpt(args.out, args.ckpt)
    model = build_model(cfg).to(dev)
    model.load_state_dict(sd)
    ex = sorted(p.name for p in Path(args.exclude_dir).glob("*.parquet"))
    files = [f for f in parts(data, "train") if f.name in set(ex)]
    od = args.out / "oof_train"
    od.mkdir(exist_ok=True)
    log(f"OOF-скор для {len(files)} файлов train ({info})")
    for f in files:
        if (od / f.name).exists():
            continue
        p = predict_split(model, [f], E_tr, args, dev)
        cols = {"feed_id": pa.array(p["feed_id"].astype(np.int32)), "item_id": pa.array(p["item_id"].astype(np.int32)),
                "score": pa.array(p["score"].astype(np.float32))}
        if "prod" in p:
            cols["prod"] = pa.array(p["prod"].astype(np.float32))
        tmp = od / (f.stem + ".tmp")
        pq.write_table(pa.table(cols), tmp)
        os.replace(tmp, od / f.name)
    log(f"OOF-скор train: {od}")


def load_ckpt(run, which):
    """which = best (model.pt, выбран по val) или last (финальные веса last.pt: выбор не смотрел на val)."""
    if which == "best":
        ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        return ck["cfg"], ck["state_dict"], f"model.pt step {ck['step']}, val NDCG {ck['val_ndcg']:.5f}"
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    cfg = json.loads((run / "config.json").read_text())
    if ck.get("ema") is not None:
        return cfg, ck["ema"], f"last.pt (EMA) step {ck['step']}"
    return cfg, ck["state_dict"], f"last.pt step {ck['step']}"


def write_test(data, p, path):
    sub = pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                    "score": p["score"].astype(np.float32)})
    s = pq.read_table(data / "sample_submission.parquet", columns=["feed_id", "item_id"])
    ka = np.sort(s.column("feed_id").to_numpy().astype(np.int64) * 2 ** 32 + s.column("item_id").to_numpy())
    kb = np.sort(p["feed_id"].astype(np.int64) * 2 ** 32 + p["item_id"])
    if not np.array_equal(ka, kb) or not np.isfinite(p["score"]).all():
        raise SystemExit("файл предсказаний не совпадает с sample_submission")
    tmp = path.with_suffix(".tmp")
    pq.write_table(sub, tmp)
    os.replace(tmp, path)


def fold_of(user_id, k):
    """Фолды по пользователю — как в PROTOCOL.md и 03_train.py."""
    u = np.asarray(user_id).astype(np.uint64)
    return (((u * np.uint64(2654435761)) % np.uint64(2 ** 32)) % np.uint64(k)).astype(np.int64)


def feed_z_np(feed, s):
    start = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
    gid = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(feed)]))
    n = np.bincount(gid)
    m = np.bincount(gid, s) / n
    v = np.bincount(gid, (s - m[gid]) ** 2) / n
    return (s - m[gid]) / (np.sqrt(v[gid]) + 1e-9)


def cmd_finetune(args, data, dev):
    """Дообучение предобученной на train сети на val с честным OOF (как v6 у бустинга):
    фолд k — оценка; число эпох подбирается на фолде k+1 (обучение на остальных 8);
    затем refit на 9 фолдах с найденным числом эпох; предсказание фолда k и test.
    val перемешан случайно -> позиционного сдвига нет, pos_bias не используется."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg, init_sd, info = load_ckpt(args.init, args.init_ckpt)
    set_ist_eval_window(cfg.get("ist_eval_window", 3))
    cfg = dict(cfg)
    if args.ft_dropout is not None:
        cfg["dropout"] = args.ft_dropout
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    hmax = cfg["hmax"]
    log(f"старт с {args.init} ({info}); фолдов {args.folds}, сидов {args.ft_seeds}, до {args.ft_epochs} эпох, lr {args.ft_lr}")
    E_va = load_embeddings(data, "val", True)
    va = pa.concat_tables([pq.read_table(f) for f in parts(data, "val")])
    need_pop(cfg, data, ["val", "test"])
    blk = Block(va, E_va, hmax, split="val")
    del va
    nf = len(blk.feed_id)
    fold = fold_of(blk.user_id, args.folds)
    if args.ft_split == "day":
        # проверка «дообучение на более свежих днях помогает следующим дням»: 22.09 (день 16) -> 23–24.09
        fold = (blk.day >= 17).astype(np.int64)
        args.folds = 2
        log(f"разбиение по дням: 22.09 — {int((fold == 0).sum()):,} лент, 23–24.09 — {int((fold == 1).sum()):,} лент")
    # батчи внутри каждого фолда, один раз
    fb = {k: [blk.make(f) for f in blk.batches(args.max_tokens, args.max_bs, False, None, subset=fold == k)]
          for k in range(args.folds)}
    log(f"val: {nf:,} лент; батчей на фолд ~{np.mean([len(v) for v in fb.values()]):.0f}")
    E_te = load_embeddings(data, "test", True)
    te_files = parts(data, "test")
    amp = dev.type == "cuda" and args.amp

    @torch.no_grad()
    def predict_batches(model, batches):
        model.eval()
        fe, it, sc, tg = [], [], [], []
        for b in batches:
            tb = to_dev(b, dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                rel = model(tb)
            m = b["c_mask"]
            fe.append(np.repeat(b["feed_id"], m.sum(1)))
            it.append(b["item_id"][m])
            sc.append(rel.float().cpu().numpy()[m])
            tg.append(b["target"][m])
        model.train()
        return np.concatenate(fe), np.concatenate(it), np.concatenate(sc), np.concatenate(tg)

    def eval_ndcg(model, batches):
        f, _, s, y = predict_batches(model, batches)
        o = np.argsort(f, kind="stable")
        return ndcg(f[o], s[o], y[o])

    def train_phase(train_folds, epochs, seed, es_batches=None):
        """Обучение с init на батчах train_folds; если es_batches — вернуть NDCG после каждой эпохи."""
        torch.manual_seed(seed)
        model = build_model(cfg).to(dev)
        model.load_state_dict(init_sd)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=args.ft_lr, weight_decay=args.wd)
        warm = args.ft_warmup
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        batches = [b for k in train_folds for b in fb[k]]
        rng = np.random.default_rng(seed)
        curve = []
        if es_batches is not None:
            curve.append(eval_ndcg(model, es_batches))   # эпоха 0 = без дообучения
        for ep in range(epochs):
            for i in rng.permutation(len(batches)):
                tb = to_dev(batches[i], dev)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                    rel = model(tb)
                loss = loss_fn(rel, tb["target"], tb["c_mask"], cfg["loss"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            if es_batches is not None:
                curve.append(eval_ndcg(model, es_batches))
        return model, curve

    if args.ft_split == "day":
        # кривая: дообучение на 22.09, оценка на 23–24.09 (эпоха 0 = исходная сеть), несколько сидов
        curves = []
        for sd in range(args.ft_seeds):
            _, curve = train_phase([0], args.ft_epochs, args.seed + 1000 * sd, es_batches=fb[1])
            curves.append(curve)
            log(f"сид {sd + 1}: NDCG на 23–24.09 по эпохам 0..{args.ft_epochs} = " + " ".join(f"{c:.4f}" for c in curve))
        mc = np.mean(curves, 0)
        log("среднее по сидам: " + " ".join(f"{c:.4f}" for c in mc) + f"  (прирост лучшей эпохи {mc.max() - mc[0]:+.4f})")
        (out / "ftday_curve.json").write_text(json.dumps({"curves": curves, "mean": mc.tolist()}, indent=2))
        if args.ft_apply > 0:
            # дообучение на ВСЁМ val заданное число эпох -> предсказание test (val OOF невозможен: только сабмит)
            te_sum, te_keys = None, None
            for sd in range(args.ft_seeds):
                model, _ = train_phase([0, 1], args.ft_apply, args.seed + 1000 * sd)
                p = predict_split(model, te_files, E_te, args, dev)
                o2 = np.lexsort((p["item_id"], p["feed_id"]))
                tf, ti, ts = p["feed_id"][o2], p["item_id"][o2], p["score"][o2].astype(np.float64)
                te_keys = (tf, ti)
                te_sum = feed_z_np(tf, ts) if te_sum is None else te_sum + feed_z_np(tf, ts)
            write_test(data, {"feed_id": te_keys[0], "item_id": te_keys[1], "score": te_sum}, out / "test_only_submission.parquet")
            log(f"локальный экспорт (только test, val не оценить): {out / 'test_only_submission.parquet'}")
        return

    # продолжение после обрыва
    part = out / "partial.npz"
    sig = json.dumps({k: str(v) for k, v in sorted(vars(args).items()) if k not in ("heartbeat",)})
    oof_parts, te_sum, te_keys, k0, log_rows = {}, None, None, 0, []
    if part.exists():
        with np.load(part, allow_pickle=False) as z:
            if str(z["sig"]) == sig:
                k0 = int(z["k_done"])
                te_sum = z["te_sum"].copy()
                te_keys = (z["te_f"].copy(), z["te_i"].copy())
                for k in range(k0):
                    oof_parts[k] = (z[f"of{k}"].copy(), z[f"oi{k}"].copy(), z[f"os{k}"].copy(), z[f"oy{k}"].copy())
                log(f"ПРОДОЛЖАЮ: готово фолдов {k0}/{args.folds}")
            else:
                log("partial.npz от другого запуска — начинаю заново")
    t0 = time.time()
    for k in range(k0, args.folds):
        es = (k + 1) % args.folds
        fit_folds = [j for j in range(args.folds) if j not in (k, es)]
        all_folds = [j for j in range(args.folds) if j != k]
        o_sum, t_sum = None, None
        for sd in range(args.ft_seeds):
            seed = args.seed + 1000 * sd + k
            _, curve = train_phase(fit_folds, args.ft_epochs, seed, es_batches=fb[es])
            best_ep = int(np.argmax(curve))
            ep_refit = best_ep if args.no_refit_scale else max(best_ep, int(round(best_ep * 1.1)))
            if args.no_refit:
                model, _ = train_phase(fit_folds, best_ep, seed)
            else:
                model, _ = train_phase(all_folds, ep_refit, seed)
            f, i, s, y = predict_batches(model, fb[k])
            o = np.lexsort((i, f))
            f, i, s, y = f[o], i[o], s[o], y[o]
            o_sum = feed_z_np(f, s.astype(np.float64)) if o_sum is None else o_sum + feed_z_np(f, s.astype(np.float64))
            p = predict_split(model, te_files, E_te, args, dev)
            o2 = np.lexsort((p["item_id"], p["feed_id"]))
            tf, ti, ts = p["feed_id"][o2], p["item_id"][o2], p["score"][o2].astype(np.float64)
            if te_keys is None:
                te_keys = (tf, ti)
                te_sum = np.zeros(len(ts))
            assert np.array_equal(te_keys[0], tf) and np.array_equal(te_keys[1], ti)
            te_sum += feed_z_np(tf, ts) / (args.folds * args.ft_seeds)
            log(f"фолд {k + 1}/{args.folds} сид {sd + 1}: кривая на фолде {es + 1} (эп 0..{args.ft_epochs}) = "
                + " ".join(f"{c:.4f}" for c in curve) + f" -> эпох {best_ep} (refit {ep_refit})")
        oof_parts[k] = (f, i, o_sum / args.ft_seeds, y)
        fs = ndcg(f, o_sum, y)
        el = time.time() - t0
        log(f"фолд {k + 1}/{args.folds}: OOF NDCG = {fs:.5f} | прошло {el / 60:.1f} мин, осталось "
            f"~{el / (k + 1 - k0) * (args.folds - k - 1) / 60:.0f} мин")
        tmp = out / "partial.tmp.npz"
        dd = {"sig": np.array(sig), "k_done": k + 1, "te_sum": te_sum, "te_f": te_keys[0], "te_i": te_keys[1]}
        for j, (a, b_, c, d) in oof_parts.items():
            dd.update({f"of{j}": a, f"oi{j}": b_, f"os{j}": c, f"oy{j}": d})
        np.savez(tmp, **dd)
        os.replace(tmp, part)
    f = np.concatenate([oof_parts[k][0] for k in range(args.folds)])
    i = np.concatenate([oof_parts[k][1] for k in range(args.folds)])
    s = np.concatenate([oof_parts[k][2] for k in range(args.folds)])
    y = np.concatenate([oof_parts[k][3] for k in range(args.folds)])
    o = np.lexsort((i, f))
    f, i, s, y = f[o], i[o], s[o], y[o]
    score = ndcg(f, s, y)
    log(f"OOF val NDCG = {score:.5f}")
    pq.write_table(pa.table({"feed_id": f.astype(np.int32), "item_id": i.astype(np.int32),
                             "target": y.astype(np.int8), "score": s.astype(np.float32)}), out / "oof_val.parquet")
    write_test(data, {"feed_id": te_keys[0], "item_id": te_keys[1], "score": te_sum}, out / "submission.parquet")
    (out / "metrics.json").write_text(json.dumps({"oof_ndcg": score, "init": str(args.init)}, indent=2))
    log(f"локальный экспорт: {out / 'submission.parquet'} (проверен по sample_submission)")
    part.unlink(missing_ok=True)


def cmd_predict(args, data, dev):
    out = args.out
    cfg, sd, info = load_ckpt(out, args.ckpt)
    if getattr(args, "fp32_sim", False):
        cfg["fp32_sim"] = True       # инференс сети, обученной с bf16-cos, с точными cos (аудит: +0.0003 на сеть)
    set_ist_eval_window(cfg.get("ist_eval_window", 3))
    model = build_model(cfg).to(dev)
    model.load_state_dict(sd)
    args.hmax = cfg["hmax"]
    need_pop(cfg, data, ["val", "test"])
    log(f"чекпойнт {info}")
    for split in ["val", "test"]:
        E = load_embeddings(data, split, True)
        p = predict_split(model, parts(data, split), E, args, dev)
        if "prod" in p:   # скор вспомогательной головы -> <out>/prod/ в формате запуска (для 08_nnfeat / 04_blend)
            (out / "prod").mkdir(exist_ok=True)
            q = {"feed_id": p["feed_id"], "item_id": p["item_id"], "score": p["prod"]}
            if split == "val":
                pq.write_table(pa.table({"feed_id": q["feed_id"].astype(np.int32), "item_id": q["item_id"].astype(np.int32),
                                         "target": p["target"].astype(np.int8), "score": q["score"].astype(np.float32)}),
                               out / "prod" / "val_pred.parquet")
                log(f"prod-голова: val NDCG = {ndcg(p['feed_id'], p['prod'], p['target']):.5f}")
            else:
                write_test(data, q, out / "prod" / "submission.parquet")
        if split == "val":
            log(f"val NDCG (проверка) = {ndcg(p['feed_id'], p['score'], p['target']):.5f}")
            pq.write_table(pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                                     "target": p["target"].astype(np.int8), "score": p["score"].astype(np.float32)}),
                           out / "val_pred.parquet")
        else:
            sub = pa.table({"feed_id": p["feed_id"].astype(np.int32), "item_id": p["item_id"].astype(np.int32),
                            "score": p["score"].astype(np.float32)})
            s = pq.read_table(data / "sample_submission.parquet", columns=["feed_id", "item_id"])
            ka = np.sort(s.column("feed_id").to_numpy().astype(np.int64) * 2 ** 32 + s.column("item_id").to_numpy())
            kb = np.sort(p["feed_id"].astype(np.int64) * 2 ** 32 + p["item_id"])
            if not np.array_equal(ka, kb) or not np.isfinite(p["score"]).all():
                raise SystemExit("файл предсказаний не совпадает с sample_submission")
            pq.write_table(sub, out / "submission.parquet")
            log(f"локальный экспорт: {out / 'submission.parquet'} (проверен по sample_submission)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict", "finetune"])
    ap.add_argument("--ckpt", default="best", choices=["best", "last"], help="predict: model.pt или last.pt")
    # finetune: дообучение на val по фолдам (честный OOF)
    ap.add_argument("--init", type=Path, help="finetune: папка предобученного запуска")
    ap.add_argument("--init-ckpt", default="last", choices=["best", "last"])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--ft-seeds", type=int, default=1)
    ap.add_argument("--ft-epochs", type=int, default=8)
    ap.add_argument("--ft-lr", type=float, default=2e-4)
    ap.add_argument("--ft-warmup", type=int, default=30)
    ap.add_argument("--ft-dropout", type=float, default=None)
    ap.add_argument("--ft-split", default="user", choices=["user", "day"],
                    help="finetune: user = честный OOF по фолдам; day = дообучить на 22.09, оценить на 23–24.09")
    ap.add_argument("--ft-apply", type=int, default=0, help="finetune day: дообучить на всём val столько эпох -> сабмит test")
    ap.add_argument("--no-refit", action="store_true", help="finetune: без refit на 9 фолдах")
    ap.add_argument("--no-refit-scale", action="store_true", help="finetune: refit без +10%% эпох")
    ap.add_argument("--data", default=".", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # данные
    ap.add_argument("--train-every", type=int, default=1, help="брать каждый N-й файл train")
    ap.add_argument("--train-offset", type=int, default=0)
    ap.add_argument("--skip-oof-export", "--no-oof", dest="skip_oof_export", action="store_true",
                    help="08.12 W5: пропустить экспорт 32 OOF train файлов после обучения (экономия 15 мин)")
    ap.add_argument("--exclude-dir", type=Path, default=None,
                    help="не учиться на файлах train с такими именами (папка признаков бустинга) -> OOF-скор для стекинга")
    ap.add_argument("--hmax", type=int, default=256, help="сколько последних событий истории брать")
    ap.add_argument("--max-tokens", type=int, default=12000, help="кандидатов в батче (B * maxM)")
    ap.add_argument("--eval-tokens", type=int, default=24000)
    ap.add_argument("--max-bs", type=int, default=256)
    ap.add_argument("--no-emb-ram", dest="emb_ram", action="store_false",
                    help="не грузить эмбеддинги train (10 ГБ) в RAM, читать с диска")
    # модель
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hist-layers", type=int, default=1)
    ap.add_argument("--act", default="relu", choices=["relu", "gelu"], help="активация FFN трансформеров (relu — старые сети)")
    ap.add_argument("--exposed", action="store_true", help="в основном лоссе только кандидаты не ниже последнего клика ленты (точно просмотренные)")
    ap.add_argument("--rnd-w", type=float, default=1.0, help="вес случайных лент train (feats/rnd.npz); 1 = выключено")
    ap.add_argument("--pair-topk", type=int, default=0, help="arch pair: сколько ближайших по cos событий брать на кандидата (0 = все)")
    ap.add_argument("--pair-last", type=int, default=0, help="arch pair: сколько последних событий брать всегда")
    ap.add_argument("--pair-sel", default="cos", choices=["cos", "cat", "learn"], help="arch pair: отбор событий — по cos с кандидатом, по категории кандидата и свежести, или по обученной мере")
    ap.add_argument("--pair-w", type=int, default=1, help="arch pair: множитель ширины парного MLP (проекции 48, скрытый 128, выход 32)")
    ap.add_argument("--pair-jit", action="store_true", help="arch pair: при обучении число отбираемых событий случайно на каждом батче (k/2..2k, last/2..2·last)")
    ap.add_argument("--pair-sel-w", type=float, default=0.2, help="arch pair, --pair-sel learn: вес вспомогательной потери меры отбора")
    ap.add_argument("--pair-heads", type=int, default=1, help="arch pair: сколько независимых голов внимания")
    ap.add_argument("--pair-stages", type=int, default=1, help="arch pair: сколько проходов парного внимания")
    ap.add_argument("--pair-cv", action="store_true", help="arch pair: covis для каждой пары кандидат x событие (19_covis_pair.py)")
    ap.add_argument("--pair-hist", action="store_true", help="arch pair: сначала энкодер истории, затем парные взаимодействия")
    ap.add_argument("--arch", default="trans", choices=["trans", "pair", "hybrid", "hz"], help="trans — трансформер; pair — парные взаимодействия кандидат x событие; hz — трансформер в стиле hivaze (25.11)")
    ap.add_argument("--hist-norm", action="store_true", help="финальный LayerNorm энкодера истории (при norm_first его нет, память не нормирована)")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--loss", default="listwise", choices=["listwise", "bce", "both", "excl"])
    ap.add_argument("--xf", action="store_true", help="доп. признаки: популярность item в части датасета, z-score f1..f5 в ленте")
    ap.add_argument("--catf", action="store_true", help="явные категорийные признаки (доля категории в истории/последних/кликах/ленте)")
    ap.add_argument("--bias-mlp", action="store_true", help="позиционный сдвиг зависит от позиции, длины ленты и истории")
    ap.add_argument("--fcat", action="store_true",
                    help="для каждой категории свой наклон по z-score f1..f5 в ленте (эффект f2 зависит от категории)")
    ap.add_argument("--hf", action="store_true",
                    help="f4/f5 товаров истории (11_itemf.py) + похожесть кандидата на привычки пользователя по f4/f5")
    ap.add_argument("--istat2", action="store_true",
                    help="популярность товара в историях + CTR пользователя в категории (прошлое, 10b_itemstats2.py)")
    ap.add_argument("--istat", action="store_true", help="статистики товара/пользователя из прошлого train (10_itemstats.py)")
    ap.add_argument("--dw", action="store_true",
                    help="веса лент train под распределение test: длина истории x длина ленты (15_domain_weights.py)")
    ap.add_argument("--cfv", action="store_true", help="CF-векторы товаров (28_cfvec.py): CF-сходства кандидата с историей (22.11, H11)")
    ap.add_argument("--covis", action="store_true",
                    help="совместная встречаемость кандидата с историей в историях train (16_covis.py), без утечки")
    ap.add_argument("--past", action="store_true",
                    help="прошлые показы тому же пользователю: что показывали и что он пролистал/кликнул в прошлых лентах train (25_past.py)")
    ap.add_argument("--cpop", action="store_true",
                    help="популярность товара в своём периоде по чужим лентам (13_cpop.py), без утечки своего клика")
    ap.add_argument("--idemb", action="store_true",
                    help="обучаемые эмбеддинги id частых товаров (12_idvocab.py) для кандидатов и истории")
    ap.add_argument("--xf-mode", default="both", choices=["both", "pop", "fz"], help="--xf: какие признаки (fz = только z-score f1..f5)")
    ap.add_argument("--aux-next", type=float, default=0.0, help="вес самообучения по истории (угадать последнее событие), 0 = выкл")
    ap.add_argument("--aux-loss", default="listnet", choices=["listnet", "pl"], help="потеря головы ранкера: listnet (softmax(-ранг/tau)) или pl (Плакетт–Льюс по первым --aux-k местам)")
    ap.add_argument("--aux-k", type=int, default=5, help="--aux-loss pl: сколько первых мест ранкера")
    ap.add_argument("--aux-tau", type=float, default=10.0, help="температура цели вспомогательной головы (ранг/tau)")
    ap.add_argument("--aux-pos", type=float, default=0.0, help="вес вспомогательной головы (порядок боевого ранкера), 0 = выкл")
    ap.add_argument("--aux-wcat", type=float, default=0.0, help="вес ListNet головы ранкера внутри (лента, категория), 0 = выкл (H19)")
    ap.add_argument("--main-w", type=float, default=1.0, help="вес основной потери кликов (0 = только вспомогательные цели; R-pre, 22.11)")
    ap.add_argument("--aux-shuffle", action="store_true", help="контроль: цель головы ранкера — случайная перестановка в ленте на каждом шаге")
    ap.add_argument("--wcat-tau", type=float, default=0.0, help="температура цели внутри категории; 0 = как --aux-tau")
    ap.add_argument("--aux-fut", type=float, default=0.0, help="вес головы «будущего намерения» (23_fut.py), 0 = выкл")
    ap.add_argument("--fut-tau", type=float, default=0.05, help="температура цели будущего намерения: softmax(max cos / tau) в ленте")
    ap.add_argument("--fut-col", type=int, default=0, choices=[0, 1], help="0 = все новые события, 1 = без 5 ранних (после клика)")
    ap.add_argument("--aux-clean", action="store_true",
                    help="вспомогательная голова не учится на случайных лентах train: вес её потери (1 - q), q из feats/rnd.npz; веса лент в основной потере не меняются")
    ap.add_argument("--no-debias", dest="debias", action="store_false", help="без поправки на позицию")
    # обучение
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--opt", default="adamw", choices=["adamw", "muon"], help="оптимизатор: adamw (как было) или muon (Muon на матрицах + AdamW на остальном, 23.11)")
    ap.add_argument("--xcols", action="store_true", help="доп. столбцы в ленте (z / перцентиль f, max cos по типам событий, счёт категории по типам, давность) + линейный обход (25.11)")
    ap.add_argument("--hz-ret", type=int, default=16, help="arch hz: число событий в поиске TabR (0 — без поиска)")
    ap.add_argument("--rival-ret", type=int, default=0, help="arch hz (08.12): TabR-поиск по K ближайшим соперникам той же категории в ленте (0 — выкл, рек. 8)")
    ap.add_argument("--ret-quota", type=int, default=0, help="arch hz (08.12 Path C): число квотных мест из hz-ret под редкие типы (et!=1) и старую историю (pos>=96), 0 — выкл")
    ap.add_argument("--hz-blocks", type=int, default=2, help="arch hz: пар блоков (cross-attention + self-attention кандидатов)")
    ap.add_argument("--hz-ffn", type=int, default=2, help="arch hz: ширина FFN / d")
    ap.add_argument("--hz-cat", action="store_true", help="arch hz + --xcols (08.12, H39): сравнение внутри категории — столбцы (z, перцентиль) в группе (лента, категория) и надбавки «та же категория» / cos во внимании кандидатов")
    ap.add_argument("--hz-nogate", action="store_true", help="arch hz: без гейта внимания")
    ap.add_argument("--cat-ctx", action="store_true", help="arch hz (08.12): приор (та же категория + S_cc + eye) в hz_self и 33 внутрикатегорийных признака")
    ap.add_argument("--pseudo-head", action="store_true", help="--aux-hist (08.12): отдельная голова для псевдо-лент без lin_by (не портит калибровку на тёплых)")
    ap.add_argument("--cat-local", action="store_true", help="08.12 Wave 2 (поверх --cat-ctx, hz/pair/hybrid): 7 локальных подкластер-разниц двойников + 4 same-cat hist/pcv + покатегорийный наклон cat_fcat + категорийный pair_ctx")
    ap.add_argument("--hist-bigru", action="store_true", help="08.12 Слагаемое 4: заменить энкодер истории на двунаправленный GRU (HistoryBiGRU с безопасной компактизацией дыр)")
    ap.add_argument("--muon-mom", type=float, default=0.95, help="--opt muon: момент Nesterov")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "wsd"], help="расписание lr: cosine (как было) или wsd (константа + охлаждение)")
    ap.add_argument("--cooldown", type=float, default=0.2, help="--sched wsd: доля шагов охлаждения в конце")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=0, help="0 = без early stopping")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--item-mlp", action="store_true", help="нелинейная башня содержания товара (ItemTower), на старте = Linear")
    ap.add_argument("--item-mlp-h", type=int, default=2, help="--item-mlp: ширина скрытого слоя башни = h * d")
    ap.add_argument("--item-film", action="store_true", help="--item-mlp: сдвиг скрытого слоя башни по категории (FiLM-bias)")
    ap.add_argument("--distill", type=float, default=0.0, help="вес мягкой цели ансамбля-учителя (27_teacher.py), 0 = выкл")
    ap.add_argument("--distill-dir", type=Path, default=None, help="папка 27_teacher.py (<файл train>.npz, meta.json, DONE)")
    ap.add_argument("--distill-tau", type=float, default=1.0, help="температура: softmax(a·zsum/T) против softmax(rel/T)")
    ap.add_argument("--aux-hist", type=float, default=0.0,
                    help="вес псевдо-лент из кликов истории (make_pseudo; только --arch pair); 0 = выкл")
    ap.add_argument("--hist-own", type=int, default=24, help="--aux-hist: некликнутых кандидатов своей ленты в псевдо-ленте")
    ap.add_argument("--hist-oth", type=int, default=24, help="--aux-hist: позитивов других якорей батча в псевдо-ленте")
    ap.add_argument("--hist-neg", default="rand", choices=["rand", "hard"], help="--aux-hist (08.12): отрицательные псевдо-лент: rand — как раньше (84%% из другой категории); hard — та же категория: свои сначала, чужие — похожие из лент батча")
    ap.add_argument("--hist-k", type=int, default=1, help="--aux-hist (07.12): якорей истории на ленту за шаг; потеря — среднее по якорям")
    ap.add_argument("--hist-anchor", default="click", choices=["click", "nonfeed", "nonfeed_clean", "all"], help="--aux-hist (06.12): какие события истории — цели псевдо-лент: click — клик из ленты (как 14.11), nonfeed — все прочие, nonfeed_clean — без шумных et in {4,7,9}, all — любые")
    ap.add_argument("--fp32-sim", action="store_true", help="матрицы cos кандидат x история в fp32 (при обучении; в predict — переопределяет чекпойнт)")
    ap.add_argument("--feed-eq", type=float, default=0.0,
                    help="равный вес лент в градиенте: потеря x (лент в батче / N); N ~ среднее число лент в батче (130); 0 = выкл")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recency-tau", type=float, default=0.0,
                    help="вес ленты train = exp((день - 14) / tau): свежие дни важнее (дрейф каталога); 0 = выкл")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA весов (например 0.999); 0 = выкл")
    ap.add_argument("--ckpt-min", type=float, default=10, help="чекпойнт для продолжения каждые N минут")
    ap.add_argument("--heartbeat", type=int, default=180, help="строка прогресса не реже раза в N секунд")
    ap.add_argument("--restart", action="store_true", help="начать заново, игнорируя last.pt")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="train: начать с весов готового запуска (дообучение, например на поздних днях train)")
    ap.add_argument("--init-from-ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--ft-val-fold", type=int, default=-1, help="05.12: дообучение только на val без фолда k (по пользователю); val-предикт — только фолд k")
    ap.add_argument("--ft-val-nfold", type=int, default=5)
    ap.add_argument("--train-val", type=int, default=0, help="ленты val в обучение, каждый файл K раз за эпоху (22.11; предсказывать --ckpt last)")
    ap.add_argument("--day-min", type=int, default=-1,
                    help="train: только ленты с днём >= N (0 = 06.09; 11..13 = 17–19.09); -1 = все")
    ap.add_argument("--day-max", type=int, default=-1,
                    help="train: только ленты с днём <= N (8 = до 14.09: «дальний val» — val через 8–10 дней, как приват); -1 = все")
    ap.add_argument("--ist-lag", action="store_true",
                    help="istat в train с отставанием как на тесте (7-10 дней): строки C видят только A, строки B — ничего")
    ap.add_argument("--ist-eval-window", type=int, default=3, choices=[1, 2, 3],
                    help="istat для val/test: 3 = весь train (A+B+C); 2 = A+B (вместе с --day-max 8)")
    ap.add_argument("--lead", action="store_true",
                    help="будущие показы товара у других пользователей (26_lead.py -> feats/lead); окно будущего при обучении случайное 0–96 ч")
    ap.add_argument("--lead-dir", type=Path, default=FEATS_ROOT / "lead",
                    help="--lead: папка признаков (feats/lead — поток всех лент train; feats/lead_rnd — только случайные ленты, как test)")
    ap.add_argument("--lead-val", default="day", choices=["day", "full"],
                    help="--lead на val: day — будущее до конца своего дня (как последний день привата); full — 96 ч")
    ap.add_argument("--covis-seq", action="store_true", help="последовательный covis (19b_covis_seq.py -> feats/covis_seq): пары near/far в pair_g и суммы в cnum")
    ap.add_argument("--cf-drop", type=float, default=0.0, help="обучение: доля кандидатов, у которых covis/istat/парный covis маскируются как у нового объявления (DropoutNet)")
    ap.add_argument("--aux-ret", type=float, default=0.0,
                    help="вес учителя-отборщика: InfoNCE «товар попал в ленту этого пользователя» против товаров чужих лент батча (20.11); 0 = выкл")
    ap.add_argument("--ret-feat", action="store_true", help="cos(вектор пользователя, вектор товара) отборщика и его z-score в ленте — признак кандидата")
    ap.add_argument("--ret-neg", default="cat", choices=["cat", "all"], help="--aux-ret: негативы той же категории (cat) или все чужие кандидаты батча (all)")
    ap.add_argument("--fut-in", action="store_true",
                    help="H16 LUPI: max cos кандидата с событиями пользователя после ленты (23_fut.py) — привилегированный вход только при обучении; на оценке нули")
    ap.add_argument("--fut-in-drop", type=float, default=0.0, help="--fut-in: вероятность не дать ленте привилегированный вход")
    ap.add_argument("--lead-drop", type=float, default=0.0,
                    help="--lead, обучение: с этой вероятностью окно будущего ленты = 0 (сеть учится работать без будущего)")
    ap.add_argument("--hist-noemb", action="store_true",
                    help="05.12: события истории без эмбеддинга не выбрасывать — токены hz с меткой noemb, счётчики категории / типа по всем событиям")
    ap.add_argument("--xin", type=Path, default=None,
                    help="05.12 (J7): доп. входы кандидата из папки xin_prep.py (<split>/<часть>.npy + meta.json); в сеть — значение и z-score в ленте")
    ap.add_argument("--lead-fixwin", action="store_true",
                    help="--lead, обучение: окно будущего ленты по хешу feed_id (одно во всех эпохах; как у учителя 27_teacher.py --lead-fixwin)")
    ap.add_argument("--tth", type=int, default=0,
                    help="08.12: injected aux-hist из val+test K раз/эпоху (0%% меток val)")
    args = ap.parse_args()
    global LEAD_VAL, LEAD_DROP, CF_DROP, LEAD_FIXWIN, VAL_FOLD, TTH
    if getattr(args, "ft_val_fold", -1) >= 0:
        VAL_FOLD = (args.ft_val_fold, args.ft_val_nfold)
    LEAD_VAL = args.lead_val
    LEAD_DROP = args.lead_drop
    LEAD_FIXWIN = getattr(args, "lead_fixwin", False)
    CF_DROP = args.cf_drop
    TTH = getattr(args, "tth", 0) > 0
    data = find_root(args.data)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    if args.mode == "train":
        cmd_train(args, data, dev)
    elif args.mode == "finetune":
        cmd_finetune(args, data, dev)
    else:
        cmd_predict(args, data, dev)


if __name__ == "__main__":
    main()
