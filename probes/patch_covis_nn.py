"""Патч nn_rank.py (08.11): флаг --covis — признаки совместной встречаемости из 16_covis.py
(feats\\covis_nn\\<split>\\<файл>.npz; train — по корзинам, val/test — окно IST_EVAL_WINDOW: 2 или 3).
По умолчанию поведение прежнее. Пишет копию, проверяет компиляцию, бэкап, os.replace."""
import os
import py_compile
import shutil

SRC = r"D:\avitoTech\competition\nn_rank.py"
NEW = r"D:\avitoTech\tmp\nn_rank_new.py"
BAK = r"D:\avitoTech\competition\nn_rank_backup_0811b.py"
s = open(SRC, encoding="utf-8").read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)


# 1. глобалы + загрузка
rep('def user_parity(u):\n',
    'COVIS = False     # 16_covis.py: совместная встречаемость товаров в историях train (флаг --covis)\n'
    'COVIS_DIR = Path(r"D:\\avitoTech\\feats\\covis_nn")\n'
    'NCV = 4           # [log1p(1000 cv30), log1p(1000 cv256), log1p(nU), индекс есть] + 2 z-score в ленте (в forward)\n'
    '\n'
    '\n'
    'def load_covis():\n'
    '    global COVIS\n'
    '    if not COVIS:\n'
    '        assert (COVIS_DIR / "DONE").exists(), f"нет {COVIS_DIR / \'DONE\'} — сначала 16_covis.py"\n'
    '        COVIS = True\n'
    '        log(f"covis: признаки из {COVIS_DIR}")\n'
    '\n'
    '\n'
    'def user_parity(u):\n')

# 2. Block: загрузка массива файла
rep('        self.ncand = np.diff(self.coff)\n',
    '        self.ncand = np.diff(self.coff)\n'
    '        self.cv = None\n'
    '        if COVIS:\n'
    '            assert not isinstance(path, pa.Table), "covis: нужен путь к файлу"\n'
    '            zc = np.load(COVIS_DIR / split / (Path(path).name + ".npz"))\n'
    '            self.cv = zc["x"] if split == "train" else zc[f"x{max(IST_EVAL_WINDOW, 2)}"]\n'
    '            assert len(self.cv) == len(self.item), (path, len(self.cv), len(self.item))\n')

# 3. Block.make: батч
rep('            b["c_cpop"][r, c, 2] = ch > 0\n',
    '            b["c_cpop"][r, c, 2] = ch > 0\n'
    '        if self.cv is not None:\n'
    '            b["c_cv"] = np.zeros((B, M, NCV), np.float32)\n'
    '            b["c_cv"][r, c] = self.cv[src]\n')

# 4. Ranker.__init__
rep('idemb_n=0, cpop=False):\n        super().__init__()\n        self.cpop = cpop\n',
    'idemb_n=0, cpop=False, covis=False):\n        super().__init__()\n        self.cpop = cpop\n        self.covis = covis\n')
rep('        nx += NCPOP if cpop else 0\n',
    '        nx += NCPOP if cpop else 0\n'
    '        nx += (NCV + 2) if covis else 0\n')

# 5. forward
rep('        if self.istat2:\n            # популярность в историях train (прошлое)',
    '        if self.covis:\n'
    '            # совместная встречаемость кандидата с историей (16_covis.py) + z-score cv30/cv256 в ленте\n'
    '            cvf = b["c_cv"].float()\n'
    '            w = c_mask[..., None].float()\n'
    '            raw = cvf[..., :2]\n'
    '            mu = (raw * w).sum(1, keepdim=True) / n_c[..., None]\n'
    '            sd = (((raw - mu) ** 2) * w).sum(1, keepdim=True).div(n_c[..., None]).sqrt()\n'
    '            zc = ((raw - mu) / (sd + 1e-3)).clamp(-5, 5) * w\n'
    '            num = torch.cat([num, cvf, zc], -1)\n'
    '        if self.istat2:\n            # популярность в историях train (прошлое)')

# 6. build_model
rep('                  cfg.get("cpop", False))\n',
    '                  cfg.get("cpop", False), cfg.get("covis", False))\n')

# 7. need_pop
rep('    if cfg.get("cpop", False):\n        load_cpop()\n',
    '    if cfg.get("cpop", False):\n        load_cpop()\n'
    '    if cfg.get("covis", False):\n        load_covis()\n')

# 8. конфиг train
rep('"idemb", "cpop", "dw"]}', '"idemb", "cpop", "dw", "covis"]}')

# 9. аргумент
rep('    ap.add_argument("--cpop", action="store_true",\n',
    '    ap.add_argument("--covis", action="store_true",\n'
    '                    help="совместная встречаемость кандидата с историей в историях train (16_covis.py), без утечки")\n'
    '    ap.add_argument("--cpop", action="store_true",\n')

open(NEW, "w", encoding="utf-8").write(s)
py_compile.compile(NEW, doraise=True)
shutil.copyfile(SRC, BAK)
os.replace(NEW, SRC)
print("patched OK; backup:", BAK)
