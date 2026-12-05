"""02.12: сколько батчей/с даёт подготовка данных (фоновый поток batch_stream) для ближнего hz — без GPU.
Если поток данных медленнее, чем ~7 it/s обучения на 3060, — арендная карта упрётся в CPU, и сначала нужен параллельный загрузчик.
Данные — val (эмбеддинги val малы); число токенов в батче как в обучении (max_tokens 12000)."""
import sys
import time

import numpy as np

sys.path.insert(0, r"D:\avitoTech\competition")
import nn_rank as m

DATA = r"D:\avitoTech\competition\competition"
cfg = dict(istat=True, covis=True, lead=True, lead_dir=r"D:\avitoTech\feats\lead_rnd", pair_cv=True, fp32_sim=True)
m.need_pop(cfg, DATA, ["val"])
E = m.load_embeddings(DATA, "val", True)
files = sorted((m.Path(DATA) / "val" / "impressions").glob("*.parquet"))[:int(sys.argv[1]) if len(sys.argv) > 1 else 8]

# 1) только чтение файла + Block (разбор parquet, признаки на файл)
t0 = time.time()
blks = [m.Block(f, E, 256) for f in files]
t_blk = time.time() - t0
# 2) только make (сборка батчей)
nb, tok, feeds, nbytes = 0, 0, 0, 0
rng = np.random.default_rng(0)
t0 = time.time()
for b in blks:
    b.ld_rng = np.random.default_rng(1)   # как при обучении: случайное окно канала
    for fs in b.batches(12000, 256, True, rng):
        bb = b.make(fs)
        nb += 1
        feeds += len(fs)
        tok += bb["c_mask"].size
        nbytes += sum(v.nbytes for v in bb.values() if isinstance(v, np.ndarray))
t_make = time.time() - t0
print(f"файлов {len(files)}, лент {feeds}, батчей {nb}, слотов кандидатов/батч {tok / nb:.0f}, лент/батч {feeds / nb:.0f}, МБ/батч {nbytes / nb / 1e6:.1f}")
print(f"Block: {t_blk:.1f}s ({t_blk / nb * 1000:.0f} мс/батч);  make: {t_make:.1f}s ({t_make / nb * 1000:.0f} мс/батч)")
print(f"поток данных (1 поток): {nb / (t_blk + t_make):.1f} батч/с")
