"""Конвейер B: общие функции сборки — пути, sha256, чтение предиктов, WZP, запись Parquet.

Пути задаются переменными окружения (по умолчанию — в скобках, относительно текущей папки):
  AVITO_DATA  (data)        — распакованный competition.zip; нужен только для сверки ключей с sample_submission (необязательно);
  AVITO_ART_B (artifacts_b) — входы конвейера B: копия artifacts_outside_git/artifacts_b из пакета;
  AVITO_RUNS  (runs)        — папки запусков: члены eq_kd7 и выходы сборок.
Все функции считают в порядке строк «по возрастанию (feed_id, item_id)» — так отсортированы файлы предсказаний обоих конвейеров."""
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import ndtri

for _s in (sys.stdout, sys.stderr):   # кириллица в логе не должна падать на консоли cp1252 / при python -I
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError):
        pass

DATA = Path(os.environ.get("AVITO_DATA", "data"))
ART_B = Path(os.environ.get("AVITO_ART_B", "artifacts_b"))
RUNS = Path(os.environ.get("AVITO_RUNS", "runs"))
TEST_ROWS, TEST_FEEDS = 2_904_806, 28_595
T0 = time.time()

try:
    import psutil
except ImportError:          # psutil не обязателен: без него нет ожидания памяти и замера пика
    psutil = None


def log(s):
    print(f"[{time.time() - T0:6.1f}s] {s}", flush=True)


def wait_mem(need_gb=1.8, max_min=30):
    """Ждать, пока свободной RAM станет >= need_gb ГиБ (проверка раз в минуту, не дольше max_min минут)."""
    if psutil is None:
        return None
    for i in range(max_min + 1):
        a = psutil.virtual_memory().available / 2**30
        if a >= need_gb:
            return a
        log(f"свободно {a:.2f} ГиБ < {need_gb}; жду 60 с ({i}/{max_min})")
        time.sleep(60)
    raise SystemExit(f"за {max_min} мин не освободилось {need_gb} ГиБ RAM")


def peak_mb():
    if psutil is None:
        return None
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**20)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_sha_file(p):
    h = sha256(p)
    Path(str(p) + ".sha256").write_text(f"{h}  {Path(p).name}\n", encoding="utf-8", newline="\n")   # LF: для sha256sum -c
    return h


def content_sha256(feed, item, score):
    """sha256 содержимого файла предсказаний, не зависящий от библиотеки-писателя parquet:
    строки по возрастанию (feed_id, item_id), затем байты feed_id int32 LE, item_id int32 LE, score float32 LE подряд."""
    f = np.asarray(feed).astype("<i4")
    i = np.asarray(item).astype("<i4")
    s = np.asarray(score).astype("<f4")
    o = np.lexsort((i, f))
    h = hashlib.sha256()
    for a in (f[o], i[o], s[o]):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def read_sub(p):
    """feed_id int32, item_id int32, score (как в файле) — порядок строк файла."""
    t = pq.read_table(p, columns=["feed_id", "item_id", "score"])
    f = t.column("feed_id").to_numpy().astype(np.int32)
    i = t.column("item_id").to_numpy().astype(np.int32)
    s = t.column("score").to_numpy()
    return f, i, s


def file_content_sha256(p):
    f, i, s = read_sub(p)
    return content_sha256(f, i, s)


def writer_of(p):
    """Чем записан parquet (поле created_by): «Polars (python) version 2.1.0 (…)», «Polars», «parquet-cpp-arrow version 25.0.1»."""
    return pq.ParquetFile(p).metadata.created_by


def current_writers():
    out = {}
    try:
        import polars
        out["polars"] = polars.__version__
    except ImportError:
        out["polars"] = None
    import pyarrow
    out["pyarrow"] = pyarrow.__version__
    out["numpy"] = np.__version__
    import scipy
    out["scipy"] = scipy.__version__
    return out


def keyof(f, i):
    return (np.asarray(f).astype(np.int64) << 32) | np.asarray(i).astype(np.int64)


class Feeds:
    """Структура лент для строк, отсортированных по (feed_id, item_id): начало ленты st, длина ct, номер ленты строки fi."""

    def __init__(self, feed_sorted):
        feed_sorted = np.asarray(feed_sorted)
        brk = np.flatnonzero(np.diff(feed_sorted)) + 1
        self.st = np.concatenate([[0], brk]).astype(np.int64)
        self.ct = np.diff(np.concatenate([self.st, [len(feed_sorted)]])).astype(np.int64)
        self.fi = np.repeat(np.arange(len(self.st), dtype=np.int32), self.ct)
        self.feeds = feed_sorted[self.st]


def read_keyed(p, key):
    """Предикт p (feed_id, item_id, score) -> float32 в порядке key (отсортированные ключи feed_id<<32|item_id).
    Как bank_lib.align: те же строки, без дублей, без NaN; score -> float64 -> float32."""
    f, i, s = read_sub(p)
    k = keyof(f, i)
    s = s.astype(np.float64)
    assert len(k) == len(key), (p, "строк", len(k), len(key))
    assert len(np.unique(k)) == len(k), (p, "дубли ключей")
    pos = np.searchsorted(key, k)
    pos[pos >= len(key)] = 0
    assert np.array_equal(key[pos], k), (p, "ключи не совпадают с базой")
    assert np.isfinite(s).all(), (p, "NaN/inf")
    out = np.empty(len(key), np.float32)
    out[pos] = s.astype(np.float32)
    return out


def wzp(v, F):
    """WZP конвейера B: 0.5·clip(z, −3, 3) + 0.5·Φ⁻¹((r + 0.5)/n) внутри ленты.
    z — z-score со стандартным отклонением ddof=1 (не меньше 1e-9); r — порядковый ранг с 0 по возрастанию v,
    ничьи — по item_id (np.lexsort((v, fi)) на строках в порядке (feed_id, item_id)). Считается в float64."""
    st, ct, fi = F.st, F.ct, F.fi
    v = np.asarray(v).astype(np.float64)
    mu = np.add.reduceat(v, st) / ct
    dd = v - mu[fi]
    sd = np.maximum(np.sqrt(np.add.reduceat(dd * dd, st) / np.maximum(ct - 1, 1)), 1e-9)
    z = np.clip(dd / sd[fi], -3, 3)
    del dd
    o = np.lexsort((v, fi))
    r = np.empty(len(v))
    r[o] = np.arange(len(v)) - np.repeat(st, ct)
    del o
    return 0.5 * z + 0.5 * ndtri((r + 0.5) / ct[fi])


def untie(sc, F):
    """float32 без ничьих внутри ленты. Платформа при ничьей ставит негатив выше, поэтому там, где приведение к float32
    склеивает разные float64, старшее значение поднимается на 1 ulp (итеративно). Порядок float32 = порядок float64."""
    fi = F.fi
    s32 = sc.astype(np.float32)
    o = np.lexsort((sc, fi))
    nudged = 0
    for _ in range(50):
        a, b = o[:-1], o[1:]
        bad = (fi[a] == fi[b]) & (s32[b] <= s32[a])
        if not bad.any():
            return s32, nudged
        s32[b[bad]] = np.nextafter(s32[a[bad]], np.float32(np.inf))
        nudged += int(bad.sum())
    raise RuntimeError("untie: не сошлось за 50 итераций")


def ties_rows(s, F):
    """Число строк, совпавших по значению с соседом внутри ленты."""
    o = np.lexsort((s, F.fi))
    vs, fs = s[o], F.fi[o]
    dup = (fs[1:] == fs[:-1]) & (vs[1:] == vs[:-1])
    return int(dup.sum())


def check_sub(feed, item, score, F):
    """Проверка файла предсказаний: строки, ленты, NaN, дубли ключей, ничьи внутри ленты."""
    k = keyof(feed, item)
    return {"rows": int(len(k)), "feeds": int(len(np.unique(feed))), "nan_or_inf": int((~np.isfinite(score)).sum()),
            "dup_keys": int(len(k) - len(np.unique(k))), "sorted_by_key": bool(np.all(k[1:] > k[:-1])),
            "tied_rows_in_feed": ties_rows(np.asarray(score), F)}


def sample_keys_equal(key):
    """Совпадает ли набор ключей с sample_submission (если AVITO_DATA задан и файл найден), иначе None."""
    cands = [DATA / "sample_submission.parquet"] + sorted(DATA.glob("*/sample_submission.parquet")) if DATA.is_dir() else []
    for p in cands:
        if p.is_file():
            t = pq.read_table(p, columns=["feed_id", "item_id"])
            ks = np.sort(keyof(t.column("feed_id").to_numpy(), t.column("item_id").to_numpy()))
            return bool(np.array_equal(ks, np.sort(key)))
    return None


def write_sub_polars(path, feed, item, score32, row_groups=None):
    """Формат сборщиков конвейера B: polars write_parquet с настройками по умолчанию, колонки int32/int32/float32.
    row_groups — число равных кусков (последний короче) или размеры групп исходного файла.
    Байты файла зависят от версии polars (поле created_by) и разбиения на группы строк; значения — нет.
    Проверено: polars 2.1.0 + 20 групп -> байты Efresh_S989 631008fb; polars 1.40.1 + 24 группы -> байты a800449e / 4eeee709."""
    import polars as pl
    out = pl.DataFrame({"feed_id": np.asarray(feed, np.int32), "item_id": np.asarray(item, np.int32),
                        "score": np.asarray(score32, np.float32)})
    if isinstance(row_groups, int) and row_groups:
        step = -(-out.height // row_groups)
        row_groups = [min(step, out.height - start) for start in range(0, out.height, step)]
    if row_groups:
        if sum(row_groups) != out.height or min(row_groups) <= 0:
            raise ValueError("Размеры групп не соответствуют числу строк")
        start = 0
        chunks = []
        for size in row_groups:
            chunks.append(out.slice(start, size))
            start += size
        out = pl.concat(chunks, rechunk=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    out.write_parquet(tmp)
    os.replace(tmp, path)
    return write_sha_file(path)
