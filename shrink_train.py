# Уменьшает любую часть датасета (train / val / test): берёт N parquet-файлов
# и вырезает из data.memmap только нужные им эмбеддинги. С --zip сразу пакует результат в архив.
# pip install pyarrow numpy
# python shrink_train.py --src competition\train --dst train_small --parts 20 --zip
# python shrink_train.py --src competition\val   --dst val_small   --parts 0  --zip   (0 = все файлы)
import argparse, json, os, glob, zipfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

EMB_COLS = ["item_id__embedding_idx", "history__item_id__embedding_idx"]

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="папка части датасета (с impressions/ и item_embeddings/)")
ap.add_argument("--dst", required=True, help="куда сохранить уменьшенную копию")
ap.add_argument("--parts", type=int, default=3, help="сколько parquet-файлов взять, 0 = все")
ap.add_argument("--zip", action="store_true", help="упаковать результат в <dst>.zip")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.src, "impressions", "part-*.parquet")))
if args.parts > 0:
    files = files[: args.parts]
assert files, f"не найдено part-*.parquet в {os.path.join(args.src, 'impressions')}"
print(f"файлов: {len(files)}")

# 1. Собираем все индексы эмбеддингов, которые встречаются в выбранных файлах
used = []
for f in files:
    t = pq.read_table(f, columns=EMB_COLS)
    for c in EMB_COLS:
        used.append(t.column(c).combine_chunks().flatten().to_numpy())
used = np.unique(np.concatenate(used))
used = used[used >= 0]  # -1 = нет эмбеддинга
print("нужно строк эмбеддингов:", len(used))

# 2. Вырезаем эти строки из большой таблицы (читается только нужное, не всё в RAM)
meta = json.load(open(os.path.join(args.src, "item_embeddings", "data.meta")))
big = np.memmap(os.path.join(args.src, "item_embeddings", "data.memmap"),
                dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]), order=meta.get("order", "C"))
os.makedirs(os.path.join(args.dst, "item_embeddings"), exist_ok=True)
small = np.ascontiguousarray(big[used])  # used отсортирован -> чтение почти последовательное
small.tofile(os.path.join(args.dst, "item_embeddings", "data.memmap"))
json.dump({"dtype": meta["dtype"], "shape": list(small.shape), "order": "C"},
          open(os.path.join(args.dst, "item_embeddings", "data.meta"), "w"))

# 3. Переписываем индексы в parquet: старый индекс -> номер строки в новой таблице
def remap(col):
    arr = col.combine_chunks()
    offs = arr.offsets.to_numpy()
    offs = (offs - offs[0]).astype(np.int32)
    vals = arr.flatten().to_numpy()
    new = np.full_like(vals, -1)
    m = vals >= 0
    new[m] = np.searchsorted(used, vals[m]).astype(vals.dtype)
    return pa.ListArray.from_arrays(pa.array(offs), pa.array(new, type=pa.int32()))

os.makedirs(os.path.join(args.dst, "impressions"), exist_ok=True)
for f in files:
    t = pq.read_table(f)
    for c in EMB_COLS:
        t = t.set_column(t.schema.get_field_index(c), c, remap(t.column(c)))
    pq.write_table(t, os.path.join(args.dst, "impressions", os.path.basename(f)), compression="zstd")

# 4. Проверка: эмбеддинг из новой таблицы совпадает со старым
t_old = pq.read_table(files[0], columns=["item_id__embedding_idx"])
t_new = pq.read_table(os.path.join(args.dst, "impressions", os.path.basename(files[0])),
                      columns=["item_id__embedding_idx"])
o = t_old.column(0).combine_chunks().flatten().to_numpy()[:1000]
n = t_new.column(0).combine_chunks().flatten().to_numpy()[:1000]
ok = (o >= 0)
assert np.array_equal(big[o[ok]], small[n[ok]]), "ошибка переиндексации"
print(f"готово: {small.nbytes / 1e6:.1f} МБ эмбеддингов вместо {big.nbytes / 1e9:.2f} ГБ, проверка пройдена")

total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(args.dst) for f in fs)
print(f"размер папки {args.dst}: {total / 1e6:.0f} МБ")

if args.zip:
    zpath = args.dst.rstrip("\\/") + ".zip"
    # parquet уже сжат zstd, поэтому без повторного сжатия (ZIP_STORED) — так быстрее
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for r, _, fs in os.walk(args.dst):
            for f in fs:
                p = os.path.join(r, f)
                z.write(p, os.path.relpath(p, os.path.dirname(os.path.abspath(args.dst))))
    zs = os.path.getsize(zpath) / 1e6
    print(f"архив: {zpath}, {zs:.0f} МБ" + ("  <-- больше 500 МБ, уменьши --parts" if zs > 500 else ""))
