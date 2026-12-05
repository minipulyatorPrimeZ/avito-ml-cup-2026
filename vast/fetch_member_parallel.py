"""usage (on the box): python fetch_member_parallel.py URL MEMBER DEST_FILE [CONNECTIONS]
One deflated member of a remote zip (e.g. competition/train/item_embeddings/data.memmap): its compressed bytes are fetched with many
parallel HTTP ranges into DEST_FILE.deflate, then inflated (raw deflate) into DEST_FILE. For hosts where one connection is slow."""
import os
import struct
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_zip_stream import HTTPRange  # noqa: E402  (module code runs only under __main__ guard below)

URL, MEMBER, DEST = sys.argv[1], sys.argv[2], sys.argv[3]
NC = int(sys.argv[4]) if len(sys.argv) > 4 else 32
src = HTTPRange(URL)
info = zipfile.ZipFile(src).getinfo(MEMBER)
hdr = src._fetch(info.header_offset, 30)
nlen, xlen = struct.unpack("<HH", hdr[26:30])
start = info.header_offset + 30 + nlen + xlen
size = info.compress_size
part = 64 * 2 ** 20
chunks = [(o, min(part, size - o)) for o in range(0, size, part)]
os.makedirs("/workspace/dl", exist_ok=True)
tmp = os.path.join("/workspace/dl", os.path.basename(DEST) + ".deflate")
with open(tmp, "ab") as f:
    f.truncate(size)
done = [0]
lock = threading.Lock()


def get(c):
    o, n = c
    b = src._fetch(start + o, n)
    assert len(b) == n
    with open(tmp, "r+b") as f:
        f.seek(o)
        f.write(b)
    with lock:
        done[0] += n


t0 = time.time()
stop = threading.Event()


def prog():
    while not stop.wait(30):
        print(f"[{time.time() - t0:5.0f}s] {done[0] / 1e9:.2f} / {size / 1e9:.2f} GB compressed, {done[0] / (time.time() - t0) / 2 ** 20:.1f} MB/s", flush=True)


threading.Thread(target=prog, daemon=True).start()
with ThreadPoolExecutor(NC) as ex:
    list(ex.map(get, chunks))
stop.set()
print(f"downloaded {size / 1e9:.2f} GB in {time.time() - t0:.0f}s; inflating", flush=True)
d = zlib.decompressobj(-15)
crc = 0
with open(tmp, "rb") as fi, open(DEST + ".part", "wb") as fo:
    while True:
        b = fi.read(64 * 2 ** 20)
        if not b:
            break
        x = d.decompress(b)
        crc = zlib.crc32(x, crc)
        fo.write(x)
    x = d.flush()
    crc = zlib.crc32(x, crc)
    fo.write(x)
assert os.path.getsize(DEST + ".part") == info.file_size, "size mismatch"
assert crc == info.CRC, "CRC mismatch"
os.replace(DEST + ".part", DEST)
os.remove(tmp)
print(f"ok: {DEST} {info.file_size} bytes, CRC matches, {time.time() - t0:.0f}s", flush=True)
