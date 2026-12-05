"""usage (on the box): python fetch_zip_stream.py URL DEST [THREADS]
Extracts competition.zip straight from HTTP range requests, without storing the archive (boxes with small disks).
Members 'competition/<split>/...' go to DEST/<split>/...; existing files of the right size are skipped (rerun = resume).
Progress every 30 s. Stored members (parquet) run in parallel threads; deflated ones (embeddings) stream sequentially in their own thread."""
import io
import os
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

CH = 16 * 2 ** 20


class HTTPRange(io.RawIOBase):
    """seekable read-only file over HTTP Range; reads ahead CH bytes per request"""

    def __init__(self, url, size=None):
        self.url, self.pos, self.buf, self.bpos = url, 0, b"", -1
        self.size = size or int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else (self.pos + o if w == 1 else self.size + o)
        return self.pos

    def _fetch(self, start, n):
        for k in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + n - 1}"})
                return urllib.request.urlopen(req, timeout=120).read()
            except Exception as e:  # noqa: BLE001
                print(f"  retry {k + 1}: {e}", flush=True)
                time.sleep(5 * (k + 1))
        raise RuntimeError("download failed")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.bpos <= self.pos and self.pos + n <= self.bpos + len(self.buf)):
            self.bpos = self.pos
            self.buf = self._fetch(self.pos, max(n, CH) if self.pos + max(n, CH) <= self.size else self.size - self.pos)
        off = self.pos - self.bpos
        b = self.buf[off:off + n]
        self.pos += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


if __name__ == "__main__":
    URL, DEST = sys.argv[1], sys.argv[2]
    THREADS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    SKIP = os.environ.get("FZS_SKIP", "")  # skip members whose name contains this (fetched elsewhere)
    done_bytes = [0]
    lock = threading.Lock()
    size = HTTPRange(URL).size
    infos = [i for i in zipfile.ZipFile(HTTPRange(URL, size)).infolist() if not i.is_dir() and not (SKIP and SKIP in i.filename)]
    total = sum(i.file_size for i in infos)


    def extract(info):
        rel = info.filename.split("/", 1)[1] if info.filename.startswith("competition/") else info.filename
        out = os.path.join(DEST, rel)
        if os.path.exists(out) and os.path.getsize(out) == info.file_size:
            with lock:
                done_bytes[0] += info.file_size
            return
        os.makedirs(os.path.dirname(out), exist_ok=True)
        z = zipfile.ZipFile(HTTPRange(URL, size))
        with z.open(info) as src, open(out + ".part", "wb") as dst:
            while True:
                b = src.read(CH)
                if not b:
                    break
                dst.write(b)
                with lock:
                    done_bytes[0] += len(b)
        os.replace(out + ".part", out)


    t0 = time.time()
    stop = threading.Event()


    def progress():
        while not stop.wait(30):
            el = time.time() - t0
            print(f"[{el:5.0f}s] {done_bytes[0] / 1e9:.2f} / {total / 1e9:.2f} GB, {done_bytes[0] / el / 2 ** 20:.1f} MB/s", flush=True)


    threading.Thread(target=progress, daemon=True).start()
    big = sorted([i for i in infos if i.compress_type != 0], key=lambda i: -i.file_size)
    small = [i for i in infos if i.compress_type == 0]
    with ThreadPoolExecutor(THREADS) as ex:
        futs = [ex.submit(extract, i) for i in big + small]   # deflated (embeddings) first: each streams sequentially in its own thread
        for f in futs:
            f.result()
    stop.set()
    print(f"done: {len(infos)} files, {total / 1e9:.2f} GB in {time.time() - t0:.0f}s -> {DEST}", flush=True)
