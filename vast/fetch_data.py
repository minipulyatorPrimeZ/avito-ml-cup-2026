"""usage (on the box): python fetch_data.py URL [URL ...]
Downloads the competition data straight to the box (resumable, progress every 30 s), unpacks zip / tar archives, finds the folder
that holds train/ val/ test/ (each with impressions/ and item_embeddings/) and moves those three into /workspace/competition.
Yandex Disk public links are resolved through the public API. Check afterwards: bash upload.sh verify (from home) or
python hash_manifest.py /workspace/competition | diff manifest_hash.txt -"""
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile

DL = "/workspace/dl"
DST = "/workspace/competition"
os.makedirs(DL, exist_ok=True)


def resolve(url):
    if "disk.yandex" in url or "yadi.sk" in url:
        api = "https://cloud-api.yandex.net/v1/disk/public/resources/download?public_key=" + urllib.parse.quote(url, safe="")
        return json.load(urllib.request.urlopen(api, timeout=60))["href"]
    return url


def download(url, path):
    done = os.path.getsize(path) if os.path.exists(path) else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab" if done else "wb") as f:
        total = r.headers.get("Content-Length")
        total = int(total) + done if total else None
        t0, last, got = time.time(), 0.0, done
        while True:
            b = r.read(8 * 2 ** 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if time.time() - last > 30:
                last = time.time()
                sp = (got - done) / max(last - t0, 1e-9) / 2 ** 20
                print(f"  {got / 1e9:.2f} GB" + (f" / {total / 1e9:.2f} GB" if total else "") + f", {sp:.1f} MB/s", flush=True)
    print(f"downloaded {path}: {os.path.getsize(path) / 1e9:.2f} GB", flush=True)


def unpack(path):
    out = path + "_x"
    if zipfile.is_zipfile(path):
        zipfile.ZipFile(path).extractall(out)
    elif tarfile.is_tarfile(path):
        tarfile.open(path).extractall(out)
    else:
        return None
    print(f"unpacked {path} -> {out}", flush=True)
    return out


for i, u in enumerate(sys.argv[1:]):
    name = os.path.basename(urllib.parse.urlparse(u).path) or f"part{i}"
    p = os.path.join(DL, name if "." in name else f"data{i}.bin")
    download(resolve(u), p)
    unpack(p)

# find a folder that contains train/, val/, test/ with impressions/ inside and move them into place
for root, dirs, _ in os.walk(DL):
    if all(os.path.isdir(os.path.join(root, s, "impressions")) for s in ("train", "val", "test")):
        os.makedirs(DST, exist_ok=True)
        for s in ("train", "val", "test"):
            if os.path.exists(os.path.join(DST, s)):
                print(f"{DST}/{s} exists — left as is", flush=True)
                continue
            shutil.move(os.path.join(root, s), os.path.join(DST, s))
        print(f"moved train/ val/ test/ from {root} to {DST}", flush=True)
        break
else:
    print("no folder with train/ val/ test/ found under", DL, "— look at the layout by hand", flush=True)
