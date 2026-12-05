"""usage: python hash_manifest.py ROOT > out.txt — for every file under ROOT/{train,val,test}: size and sha256 of the first and last 16 MB.
Same script at home and on the box -> diff the two outputs to confirm the downloaded competition data equals the home copy."""
import hashlib
import os
import sys

root = sys.argv[1]
CH = 16 * 2 ** 20
out = []
for part in ("train", "val", "test"):
    for dp, _, fs in os.walk(os.path.join(root, part)):
        for f in fs:
            p = os.path.join(dp, f)
            n = os.path.getsize(p)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                h.update(fh.read(CH))
                if n > 2 * CH:
                    fh.seek(n - CH)
                    h.update(fh.read(CH))
            out.append(f"{os.path.relpath(p, root).replace(os.sep, '/')} {n} {h.hexdigest()[:16]}")
print("\n".join(sorted(out)))
