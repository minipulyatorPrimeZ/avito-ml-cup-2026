"""Repair heredoc corruption in record files: backslash escapes collapsed into control chars inside Windows paths.
Usage: python fix_ctrl_paths.py [--apply] file1 file2 ..."""
import re
import sys

apply = "--apply" in sys.argv
files = [a for a in sys.argv[1:] if a != "--apply"]
# map control char -> the escape letter it came from
CTRL = {b"\x07": b"a", b"\x08": b"b", b"\x0b": b"v", b"\x0c": b"f", b"\t": b"t"}
for fn in files:
    b = open(fn, "rb").read()
    orig = b
    # 1) 'D:' + BEL + 'vitoTech' -> 'D:\avitoTech'
    b = b.replace(b"D:\x07vitoTech", b"D:\\avitoTech")
    b = b.replace(b"avitoTech\tmp", b"avitoTech\\tmp")
    b = b.replace(b"\\tmp\r\nn", b"\\tmp\\nn").replace(b"\\tmp\nn", b"\\tmp\\nn")
    b = b.replace(b"Git\x08in\x08ash", b"Git\\bin\\bash")
    # 2) inside a path that starts with D:\avitoTech, any control char right after a path separator position
    #    (i.e. where '\x' collapsed) -> backslash + letter.  Walk path-like spans: from 'D:\avitoTech' until a space/backtick/quote/')' or CR/LF.
    out = bytearray()
    i = 0
    n_fix = 0
    while True:
        j = b.find(b"D:\\avitoTech", i)
        if j < 0:
            out += b[i:]
            break
        out += b[i:j]
        k = j
        while k < len(b) and b[k:k + 1] not in (b" ", b"`", b"'", b'"', b")", b",", b";", b"*") and not (b[k:k + 1] in (b"\r", b"\n") and not (b[k:k + 2] == b"\r\n" and b[k + 2:k + 3] == b"n" and b[k - 3:k] == b"tmp")):
            k += 1
        seg = b[j:k]
        # special: '\tmp' + CRLF + 'n...' : '\n' collapsed and then CRLF-converted
        new = seg.replace(b"\r\nn", b"\\nn")
        for c, l in CTRL.items():
            new = new.replace(c, b"\\" + l)
        if new != seg:
            n_fix += 1
            print(fn, repr(seg[:80]), "->", new[:80].decode("utf-8", "replace"))
        out += new
        i = k
    b = bytes(out)
    left = [m.start() for m in re.finditer(rb"[\x07\x08\x0b\x0c]", b)]
    print(f"{fn}: fixed spans {n_fix}; leftover control chars {len(left)}", [b[max(0, x - 30):x + 30] for x in left[:5]])
    if apply and b != orig:
        open(fn + ".tmp", "wb").write(b)
        import os
        os.replace(fn + ".tmp", fn)
        print(fn, "written")
