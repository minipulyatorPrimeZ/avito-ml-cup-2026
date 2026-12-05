#!/usr/bin/env python3
"""Проверка: итоговые файлы пересобираются из предиктов членов, sha256 сверяются с pipeline_b/manifest.json.

Шаги (каждый — отдельный процесс):
  1. pipeline_b/build/build_efresh.py  -> efresh_s989 (631008fb) и, справочно, e_s989 (d14143c4);
  2. final/build_final.py               -> eq_kd7 (c0747649), mix_ab_w50 (a800449e), mix_ab_w70 (4eeee709).
Для каждого файла сверяются два хеша:
  - sha256 файла — байты parquet; они зависят от библиотеки-писателя (manifest: writer);
  - content_sha256 — значения (feed_id, item_id, score float32 по возрастанию ключа), от писателя не зависят.
Итог по файлу: OK — совпал sha256 файла; OK_VALUES — значения совпали побитно, байты другие, потому что писатель другой
(например, polars 1.40.1 вместо 2.1.0); FAIL — разошлись значения или байты при том же писателе.
Код выхода 0 — нет FAIL (с --strict: всё OK).

  python final/check_rebuild.py
  python final/check_rebuild.py --python-b <python с polars 2.1.0> --python-final <python с polars 1.40.1> --strict
Входы берутся из artifacts_outside_git, если он рядом с кодом. AVITO_ART_B и AVITO_RUNS
переопределяют папки. Вне пакета действуют корни artifacts_b и runs. Выход — AVITO_TMP (tmp)/check_rebuild_b."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline_b" / "build"))
from b_common import ART_B, RUNS, current_writers, file_content_sha256, read_sub, sha256, writer_of  # noqa: E402

MANIFEST = ROOT / "pipeline_b" / "manifest.json"
BUNDLED = ROOT / "artifacts_outside_git"
ARTIFACT_ROOTS = {
    "AVITO_ART_B": Path(os.environ.get("AVITO_ART_B", BUNDLED / "artifacts_b" if BUNDLED.is_dir() else ART_B)),
    "AVITO_RUNS": Path(os.environ.get("AVITO_RUNS", BUNDLED / "runs" if BUNDLED.is_dir() else RUNS)),
}


def verify_inputs(entries):
    for entry in entries:
        path = ARTIFACT_ROOTS[entry["env"]] / entry["path"]
        if not path.is_file():
            raise SystemExit(f"нет входа {path}")
        actual = sha256(path)
        if actual != entry["sha256"]:
            raise SystemExit(f"SHA-256 входа {path}: {actual}, ожидался {entry['sha256']}")
    return len(entries)


def run(py, script, args):
    cmd = [py, "-B"] + (["-I"] if sys.flags.isolated else []) + [str(script)] + [str(x) for x in args]
    print(">", " ".join(cmd[2:] if len(cmd) > 2 else cmd), flush=True)
    t = time.time()
    env = dict(os.environ)
    env.update({key: str(path.resolve()) for key, path in ARTIFACT_ROOTS.items()})
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"шаг упал (код {r.returncode}): {script.name}")
    return round(time.time() - t, 1)


def compare(o, out):
    p = out / o["path"]
    if not p.is_file():
        return {"name": o["name"], "verdict": "FAIL", "why": f"нет файла {o['path']}"}
    h, ch, wr = sha256(p), file_content_sha256(p), writer_of(p)
    r = {"name": o["name"], "path": o["path"], "sha256": h, "content_sha256": ch, "writer": wr,
         "sha256_expected": o["sha256"], "content_sha256_expected": o["content_sha256"], "writer_expected": o["writer"]}
    if h == o["sha256"]:
        r["verdict"] = "OK"
    elif ch == o["content_sha256"] and wr != o["writer"]:
        r["verdict"] = "OK_VALUES"
        r["why"] = f"значения совпали побитно; байты другие: писатель «{wr}» вместо «{o['writer']}»"
    else:
        r["verdict"] = "FAIL"
        r["why"] = "разошлись значения" if ch != o["content_sha256"] else "тот же писатель, но другие байты"
        ref = ARTIFACT_ROOTS["AVITO_ART_B"] / "reference" / o["reference"] if o.get("reference") else None
        if ref is not None and ref.is_file() and ch != o["content_sha256"]:
            import numpy as np
            a, b = read_sub(ref), read_sub(p)
            if np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]):
                d = a[2].astype(np.float64) - b[2].astype(np.float64)
                r["rows_differ"], r["max_abs_diff"] = int((d != 0).sum()), float(np.abs(d).max())
            else:
                r["rows_differ"] = "ключи/порядок строк разные"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("AVITO_TMP", "tmp")) / "check_rebuild_b")
    ap.add_argument("--python-b", default=sys.executable, help="python для шага 1 (байты 631008fb — polars 2.1.0)")
    ap.add_argument("--python-final", default=sys.executable, help="python для шага 2 (байты a800449e / 4eeee709 — polars 1.40.1)")
    ap.add_argument("--strict", action="store_true", help="требовать совпадения sha256 файлов, а не только значений")
    ap.add_argument("--skip-build", action="store_true", help="только сверить уже собранное в --out")
    a = ap.parse_args()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rep = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "env_check": current_writers(), "steps": {}}
    if not a.skip_build:
        rep["verified_inputs"] = verify_inputs(man["inputs"])
        rep["steps"]["build_efresh_s"] = run(a.python_b, ROOT / "pipeline_b" / "build" / "build_efresh.py",
                                             ["--out", out / "efresh_s989", "--e-abs-out", out / "e_s989"])
        rep["steps"]["build_final_s"] = run(a.python_final, ROOT / "final" / "build_final.py",
                                            ["--efresh", out / "efresh_s989" / "submission.parquet", "--out", out / "final_ab"])
    res = [compare(o, out) for o in man["outputs"]]
    rep["results"] = res
    print()
    for r in res:
        print(f"{r['verdict']:9s} {r['name']:12s} sha256 {r.get('sha256', '-')[:8]} (ожид. {r.get('sha256_expected', '-')[:8]})"
              f"  content {r.get('content_sha256', '-')[:8]} (ожид. {r.get('content_sha256_expected', '-')[:8]})"
              + (f"  — {r['why']}" if r.get("why") else ""))
    bad = [r for r in res if r["verdict"] == "FAIL" or (a.strict and r["verdict"] != "OK")]
    rep["verdict"] = "FAIL" if bad else ("PASS" if all(r["verdict"] == "OK" for r in res) else "PASS_VALUES")
    (out / "check_rebuild.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nИТОГ: {rep['verdict']}  ({out / 'check_rebuild.json'})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
