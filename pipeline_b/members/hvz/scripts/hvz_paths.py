"""Конвейер B · вспомогательные функции подготовки рабочей папки hivaze (вместо ячеек ноутбука/воркера).

Функции find_competition_root, check_competition, make_paths_toml перенесены дословно из
fedos/packages/g147_colab_hivaze/dev/nb_helpers.py (там же было журналирование Colab — оно не перенесено).

    python hvz_paths.py check --data $AVITO_DATA
    python hvz_paths.py paths --hivaze $AVITO_HIVAZE --work $AVITO_WORK --out $AVITO_WORK/fedos/paths.toml

Второй вызов пишет копию их configs/paths.toml, в которой артефакты лежат под --work, а рецепты и ансамбли
берутся из клона (или overlay-клона) hivaze; путь к файлу затем передаётся процессам hivaze через AVITO_PATHS.
"""
import argparse
import json
import re
from pathlib import Path

SPLITS = ("train", "val", "test")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def gb(n_bytes):
    return n_bytes / 1e9


def find_competition_root(folder):
    """Папка, в которой лежат train/impressions, val/impressions, test/impressions (на любой глубине ≤ 3)."""
    folder = Path(folder)
    candidates = [folder] + [p for p in folder.glob("*") if p.is_dir()] + [p for p in folder.glob("*/*") if p.is_dir()]
    for c in candidates:
        if all((c / s / "impressions").is_dir() for s in SPLITS):
            return c
    return None


def check_competition(root):
    """Проверка раскладки: parquet-части и таблица векторов каждого сплита; возвращает сводку или текст ошибки."""
    root = Path(root)
    summary, problems = {}, []
    for s in SPLITS:
        parts = sorted((root / s / "impressions").glob("*.parquet"))
        emb = root / s / "item_embeddings"
        meta = read_json(emb / "data.meta")
        memmap = emb / "data.memmap"
        if not parts:
            problems.append(f"{s}: нет parquet в impressions/")
        if not meta or not memmap.exists():
            problems.append(f"{s}: нет item_embeddings/data.memmap или data.meta")
        else:
            rows, dim = meta["shape"]
            if memmap.stat().st_size != rows * dim:
                problems.append(f"{s}: размер data.memmap {memmap.stat().st_size} != {rows}x{dim}")
        summary[s] = {"parquet_parts": len(parts), "parquet_gb": round(gb(sum(p.stat().st_size for p in parts)), 2),
                      "embeddings": meta["shape"] if meta else None}
    return summary, problems


def make_paths_toml(source_text, work_root, repo):
    """Копия configs/paths.toml проекта hivaze для AVITO_PATHS: артефакты под work_root, рецепты из клона."""
    text, n_root = re.subn(r'(?m)^root\s*=\s*".*?"', f'root = "{work_root}"', source_text)
    text, n_rec = re.subn(r'(?m)^recipes\s*=\s*"configs/recipes"', f'recipes = "{repo}/configs/recipes"', text)
    text, n_ens = re.subn(r'(?m)^ensembles\s*=\s*"configs/ensembles"', f'ensembles = "{repo}/configs/ensembles"', text)
    if (n_root, n_rec, n_ens) != (1, 1, 1):
        raise ValueError(f"paths.toml не того вида: root {n_root}, recipes {n_rec}, ensembles {n_ens}")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("check", "paths"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--hivaze", type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.step == "check":
        root = find_competition_root(a.data)
        if root is None:
            raise SystemExit(f"в {a.data} нет train/val/test с impressions/")
        summary, problems = check_competition(root)
        print(json.dumps({"root": str(root), "summary": summary, "problems": problems}, ensure_ascii=False, indent=1))
        raise SystemExit(1 if problems else 0)
    text = make_paths_toml((a.hivaze / "configs" / "paths.toml").read_text(encoding="utf-8"),
                           a.work.resolve().as_posix(), a.hivaze.resolve().as_posix())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(a.out)


if __name__ == "__main__":
    main()
