from pathlib import Path
import json
import numpy as np

def open_embeddings(split_dir: Path) -> np.memmap:
    meta = json.loads((split_dir / "item_embeddings" / "data.meta").read_text())
    return np.memmap(split_dir / "item_embeddings" / "data.memmap", dtype=meta["dtype"], mode="r",
                     shape=tuple(meta["shape"]), order=meta["order"])


def part_files(split_dir: Path, n_files: int | None = None) -> list[Path]:
    files = sorted((split_dir / "impressions").glob("part-*.parquet"))
    if n_files and n_files < len(files):
        idx = np.linspace(0, len(files) - 1, n_files).round().astype(int)
        files = [files[i] for i in sorted(set(idx))]
    return files

