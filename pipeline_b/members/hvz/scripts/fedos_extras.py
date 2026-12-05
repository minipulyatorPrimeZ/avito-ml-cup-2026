"""fedos: the 31 fine-tune extras that need no trajectory encoder (val and test).

``avito_ranker.features.finetune_extras.build_finetune_extras`` without its
``encoder_columns`` (the 11 ``pre_*`` inputs read stored encoder scores, which
this run does not train). Every other family is computed by the package's own
functions, in the same way, and saved into ``data.feature_cache``.
"""
from __future__ import annotations

import argparse
import time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()

    from avito_ranker.threads import limit_threads

    limit_threads(args.threads, openblas_threads=1)   # as scripts/02_build_features.py: before numpy/polars load

    from avito_ranker.features import covisitation, feed_context, item_counts
    from avito_ranker.features import finetune_extras as fx
    from avito_ranker.features.names import FINETUNE_EXTRAS
    from avito_ranker.features.store import save_inputs, set_threads
    from avito_ranker.paths import path

    set_threads(args.threads)
    extras = tuple(name for name in FINETUNE_EXTRAS if not name.startswith("pre_"))
    assert len(extras) == 31, len(extras)
    started = time.time()
    tables = item_counts.load_count_tables()
    covis = covisitation.build_eval(tuple(args.splits))
    for split in args.splits:
        base = feed_context.base_similarity(split)
        columns = {"centrality": base["centrality"]}
        columns.update(fx.count_columns(split, tables))
        columns.update(fx.covisitation_columns(split, covis[split]))
        columns.update(fx.history_matches(split))
        columns.update(feed_context.build_neighbours(split, base))
        missing = [name for name in extras if name not in columns]
        if missing:
            raise KeyError(f"{split}: extras not built: {missing}")
        names = save_inputs(path("data.feature_cache"), split, {name: columns[name] for name in extras})
        print(f"[{time.time() - started:6.0f} s] {split}: {len(names)} extras in place", flush=True)


if __name__ == "__main__":
    main()
