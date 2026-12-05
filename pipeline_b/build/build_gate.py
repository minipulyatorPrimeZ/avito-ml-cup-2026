#!/usr/bin/env python3
"""Конвейер B: маршрут холодных лент для test (без меток, причинный по времени).

Строка «свежая холодная», если товар холодный (cold: ни разу не был кандидатом в train, cand_tr == 0)
и не встречался ни в одной ленте val/test строго более раннего дня (день — дата по МСК).
Лента маршрутизируется («fresh50»), если доля свежих холодных строк >= 0.5. Для справки считается и старый
маршрут «cold50» (доля холодных строк >= 0.5, им собран E_S989 d14143c4).
Входы: base_test.parquet / base_val.parquet банка конвейера B (ключи, cold, cold_frac, day).
  python pipeline_b/build/build_gate.py --out runs/gate_b"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import ART_B, RUNS, Feeds, keyof, log  # noqa: E402

THR = 0.5


def fresh_gate(base_test, base_val):
    """-> dict: feed/item (порядок base_test = по (feed_id, item_id)), F, routed_fresh50 / routed_cold50 по лентам."""
    import polars as pl
    bv = pl.read_parquet(base_val, columns=["item_id", "day"])
    bt = pl.read_parquet(base_test, columns=["feed_id", "item_id", "cold", "cold_frac", "day"])
    feed = bt["feed_id"].to_numpy().astype(np.int32)
    item = bt["item_id"].to_numpy().astype(np.int32)
    key = keyof(feed, item)
    assert np.all(key[1:] > key[:-1]), "base_test не отсортирован по (feed_id, item_id)"
    F = Feeds(feed)
    first = pl.concat([bv, bt.select("item_id", "day")]).group_by("item_id").agg(pl.col("day").min().alias("fd"))
    j = bt.join(first, on="item_id", how="left", maintain_order="left")
    seen = (j["fd"] < j["day"]).to_numpy()
    fresh = (bt["cold"].to_numpy() & ~seen).astype(float)
    fresh_frac = np.add.reduceat(fresh, F.st) / F.ct
    cold_frac = bt["cold_frac"].to_numpy()[F.st]
    day = bt["day"].to_numpy().astype("datetime64[D]")[F.st]
    return {"feed": feed, "item": item, "key": key, "F": F, "fresh_frac": fresh_frac, "cold_frac": cold_frac,
            "routed_fresh50": fresh_frac >= THR, "routed_cold50": cold_frac >= THR, "day": day}


def summary(g):
    pub = np.isin(g["day"], np.array(["2026-09-26", "2026-09-27"], dtype="datetime64[D]"))   # Public = 26–27.09, как в сборщике B
    hf, ha = g["routed_fresh50"], g["routed_cold50"]
    return {"feeds": int(len(hf)), "rows": int(len(g["feed"])), "routed_fresh50": int(hf.sum()), "routed_cold50": int(ha.sum()),
            "routed_fresh50_share_public": float(hf[pub].mean()), "routed_cold50_share_public": float(ha[pub].mean()),
            "fresh_subset_of_cold50": bool((~hf | ha).all())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-test", type=Path, default=ART_B / "inputs" / "base_test.parquet")
    ap.add_argument("--base-val", type=Path, default=ART_B / "inputs" / "base_val.parquet")
    ap.add_argument("--out", type=Path, default=RUNS / "gate_b")
    a = ap.parse_args()
    import polars as pl
    g = fresh_gate(a.base_test, a.base_val)
    s = summary(g)
    a.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"feed_id": g["F"].feeds.astype(np.int32), "n": g["F"].ct.astype(np.int32), "cold_frac": g["cold_frac"],
                  "fresh_cold_frac": g["fresh_frac"], "routed_cold50": g["routed_cold50"],
                  "routed_fresh50": g["routed_fresh50"]}).write_parquet(a.out / "gate_test.parquet")
    (a.out / "gate.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    log(f"{a.out}: {s}")


if __name__ == "__main__":
    main()
