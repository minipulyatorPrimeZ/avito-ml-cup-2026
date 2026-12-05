"""Disk-backed, strictly past corpus history counts with target-user exclusion."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from zipfile import BadZipFile

import numpy as np


SECONDS_PER_DAY = 86400
COUNT_NAMES = ("n", "e1", "e2", "e3", "e4", "eo")
CORPUS_FEATURE_NAMES = (
    *(f"{kind}_tr_{count}" for kind in ("ch", "ih") for count in COUNT_NAMES),
    "ih_tr_n_rank", "ih_tr_n_z", "ih_tr_eo_rank", "ih_tr_eo_z",
)
FEATURE_NAMES = CORPUS_FEATURE_NAMES
CORPUS_TRANSFORM_VERSION = "asof_unscaled_v4"
DEFAULT_SCALING_MODE = "unscaled"
HISTORY_COLUMNS = ("history__item_id", "history__category_id", "history__event_type")
SOURCE_COLUMNS = ("user_id", "timestamp", *HISTORY_COLUMNS)
CACHE_NAME = "corpus_history_store_v3"
CAUSAL_MODE = "strict_past_lt_day_self_excluded_item_and_cat"
MAX_CAT = CAT_KEY_STRIDE = 1 << 6
ITEM_KEY_STRIDE = 1 << 32
MAX_USER = (1 << 31) - 1  # 31 user bits + 32 item bits fit a signed int64.
DEFAULT_PARTITIONS = 128
_SPILL_BATCH_FEEDS = 2048
_MAX_BATCH_EVENTS = 1_000_000
# 583.6M / 128 is 4.56M input rows per family per bucket before local reductions,
# on average. Six million rows cap the sort even under skew: the 36-byte records,
# two 8-byte keys/indices, gather/reduce scratch and output are < 1 GiB of arrays.
# Allow < 2–3 GiB RSS for the sort with Python/NumPy/Arrow and allocator headroom.
_SORT_ROWS = 6_000_000
_IO_ROWS = 131_072
_BUCKET_TYPES = {"item": np.dtype("<u4"), "own_cat": np.dtype("<i8"), "own_item": np.dtype("<i8")}
_ROW = np.dtype([("key", "<i8"), ("day", "<i4"), ("counts", "<i4", len(COUNT_NAMES))])
_NO_STOP = lambda: None


def _drop_file_cache(stream) -> None:
    """Avoid charging large, already-read build files to Linux memory.current."""
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # Advisory. Some filesystems ignore or reject the hint.


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        _drop_file_cache(stream)
        return digest


def _source_manifest(shards: Sequence[Path]) -> list[dict[str, object]]:
    manifest = []
    for shard in shards:
        stat = shard.stat()
        manifest.append({"path": str(shard.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                         "ctime_ns": stat.st_ctime_ns})
    return manifest


def _write_json(path: Path, values: dict) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        stream.write((json.dumps(values, sort_keys=True) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


@contextmanager
def _build_lock(path: Path, check_stop: Callable[[], None]):
    """Serialize builders for a source. The OS releases the lock on process exit."""
    if os.name == "nt":
        import msvcrt
    else:
        import fcntl

    with path.open("a+b") as stream:
        while True:
            check_stop()
            try:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (11, 13):
                    raise
                time.sleep(0.2)
        yield


def _integer_ids(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.size and array.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integer IDs")
    return array if array.size else array.astype(np.int64)


def _user_ids(values) -> np.ndarray:
    users = _integer_ids(values, "user_id")
    if ((users < 0) | (users > MAX_USER)).any():
        raise ValueError(f"user_id must be in [0, {MAX_USER}] for corpus history")
    return users.astype(np.int64, copy=False)


def _valid_id(ids, limit: int):
    # Works for NumPy IDs and Polars expressions before any narrowing.
    return (ids >= 0) & (ids < limit)


def _contains_sorted(keys: np.ndarray, queries: np.ndarray) -> np.ndarray:
    if not keys.size:
        return np.zeros(queries.shape, dtype=bool)
    indices = np.searchsorted(keys, queries)
    return (indices < keys.size) & (keys[np.minimum(indices, keys.size - 1)] == queries)


def _bucket_ids(keys: np.ndarray, partitions: int) -> np.ndarray:
    # Mix the whole key, including the user bits in packed own keys.
    mixed = keys.astype(np.uint64, copy=True)
    mixed ^= mixed >> 30
    mixed *= np.uint64(0xBF58476D1CE4E5B9)
    mixed ^= mixed >> 27
    mixed *= np.uint64(0x94D049BB133111EB)
    mixed ^= mixed >> 31
    return (mixed % partitions).astype(np.intp)


class _DayCounts:
    def __init__(self, key: np.ndarray, day: np.ndarray, counts: np.ndarray) -> None:
        self.key, self.day, self.counts = key, day, counts

    def summed(self, keys: np.ndarray, days: np.ndarray | None) -> np.ndarray:
        # A contiguous, native-endian key column and like-typed queries keep
        # searchsorted from materializing a full copy of the mapped column.
        comparable = keys.astype(self.key.dtype, copy=False)
        left = np.searchsorted(self.key, comparable, side="left")
        right = np.searchsorted(self.key, comparable, side="right")
        lengths = right - left
        owner = np.repeat(np.arange(keys.size), lengths)
        index = np.arange(owner.size) + np.repeat(left - (np.cumsum(lengths) - lengths), lengths)
        if days is not None:
            keep = self.day[index] < days[owner]
            index, owner = index[keep], owner[keep]
        return np.stack([
            np.bincount(owner, weights=self.counts[index, col], minlength=keys.size)
            for col in range(len(COUNT_NAMES))
        ], axis=1).astype(np.float64, copy=False)


def _bucket_arrays(blob: np.ndarray, rows: int, key_type: np.dtype) -> _DayCounts:
    key_end = rows * key_type.itemsize
    day_end = key_end + 4 * rows
    return _DayCounts(blob[:key_end].view(key_type), blob[key_end:day_end].view("<i4"),
                      blob[day_end:].view("<i4").reshape(rows, len(COUNT_NAMES)))


class _PartitionedCounts:
    def __init__(self, directory: Path, name: str, rows: list[int]) -> None:
        self.directory, self.name, self.rows = directory, name, rows
        self._maps: dict[int, np.memmap] = {}

    @contextmanager
    def mapped(self, part: int):
        blob = self._maps.get(part)
        if blob is None:
            path = self.directory / f"{self.name}-{part:04d}.npy"
            blob = np.load(path, mmap_mode="r", allow_pickle=False)
            if hasattr(mmap, "MADV_DONTNEED"):
                self._maps[part] = blob
        try:
            yield _bucket_arrays(blob, self.rows[part], _BUCKET_TYPES[self.name])
        finally:
            if part in self._maps:
                # Keep virtual mappings to avoid reopening hundreds of files per
                # training batch. Drop the resident pages before the next bucket.
                try:
                    blob._mmap.madvise(mmap.MADV_DONTNEED)
                except OSError:
                    self._maps.pop(part)
                    blob._mmap.close()
            else:
                blob._mmap.close()

    def summed(self, keys: np.ndarray, days: np.ndarray | None) -> np.ndarray:
        counts = np.zeros((keys.size, len(COUNT_NAMES)), dtype=np.float64)
        if not keys.size:
            return counts
        buckets = _bucket_ids(keys, len(self.rows))
        order = np.argsort(buckets, kind="stable")
        ordered = buckets[order]
        cuts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
        for indices in np.split(order, cuts):
            part = buckets[indices[0]]
            if self.rows[part]:
                # Keep only one partition mapping resident. For 256M global and
                # 140M own rows across 128 buckets the average file is 61 MiB and
                # 38 MiB respectively. Only search paths and matching days fault
                # into RSS, and those pages are released before the next bucket.
                with self.mapped(part) as table:
                    counts[indices] = table.summed(keys[indices], None if days is None else days[indices])
        return counts


class CorpusHistoryTable:
    """Train-only counts. Use load_or_build for cache reuse or load on a committed store."""

    def __init__(
        self, feed_days: np.ndarray, feed_counts: np.ndarray, categories: _DayCounts,
        items: _PartitionedCounts, own_cats: _PartitionedCounts, own_items: _PartitionedCounts,
        *, directory: Path, eval_users: np.ndarray, coverage_mode: str, sha256: str,
        single_train_users: np.ndarray, single_train_days: np.ndarray,
    ) -> None:
        self.feed_days, self.feed_counts = feed_days, feed_counts
        self.train_max_utc_day = int(feed_days.max()) if feed_days.size else None
        self.categories, self.items = categories, items
        self.own_cats, self.own_items = own_cats, own_items
        self.directory, self.sha256 = directory, sha256
        self.eval_users, self.eval_user_coverage_mode = eval_users, coverage_mode
        self.single_train_users, self.single_train_days = single_train_users, single_train_days

    @classmethod
    def load(cls, directory: Path, *, check_stop: Callable[[], None] = _NO_STOP) -> CorpusHistoryTable:
        """Open a committed v3 generation, checking payload digests with bounded reads."""
        directory = Path(directory)
        manifest = directory / "manifest.json"
        metadata = json.loads(manifest.read_bytes())
        if metadata["causal_mode"] != CAUSAL_MODE or metadata["format"] != 3:
            raise ValueError("Unsupported corpus history store")
        small = directory / "small.npz"
        if sha256_file(small) != metadata["small_sha256"]:
            raise ValueError("Corpus compact index SHA-256 mismatch")
        buckets = []
        for name in _BUCKET_TYPES:
            rows = []
            for part, expected in enumerate(metadata["partitions"][name]):
                marker = directory / f"{name}-{part:04d}.done"
                check_stop()
                if sha256_file(marker) != expected:
                    raise ValueError(f"Corpus partition marker SHA-256 mismatch: {marker}")
                rows.append(_check_bucket(marker))
            if len(rows) != metadata["n_partitions"]:
                raise ValueError(f"Missing corpus partitions for {name}")
            buckets.append(_PartitionedCounts(directory, name, rows))
        with np.load(small, allow_pickle=False) as data:
            eval_users = data["eval_users"]
            if hashlib.sha256(eval_users.tobytes()).hexdigest() != metadata["eval_user_ids_sha256"]:
                raise ValueError("Corpus eval user coverage SHA-256 mismatch")
            mode = metadata["eval_user_coverage_mode"]
            if mode not in ("all_own_users", "explicit"):
                raise ValueError(f"Unknown corpus eval user coverage mode {mode!r}")
            if mode == "explicit":
                if metadata.get("train_single_day_guard") != 1:
                    raise ValueError("Corpus store missing single-day train user coverage")
                single_users, single_days = data["single_train_users"], data["single_train_days"]
            else:
                single_users, single_days = np.empty(0, np.int64), np.empty(0, np.int32)
            return cls(data["feed_days"], data["feed_counts"],
                       _DayCounts(data["cat_key"], data["cat_day"], data["cat_counts"]), *buckets,
                       directory=directory, eval_users=eval_users, coverage_mode=mode,
                       single_train_users=single_users, single_train_days=single_days,
                       sha256=sha256_file(manifest))

    @classmethod
    def load_or_build(
        cls, train_shards: Sequence[Path], cache_dir: Path, *,
        eval_user_ids: Sequence[int] | np.ndarray | None = None, partitions: int | None = None,
        require_cache_hit: bool = False,
        check_stop: Callable[[], None] = _NO_STOP,
    ) -> CorpusHistoryTable:
        """Build from train shards. None retains all own users; a list restricts eval coverage."""
        shards = sorted(Path(shard).resolve() for shard in train_shards)
        if not shards or len(set(shards)) != len(shards):
            raise ValueError("Corpus history requires a nonempty list of distinct train shards")
        n_parts = (DEFAULT_PARTITIONS if len(shards) >= 32 else 4) if partitions is None else partitions
        if type(n_parts) is not int or not 1 <= n_parts <= 256:
            raise ValueError("Corpus history partitions must be an integer in [1, 256]")
        eval_users = np.unique(_user_ids([] if eval_user_ids is None else eval_user_ids))
        eval_users = eval_users[eval_users > 0].astype("<i8", copy=False)
        source = {
            "format": 3, "causal_mode": CAUSAL_MODE, "n_partitions": n_parts, "train_shards": _source_manifest(shards),
            "eval_user_coverage_mode": "all_own_users" if eval_user_ids is None else "explicit",
            "eval_user_ids_sha256": hashlib.sha256(eval_users.tobytes()).hexdigest(),
            "train_single_day_guard": 1,
        }
        source_key = hashlib.sha256(json.dumps(source, sort_keys=True).encode("utf-8")).hexdigest()
        directory = Path(cache_dir) / CACHE_NAME / source_key
        manifest = directory / "manifest.json"

        def open_generation() -> CorpusHistoryTable:
            saved = json.loads(manifest.read_bytes())
            if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in source.items()):
                raise ValueError(f"Corpus store source metadata mismatch: {manifest}")
            return cls.load(directory, check_stop=check_stop)

        if require_cache_hit:
            try:
                return open_generation()
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Required corpus cache generation is missing or incomplete: {directory}") from exc
            except (KeyError, BadZipFile) as exc:
                raise ValueError(f"Invalid required corpus cache generation: {directory}") from exc

        directory.mkdir(parents=True, exist_ok=True)
        with _build_lock(directory / ".lock", check_stop):
            try:
                return open_generation()
            except (OSError, ValueError, KeyError, BadZipFile):
                manifest.unlink(missing_ok=True)
            _build(shards, directory, source, eval_users, check_stop)
            return cls.load(directory, check_stop=check_stop)

    @staticmethod
    def checked_user_ids(values) -> np.ndarray:
        return _user_ids(values)

    @staticmethod
    def checked_candidate_ids(values, name: str) -> np.ndarray:
        limit = {"cat_id": MAX_CAT, "item_id": ITEM_KEY_STRIDE}[name]
        ids = _integer_ids(values, name)
        valid = _valid_id(ids, limit)
        checked = np.full(ids.shape, -1, dtype=np.int64)
        checked[valid] = ids[valid]
        return checked

    def lookup_corpus_features(
        self, split: str, feed_days: Sequence[int | None] | np.ndarray | None,
        user_ids: np.ndarray, cand_item_ids: np.ndarray,
        cand_cat_ids: np.ndarray, cand_mask: np.ndarray,
        *,
        timestamps: Sequence[int | None] | np.ndarray | None = None,
        scaling_mode: str = DEFAULT_SCALING_MODE,
        reference_feeds: float | None = None,
        allow_missing_timestamps: bool = False,
    ) -> np.ndarray:
        """Return [B, M, 16] as-of features with zeroed padding.

        Supply UTC days in `feed_days` or Unix seconds in `timestamps`. Fixed-rate
        scaling uses a reference chosen independently of this store.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown corpus feature split {split!r}")
        if scaling_mode not in ("unscaled", "fixed_rate", "legacy_total_ratio"):
            raise ValueError(f"Unknown corpus scaling_mode {scaling_mode!r}")
        if scaling_mode == "fixed_rate" and (
            reference_feeds is None or not np.isfinite(reference_feeds) or reference_feeds <= 0
        ):
            raise ValueError("Corpus fixed_rate requires a positive finite reference_feeds")
        mask = np.asarray(cand_mask, dtype=bool)
        out = np.zeros((*mask.shape, len(FEATURE_NAMES)), dtype=np.float32)
        feed_users = _user_ids(user_ids)
        if timestamps is not None and feed_days is not None:
            raise ValueError("Corpus lookup accepts either timestamps or feed_days")
        dates = timestamps if timestamps is not None else feed_days
        if dates is not None:
            if len(dates) != feed_users.size:
                raise ValueError(f"Corpus {split} requires one timestamp or UTC day per feed")
            if any(value is not None and (not isinstance(value, (int, np.integer))
                                          or isinstance(value, (bool, np.bool_))) for value in dates):
                raise ValueError(f"Corpus {split} requires integer timestamps or UTC days")
        if dates is None or any(value is None for value in dates):
            if split == "train" or allow_missing_timestamps is not True:
                raise ValueError(f"Corpus {split} requires explicit timestamps or UTC days for every feed")
        if timestamps is not None:
            feed_days = [None if value is None else int(value) // SECONDS_PER_DAY for value in timestamps]
        if split != "train" and feed_days is not None and self.train_max_utc_day is not None:
            eval_min_utc_day = min((int(day) for day in feed_days if day is not None), default=None)
            if eval_min_utc_day is not None and eval_min_utc_day <= self.train_max_utc_day:
                raise ValueError(
                    f"Corpus {split} UTC day overlap: eval_min_utc_day={eval_min_utc_day} "
                    f"must exceed train_max_utc_day={self.train_max_utc_day}"
                )
        if split != "train" and self.eval_user_coverage_mode == "explicit":
            positive = feed_users[feed_users > 0]
            uncovered = positive[~_contains_sorted(self.eval_users, positive)]
            if uncovered.size:
                raise ValueError(f"Corpus eval user_id={uncovered[0]} was not covered during build")
        row, _ = mask.nonzero()
        users = feed_users[row]
        items = _integer_ids(np.asarray(cand_item_ids)[mask], "item_id")
        cats = _integer_ids(np.asarray(cand_cat_ids)[mask], "cat_id")
        days = None
        scale = 1.0
        if split == "train":
            feed_days = np.asarray(feed_days, dtype=np.int64)
            if self.single_train_users.size:
                index = np.searchsorted(self.single_train_users, feed_users)
                index = np.minimum(index, self.single_train_users.size - 1)
                unsupported = ((self.single_train_users[index] == feed_users)
                               & (feed_days > self.single_train_days[index]))
                if unsupported.any():
                    user = feed_users[np.flatnonzero(unsupported)[0]]
                    raise ValueError(f"Corpus train user_id={user}: future-day lookup lacks own counts")
            days = feed_days[row]
            if scaling_mode != "unscaled":
                past_feeds = (self.feed_days < feed_days[:, None]) @ self.feed_counts
                numerator = reference_feeds if scaling_mode == "fixed_rate" else self.feed_counts.sum()
                scale = np.divide(numerator, past_feeds, out=np.zeros_like(past_feeds, dtype=np.float64),
                                  where=past_feeds > 0)[row, None]
        elif scaling_mode == "fixed_rate":
            past_feeds = int(self.feed_counts.sum())
            scale = float(reference_feeds) / past_feeds if past_feeds else 0.0
        ch, ih = (np.zeros((row.size, len(COUNT_NAMES)), dtype=np.float64) for _ in range(2))
        for values, limit, total, own, result in (
            (cats, MAX_CAT, self.categories, self.own_cats, ch),
            (items, ITEM_KEY_STRIDE, self.items, self.own_items, ih),
        ):
            valid = _valid_id(values, limit)
            result[valid] = total.summed(values[valid], None if days is None else days[valid])
            logged_in = valid & (users > 0)
            packed = users[logged_in] * limit + values[logged_in].astype(np.int64, copy=False)
            result[logged_in] -= own.summed(packed, None if days is None else days[logged_in])
        out[..., :12][mask] = np.log1p(np.maximum(np.concatenate((ch, ih), axis=1), 0.0) * scale)
        for b, valid in enumerate(mask):
            n = int(valid.sum())
            if n <= 1:
                continue
            for source, rank, z in ((6, 12, 13), (11, 14, 15)):
                values = out[b, valid, source].astype(np.float64)
                sorted_values = np.sort(values)
                lo = np.searchsorted(sorted_values, values, side="left")
                hi = np.searchsorted(sorted_values, values, side="right")
                out[b, valid, rank] = (lo + hi - 1) * (0.5 / (n - 1))
                std = values.std()
                if std > 0:
                    out[b, valid, z] = (values - values.mean()) / std
        return out


def build_corpus_history_table(train_shards: Sequence[Path], cache_dir: Path, **kwargs) -> CorpusHistoryTable:
    """Build or reuse a v3 corpus history store."""
    return CorpusHistoryTable.load_or_build(train_shards, cache_dir, **kwargs)


def _count_events(frame, keys):
    import polars as pl

    et = pl.col("et")
    return frame.group_by(keys).agg(
        pl.len().cast(pl.Int32).alias("n"),
        *((et == k).sum().cast(pl.Int32).alias(f"e{k}") for k in range(1, 5)),
        et.is_between(5, 10).sum().cast(pl.Int32).alias("eo"),
    )


def _counts_array(frame) -> np.ndarray:
    records = np.empty(frame.height, dtype=_ROW)
    records["key"], records["day"] = frame["key"].to_numpy(), frame["day"].to_numpy()
    for index, count in enumerate(COUNT_NAMES):
        records["counts"][:, index] = frame[count].to_numpy()
    return records


def _spill_counts(frame, files, n_parts: int) -> None:
    if frame.is_empty():
        return
    records = _counts_array(frame)
    parts = _bucket_ids(records["key"], n_parts)
    order = np.argsort(parts, kind="stable")
    ordered = parts[order]
    cuts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    for indices in np.split(order, cuts):
        records[indices].tofile(files[parts[indices[0]]])


def _feed_index(shards, eval_users, retain_all, check_stop):
    import polars as pl

    day = (pl.col("timestamp") // SECONDS_PER_DAY).cast(pl.Int32).alias("day")
    feeds_by_day = Counter()
    spans = []
    for shard in shards:
        check_stop()
        feeds = pl.read_parquet(shard, columns=["user_id", "timestamp"]).with_columns(day)
        _user_ids(feeds["user_id"].fill_null(0).to_numpy())
        feeds_by_day.update(dict(feeds.group_by("day").len().iter_rows()))
        if not retain_all:
            spans.append(feeds.filter(pl.col("user_id") > 0).group_by("user_id").agg(
                pl.col("day").min().alias("first"), pl.col("day").max().alias("last"),
            ))
    eligible = None
    single_users, single_days = np.empty(0, np.int64), np.empty(0, np.int32)
    if spans:
        users = pl.concat(spans, rechunk=False).group_by("user_id").agg(
            pl.col("first").min(), pl.col("last").max(),
        )
        multiple = users.filter(pl.col("last") > pl.col("first"))["user_id"].to_numpy()
        eligible = np.union1d(multiple, eval_users)
        single = users.filter(pl.col("last") == pl.col("first")).sort("user_id")
        omitted = ~_contains_sorted(eval_users, single["user_id"].to_numpy())
        single_users = single["user_id"].to_numpy()[omitted].astype(np.int64, copy=False)
        single_days = single["first"].to_numpy()[omitted]
    days = np.array(sorted(feeds_by_day), dtype=np.int32)
    return days, np.array([feeds_by_day[d] for d in days], dtype=np.int64), eligible, single_users, single_days


def _history_batches(shard: Path, check_stop: Callable[[], None]):
    import polars as pl
    from pyarrow.parquet import ParquetFile

    with shard.open("rb") as stream, ParquetFile(stream) as table:
        for batch in table.iter_batches(batch_size=_SPILL_BATCH_FEEDS, columns=list(SOURCE_COLUMNS),
                                        use_threads=False):
            check_stop()
            frame = pl.from_arrow(batch)
            for column in HISTORY_COLUMNS[:2]:
                if not isinstance(frame.schema[column], pl.List) or not frame.schema[column].inner.is_integer():
                    raise ValueError(f"{column} must contain integer IDs")
            sizes = frame[HISTORY_COLUMNS[0]].list.len().fill_null(0).to_numpy()
            start, size = 0, 0
            for end, length in enumerate(sizes):
                if length > _MAX_BATCH_EVENTS:
                    raise ValueError(f"{shard}: feed history exceeds {_MAX_BATCH_EVENTS} occurrences")
                if size + length > _MAX_BATCH_EVENTS:
                    yield frame.slice(start, end - start)
                    start, size = end, 0
                size += int(length)
            yield frame.slice(start)
        _drop_file_cache(stream)


def _spill(shards, directory, n_parts, eval_users, retain_all, check_stop) -> None:
    import polars as pl

    feed_days, feed_counts, eligible, single_users, single_days = _feed_index(shards, eval_users, retain_all, check_stop)
    day = (pl.col("timestamp") // SECONDS_PER_DAY).cast(pl.Int32).alias("day")
    user = pl.col("user_id").cast(pl.Int64)
    names = dict(zip(HISTORY_COLUMNS, ("item", "cat", "et")))
    cats = np.zeros((MAX_CAT, len(feed_days), len(COUNT_NAMES)), dtype=np.int64)
    spill = directory / "spill"
    spill.mkdir(exist_ok=True)
    with ExitStack() as stack:
        files = {name: [stack.enter_context((spill / f"{name}-{part:04d}.bin").open("wb"))
                        for part in range(n_parts)] for name in _BUCKET_TYPES}

        def sync_spill() -> None:
            for family in files.values():
                for stream in family:
                    if stream.tell():
                        stream.flush()
                        os.fsync(stream.fileno())
                        _drop_file_cache(stream)

        for index, shard in enumerate(shards, 1):
            for raw in _history_batches(shard, check_stop):
                user_ids = _user_ids(raw["user_id"].fill_null(0).to_numpy())
                own = user_ids > 0
                if eligible is not None:
                    own &= _contains_sorted(eligible, user_ids)
                events = (raw.with_columns(day, pl.Series("own", own)).explode(HISTORY_COLUMNS)
                          .rename(names).drop_nulls("item"))
                for column, limit, name in (("cat", MAX_CAT, "cat"), ("item", ITEM_KEY_STRIDE, "item")):
                    valid = events.filter(_valid_id(pl.col(column), limit))
                    key = pl.col(column).cast(pl.Int64)
                    total = _count_events(valid.select(key.alias("key"), "day", "et"), ["key", "day"])
                    if name == "cat":
                        records = _counts_array(total)
                        cats[records["key"], np.searchsorted(feed_days, records["day"])] += records["counts"]
                    else:
                        _spill_counts(total, files[name], n_parts)
                    del total
                    own_counts = _count_events(
                        valid.filter(pl.col("own")).select((user * limit + key).alias("key"), "day", "et"),
                        ["key", "day"],
                    )
                    _spill_counts(own_counts, files[f"own_{name}"], n_parts)
                    del own_counts, valid
                del events, raw
            if index % 16 == 0:
                sync_spill()
        sync_spill()
    key, d = (cats[..., 0] > 0).nonzero()
    with (directory / "small.npz").open("wb") as stream:
        np.savez(stream, feed_days=feed_days, feed_counts=feed_counts, eval_users=eval_users,
                 single_train_users=single_users, single_train_days=single_days,
                 cat_key=key, cat_day=feed_days[d], cat_counts=_int32_counts(cats[key, d]))
        stream.flush()
        os.fsync(stream.fileno())
    sizes, digests = {}, {}
    for path in sorted(spill.glob("*.bin")):
        check_stop()
        sizes[path.name] = path.stat().st_size
        digests[path.name] = sha256_file(path)
    _write_json(directory / "spill.done", {"small_sha256": sha256_file(directory / "small.npz"),
                                          "sizes": sizes, "sha256": digests})


def _int32_counts(values: np.ndarray) -> np.ndarray:
    if values.size and values.max() > np.iinfo(np.int32).max:
        raise ValueError("Corpus history count exceeds int32")
    return values.astype(np.int32, copy=False)


def _aggregate(records: np.ndarray) -> np.ndarray:
    if not len(records):
        return records
    keys, days = (np.ascontiguousarray(records[name]) for name in ("key", "day"))
    order = np.lexsort((days, keys))
    keys, days = keys[order], days[order]
    starts = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]) | (days[1:] != days[:-1])) + 1]
    merged = np.empty(len(starts), dtype=_ROW)
    merged["key"], merged["day"] = keys[starts], days[starts]
    for col in range(len(COUNT_NAMES)):
        sums = np.add.reduceat(records["counts"][order, col], starts, dtype=np.int64)
        merged["counts"][:, col] = _int32_counts(sums)
    return merged


def _record_blocks(source: Path, check_stop: Callable[[], None]) -> Iterator[np.ndarray]:
    with source.open("rb") as stream:
        while len(block := np.fromfile(stream, dtype=_ROW, count=_IO_ROWS)):
            check_stop()
            yield block
        _drop_file_cache(stream)


def _sort_bucket(source: Path, out, scratch: Path, check_stop: Callable[[], None]) -> None:
    """Sort a bucket with a bounded in-memory sort, range-splitting oversized inputs on disk."""
    check_stop()
    if source.stat().st_size <= _SORT_ROWS * _ROW.itemsize:
        with source.open("rb") as stream:
            records = np.fromfile(stream, dtype=_ROW)
            _drop_file_cache(stream)
        _aggregate(records).tofile(out)
        return
    # Skew fallback. Both ranges are sorted independently and concatenate in order.
    # If all records share one key/day, reduce them in streaming blocks.
    low_key, high_key = (1 << 63) - 1, 0
    low_day, high_day = (1 << 31) - 1, -(1 << 31)
    totals = np.zeros(len(COUNT_NAMES), np.int64)
    for block in _record_blocks(source, check_stop):
        low_key = min(low_key, int(block["key"].min()))
        high_key = max(high_key, int(block["key"].max()))
        low_day = min(low_day, int(block["day"].min()))
        high_day = max(high_day, int(block["day"].max()))
        totals += block["counts"].sum(axis=0, dtype=np.int64)
    if low_key == high_key and low_day == high_day:
        np.array([(low_key, low_day, _int32_counts(totals))], dtype=_ROW).tofile(out)
        return
    field, pivot = (("key", (low_key + high_key) // 2) if low_key != high_key
                    else ("day", (low_day + high_day) // 2))
    with TemporaryDirectory(dir=scratch, prefix="range-") as temp:
        lower, upper = (Path(temp) / side for side in ("lower", "upper"))
        with lower.open("wb") as left, upper.open("wb") as right:
            for block in _record_blocks(source, check_stop):
                selection = block[field] <= pivot
                block[selection].tofile(left)
                block[~selection].tofile(right)
        del block, selection
        for child in (lower, upper):
            _sort_bucket(child, out, scratch, check_stop)
            child.unlink()


def _write_bucket(source: Path, directory: Path, marker: Path, key_type: np.dtype, check_stop) -> None:
    with TemporaryDirectory(dir=directory, prefix=".sort-") as temp:
        work = Path(temp)
        sorted_rows = work / "counts.bin"
        with sorted_rows.open("wb") as out:
            _sort_bucket(source, out, work, check_stop)
        rows = sorted_rows.stat().st_size // _ROW.itemsize
        destination = marker.with_suffix(".npy")
        staging = work / destination.name
        # One mmap per bucket, with contiguous columns for binary search. Write
        # the three planes with bounded buffers even for a skewed partition.
        widths = (key_type.itemsize, 4, 4 * len(COUNT_NAMES))
        with staging.open("wb") as out:
            np.lib.format.write_array_header_2_0(out, {
                "descr": "|u1", "fortran_order": False, "shape": (rows * sum(widths),),
            })
            offset = out.tell()
            for field, dtype, width in zip(_ROW.names, (key_type, "<i4", "<i4"), widths, strict=True):
                out.seek(offset)
                for block in _record_blocks(sorted_rows, check_stop):
                    np.ascontiguousarray(block[field], dtype=dtype).tofile(out)
                offset += rows * width
            out.flush()
            os.fsync(out.fileno())
        digest = sha256_file(staging)
        os.replace(staging, destination)
    _write_json(marker, {"rows": rows, "sha256": digest})


def _check_bucket(marker: Path) -> int:
    info = json.loads(marker.read_bytes())
    if type(info["rows"]) is not int or info["rows"] < 0 or sha256_file(marker.with_suffix(".npy")) != info["sha256"]:
        raise ValueError(f"Corrupt corpus partition: {marker}")
    return info["rows"]


def _build(shards, directory, source, eval_users, check_stop) -> None:
    spill = directory / "spill"
    phase = directory / "spill.done"
    for stale in directory.glob(".sort-*"):
        shutil.rmtree(stale)
    n_parts = source["n_partitions"]
    if phase.is_file():
        info = json.loads(phase.read_bytes())
        names = {f"{name}-{part:04d}.bin" for name in _BUCKET_TYPES for part in range(n_parts)}
        paths = {f.name: f for f in spill.glob("*.bin")}
        if (paths.keys() != names or info.get("sizes", {}).keys() != names or info.get("sha256", {}).keys() != names
                or info["small_sha256"] != sha256_file(directory / "small.npz")):
            raise ValueError("Incomplete corpus spill")
        for name, path in sorted(paths.items()):
            check_stop()
            if path.stat().st_size != info["sizes"][name] or sha256_file(path) != info["sha256"][name]:
                raise ValueError(f"Corpus spill SHA-256 mismatch: {path}")
    else:
        _spill(shards, directory, n_parts, eval_users, source["eval_user_coverage_mode"] == "all_own_users", check_stop)
        info = json.loads(phase.read_bytes())
    partitions = {}
    for name, key_type in _BUCKET_TYPES.items():
        partitions[name] = []
        for part in range(n_parts):
            check_stop()
            marker = directory / f"{name}-{part:04d}.done"
            try:
                _check_bucket(marker)
            except (OSError, ValueError, KeyError):
                _write_bucket(spill / f"{name}-{part:04d}.bin", directory, marker, key_type, check_stop)
            partitions[name].append(sha256_file(marker))
    if _source_manifest(shards) != source["train_shards"]:
        raise ValueError("Train shards changed while building the corpus history table")
    check_stop()
    _write_json(directory / "manifest.json", {**source, "small_sha256": info["small_sha256"], "partitions": partitions})
    shutil.rmtree(spill)
    phase.unlink(missing_ok=True)
