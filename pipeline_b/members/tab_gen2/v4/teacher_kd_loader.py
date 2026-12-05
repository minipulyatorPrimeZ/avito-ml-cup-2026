"""Keyed hivaze OOF inputs and FP32 listwise knowledge distillation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO

import numpy as np
import torch

if __package__:
    from .corpus_history_table import _drop_file_cache
    from .safety_guards import _as_1d_int64
else:
    from corpus_history_table import _drop_file_cache
    from safety_guards import _as_1d_int64

TEACHER_COLUMNS = ("feed_id", "item_id", "score")
PARQUET_ROW = np.dtype([("item", "<i8"), ("score", "<f8")])


def _manifest_path(scores: Path, explicit: Path | None, allow_unverified: bool) -> Path | None:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Teacher manifest not found: {explicit}")
        return explicit
    named = scores.with_name(scores.stem.removesuffix("_raw") + "_manifest.json")
    for candidate in (named, scores.with_name("manifest.json")):
        if candidate.exists():
            return candidate
    if not allow_unverified:
        raise FileNotFoundError(f"Teacher manifest required for {scores}; use --teacher-manifest or provide {named.name}")
    return None


def _require_equal(label: str, expected, actual) -> None:
    if type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"Teacher manifest {label} mismatch")


def _verify_flat_manifest(manifest: dict, scores: np.ndarray, raw_sha: str,
                          items: np.ndarray, feeds: dict, check_stop: Callable[[], None]) -> None:
    """Verify the exact Package 2 stitch schema and both layout encodings."""
    if not isinstance(manifest, dict):
        raise ValueError("Teacher manifest must be a JSON object")
    _require_equal("format", manifest.get("format"), 1)
    _require_equal("oof_verified", manifest.get("oof_verified"), True)
    for name in ("duplicate_feed_item_conflicts", "missing_feeds", "duplicate_feeds",
                 "nonfinite_candidates", "user_overlap"):
        _require_equal(name, manifest.get(name), 0)
    name, outputs = manifest.get("name"), manifest.get("outputs")
    if not isinstance(name, str) or not name or not isinstance(outputs, dict):
        raise ValueError("Teacher manifest requires the Package 2 name and outputs")
    _require_equal("raw_sha256", outputs.get(f"{name}_oof_raw.npy"), raw_sha)
    if scores.dtype != np.dtype(np.float32):
        raise ValueError("Verified flat teacher scores must be native float32")
    starts, sizes = (feeds[c].astype(np.int64, copy=False) for c in ("cand_off", "M"))
    _require_equal("n_feeds", manifest.get("n_feeds"), len(sizes))
    _require_equal("n_candidates", manifest.get("n_candidates"), len(items))
    if (sizes <= 0).any() or not np.array_equal(starts + sizes, np.cumsum(sizes, dtype=np.int64)):
        raise ValueError("Verified teacher requires positive consecutive candidate spans in feed order")

    item_digest = hashlib.sha256()
    little = items.dtype.newbyteorder("<")
    for start in range(0, len(items), 8_000_000):
        check_stop()
        item_digest.update(np.ascontiguousarray(items[start:start + 8_000_000], dtype=little))
    _require_equal("cand_item_id_sha256", manifest.get("cand_item_id_sha256"), item_digest.hexdigest())

    columnwise, interleaved = hashlib.sha256(), hashlib.sha256()
    feed_ids, users = (feeds[c] for c in ("feed_id", "user_id"))
    int64_max = np.iinfo(np.int64).max
    for col_name, col_arr in (("feed_id", feed_ids), ("user_id", users), ("M", sizes), ("cand_off", starts)):
        if col_arr.dtype.kind == "u" and col_arr.size and int(col_arr.max()) > int64_max:
            raise ValueError(f"Teacher manifest {col_name} exceeds signed int64 range")
    for column in (feed_ids, users, starts, sizes):
        columnwise.update(np.ascontiguousarray(column, dtype=column.dtype.newbyteorder("<")))
    for start in range(0, len(sizes), 65_536):
        stop = min(start + 65_536, len(sizes))
        block = slice(start, stop)
        packed = np.empty((stop - start, 4), dtype="<i8")
        packed[:, 0] = feed_ids[block]
        packed[:, 1] = users[block]
        packed[:, 2] = sizes[block]
        packed[:, 3] = starts[block]
        interleaved.update(packed)
    _require_equal("feed_layout_sha256", manifest.get("feed_layout_sha256"), columnwise.hexdigest())
    layout = hashlib.sha256(b"avito-ranker-oof-layout-v1\0")
    layout.update(interleaved.digest())
    layout.update(little.str.encode("ascii"))
    layout.update(item_digest.digest())
    _require_equal("oof_data_fingerprint", manifest.get("oof_data_fingerprint"), layout.hexdigest())


def _file_sha256(path: Path, check_stop: Callable[[], None]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            check_stop()
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _snapshot_array(path: Path, directory: Path | None, check_stop: Callable[[], None]) -> tuple[np.ndarray, str]:
    """Hash the exact bytes copied to a private, read-only-once-mapped NPY backing file."""
    digest = hashlib.sha256()
    with path.open("rb") as source, TemporaryFile(dir=directory) as backing:
        while block := source.read(8 << 20):
            check_stop()
            digest.update(block)
            backing.write(block)
        backing.flush()
        os.fsync(backing.fileno())
        _drop_file_cache(source)
        _drop_file_cache(backing)
        backing.seek(0)
        version = np.lib.format.read_magic(backing)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(backing)
        elif version in ((2, 0), (3, 0)):
            # The primitive numeric dtypes accepted here have ASCII headers in both versions.
            shape, _, dtype = np.lib.format.read_array_header_2_0(backing)
        else:
            raise ValueError(f"Unsupported teacher NPY version {version}: {path}")
        offset = backing.tell()
        if len(shape) != 1 or dtype.kind not in "fiu" or shape[0] * dtype.itemsize > backing.seek(0, os.SEEK_END) - offset:
            raise ValueError(f"Invalid flat teacher array: {path}")
        array = np.memmap(backing, mode="r", dtype=dtype, offset=offset, shape=shape) if shape[0] else np.empty(shape, dtype)
    return array, digest.hexdigest()


class TeacherKDLoader:
    """Read scores by (feed_id, item_id), backed by memory-mapped arrays."""

    def __init__(
        self, mode: str, file_hashes: Sequence[str], feed_ids: np.ndarray, starts: np.ndarray,
        lengths: np.ndarray, items: np.ndarray, scores: np.ndarray, *,
        allow_missing: bool, manifest_sha256: str | None = None, users: np.ndarray | None = None,
        verified_files: Sequence[tuple[Path, tuple[int, ...]]] = (),
    ) -> None:
        order = np.argsort(feed_ids, kind="stable")
        self.feed_ids = feed_ids[order]
        self.users = users[order] if users is not None else None
        self._verified_files = verified_files
        self.starts, self.lengths = starts[order], lengths[order]
        self.items, self.scores = items, scores
        self.mode, self.allow_missing = mode, allow_missing
        self.manifest_sha256 = manifest_sha256
        self.sha256 = hashlib.sha256(b"".join(bytes.fromhex(digest) for digest in file_hashes)).hexdigest()

    @classmethod
    def from_flat(
        cls, scores_path: Path, feeds_path: Path, items_path: Path, *,
        manifest_path: Path | None = None, allow_unverified: bool = False,
        allow_missing: bool = False, check_stop: Callable[[], None] = lambda: None,
        snapshot_dir: Path | None = None,
    ) -> TeacherKDLoader:
        import polars as pl

        scores_path, feeds_path, items_path = map(Path, (scores_path, feeds_path, items_path))
        manifest_path = _manifest_path(scores_path, Path(manifest_path) if manifest_path else None, allow_unverified)
        paths = [scores_path, feeds_path, items_path]
        if manifest_path is not None:
            paths.append(manifest_path)
        identity = [_file_identity(path) for path in paths]
        manifest_bytes = manifest_path.read_bytes() if manifest_path is not None else None
        if manifest_path is not None:
            scores, scores_sha = _snapshot_array(scores_path, snapshot_dir, check_stop)
            items, items_sha = _snapshot_array(items_path, snapshot_dir, check_stop)
        else:
            scores = np.load(scores_path, mmap_mode="r", allow_pickle=False)
            items = np.load(items_path, mmap_mode="r", allow_pickle=False)
            scores_sha = _file_sha256(scores_path, check_stop)
            items_sha = _file_sha256(items_path, check_stop)
        if scores.ndim != 1 or items.ndim != 1 or scores.dtype.kind != "f" or items.dtype.kind not in "iu":
            raise ValueError("Flat teacher requires 1-D floating score and integer item arrays")
        columns = ["feed_id", "cand_off", "M"]
        if manifest_path is not None:
            columns.append("user_id")
        frame = pl.read_parquet(feeds_path, columns=columns)
        feeds = {}
        for column in frame:
            if not column.dtype.is_integer() or column.null_count():
                raise ValueError(f"Teacher feed layout requires non-null integer {column.name}")
            values = column.to_numpy()
            if ((values < 0) | (values > np.iinfo(np.int64).max)).any():
                raise ValueError(f"Teacher feed layout integer overflow or negative {column.name}")
            feeds[column.name] = values
        ids, starts, lengths = (feeds[c].astype(np.int64, copy=False) for c in ("feed_id", "cand_off", "M"))
        if np.unique(ids).size != ids.size:
            raise ValueError("Flat teacher feed_id must be unique")
        limit = min(len(items), len(scores))
        bad = (starts > limit) | (lengths > limit - starts)
        if bad.any():
            raise ValueError(f"Teacher feed_id={ids[np.flatnonzero(bad)[0]]}: invalid candidate slice")
        nonempty = np.flatnonzero(lengths)
        order = nonempty[np.argsort(starts[nonempty], kind="stable")]
        ends = np.cumsum(lengths[order])
        mismatch = np.flatnonzero(starts[order] != ends - lengths[order])
        if mismatch.size:
            raise ValueError(f"Teacher feed_id={ids[order[mismatch[0]]]}: flat candidate slices overlap or have gaps")
        indexed_rows = ends[-1] if ends.size else 0
        if indexed_rows != len(items) or indexed_rows != len(scores):
            raise ValueError("Flat teacher arrays contain rows outside the feed index")
        hashes = [scores_sha, _file_sha256(feeds_path, check_stop), items_sha]
        manifest_sha = None
        if manifest_bytes is not None:
            _verify_flat_manifest(json.loads(manifest_bytes), scores, hashes[0], items, feeds, check_stop)
            manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
            hashes.append(manifest_sha)
        if identity != [_file_identity(path) for path in paths]:
            raise ValueError("Flat teacher inputs changed during verification")
        users = feeds["user_id"].astype(np.int64, copy=False) if manifest_path is not None else None
        return cls("flat", hashes, ids, starts, lengths, items, scores, users=users,
                   allow_missing=allow_missing, manifest_sha256=manifest_sha,
                   verified_files=tuple(zip(paths, identity)) if manifest_path is not None else ())

    @classmethod
    def from_parquet_dir(
        cls, directory: Path, backing_file: BinaryIO, *,
        allow_missing: bool = False, check_stop: Callable[[], None] = lambda: None,
    ) -> TeacherKDLoader:
        import pyarrow as pa
        import pyarrow.parquet as pq

        paths = sorted(directory.glob("*.parquet"))
        if not paths:
            raise ValueError(f"No teacher parquet shards in {directory}")
        feeds, starts, lengths = [], [], []
        cursor = 0
        for path in paths:
            check_stop()
            with pq.ParquetFile(path) as parquet:
                if not set(TEACHER_COLUMNS).issubset(parquet.schema_arrow.names):
                    raise ValueError(f"Teacher parquet {path} requires columns {TEACHER_COLUMNS}")
                for batch in parquet.iter_batches(batch_size=262_144, columns=TEACHER_COLUMNS, use_threads=False):
                    check_stop()
                    if not batch.num_rows:
                        continue
                    fid, item, score = (batch.column(batch.schema.get_field_index(name)) for name in TEACHER_COLUMNS)
                    for column in (fid, item):
                        if not pa.types.is_integer(column.type) or column.null_count:
                            bad = np.flatnonzero(column.is_null().to_numpy(zero_copy_only=False))
                            raise ValueError(f"Teacher feed_id={fid[int(bad[0]) if bad.size else 0].as_py()}: invalid key")
                    if not (pa.types.is_floating(score.type) or pa.types.is_integer(score.type)):
                        raise ValueError(f"Teacher feed_id={fid[0].as_py()}: invalid score type")
                    feed = _as_1d_int64(fid.to_numpy(), "teacher feed_id")
                    order = np.argsort(feed, kind="stable")
                    sorted_feed = feed[order]
                    begin = np.r_[0, np.flatnonzero(sorted_feed[1:] != sorted_feed[:-1]) + 1]
                    feeds.append(sorted_feed[begin])
                    starts.append(begin + cursor)
                    lengths.append(np.diff(begin, append=len(feed)))
                    packed = np.empty(len(feed), dtype=PARQUET_ROW)
                    packed["item"] = _as_1d_int64(item.to_numpy(), "teacher item_id")[order]
                    with np.errstate(over="ignore", invalid="ignore"):
                        packed["score"] = score.to_numpy(zero_copy_only=False)[order]
                    packed.tofile(backing_file)
                    cursor += len(feed)
        backing_file.flush()
        rows = (np.memmap(backing_file, dtype=PARQUET_ROW, mode="r", shape=(cursor,))
                if cursor else np.empty(0, dtype=PARQUET_ROW))
        index = [np.concatenate(parts) if parts else np.empty(0, np.int64) for parts in (feeds, starts, lengths)]
        return cls("parquet", [_file_sha256(path, check_stop) for path in paths],
                   *index, rows["item"], rows["score"], allow_missing=allow_missing)

    def release_mapped_pages(self) -> None:
        """Release RSS accumulated while validating the input before corpus preparation."""
        if hasattr(mmap, "MADV_DONTNEED"):
            for array in (self.items, self.scores):
                if isinstance(array, np.memmap):
                    try:
                        array._mmap.madvise(mmap.MADV_DONTNEED)
                    except OSError:
                        pass

    def align_feeds(
        self, feed_ids: Sequence[int], item_ids: Sequence[Sequence[int]], *, user_ids: Sequence[int] | None = None,
    ) -> list[np.ndarray | None]:
        """Return scores in raw candidate order and check producer users when supplied."""
        for path, identity in self._verified_files:
            try:
                changed = _file_identity(path) != identity
            except OSError as exc:
                raise ValueError(f"Verified flat teacher input changed: {path}") from exc
            if changed:
                raise ValueError(f"Verified flat teacher input changed: {path}")
        ids = _as_1d_int64(feed_ids, "teacher feed_id")
        left = np.searchsorted(self.feed_ids, ids, side="left")
        right = np.searchsorted(self.feed_ids, ids, side="right")
        if self.users is not None and user_ids is not None:
            raw_users = _as_1d_int64(user_ids, "raw teacher user_id")
            for fid, uid, lo, hi in zip(ids, raw_users, left, right, strict=True):
                if lo != hi and self.users[lo] != uid:
                    raise ValueError(f"Teacher feed_id={fid}: user_id mismatch (raw {uid}, producer {self.users[lo]})")
        return [self._align(int(fid), items, int(lo), int(hi))
                for fid, items, lo, hi in zip(ids, item_ids, left, right, strict=True)]

    def _missing(self, feed_id: int, detail: str) -> None:
        if not self.allow_missing:
            raise ValueError(f"Teacher feed_id={feed_id}: {detail}")
        return None

    def _align(self, feed_id: int, candidates: Sequence[int], left: int, right: int) -> np.ndarray | None:
        if left == right:
            return self._missing(feed_id, "missing feed")
        slices = [slice(int(start), int(start + size))
                  for start, size in zip(self.starts[left:right], self.lengths[left:right])]
        items = self.items[slices[0]] if len(slices) == 1 else np.concatenate([self.items[s] for s in slices])
        items = _as_1d_int64(items, "teacher item_id")
        raw_scores = self.scores[slices[0]] if len(slices) == 1 else np.concatenate([self.scores[s] for s in slices])
        with np.errstate(over="ignore", invalid="ignore"):
            scores = raw_scores.astype(np.float32, copy=False)
        finite = np.isfinite(scores)
        if not finite.all():
            item = items[np.flatnonzero(~finite)[0]]
            raise ValueError(f"Teacher feed_id={feed_id}: nonfinite score for item_id={item}")
        order = np.argsort(items, kind="stable")
        sorted_items = items[order]
        duplicated = sorted_items[1:] == sorted_items[:-1]
        conflicts = duplicated & (raw_scores[order[1:]] != raw_scores[order[:-1]])
        if conflicts.any():
            item = sorted_items[np.flatnonzero(conflicts)[0]]
            raise ValueError(f"Teacher feed_id={feed_id}: conflicting duplicate score for item_id={item}")
        query = _as_1d_int64(candidates, "raw teacher item_id")
        if np.array_equal(items, query):
            return scores
        if not query.size:
            return scores[:0]
        if not sorted_items.size:
            return self._missing(feed_id, f"missing item_id={query[0]}")
        index = np.searchsorted(sorted_items, query)
        safe = np.minimum(index, max(0, items.size - 1))
        match = (index < items.size) & (sorted_items[safe] == query)
        if not match.all():
            return self._missing(feed_id, f"missing item_id={query[np.flatnonzero(~match)[0]]}")
        return scores[order[index]]


def standardize_teacher_logits(teacher_scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Return detached FP32 z-scores from masked FP64 sample statistics."""
    teacher = teacher_scores.detach().double().masked_fill(~valid, 0.0)
    count = valid.sum(dim=-1, keepdim=True)
    mean = teacher.sum(dim=-1, keepdim=True) / count.clamp_min(1)
    centered = (teacher - mean).masked_fill(~valid, 0.0)
    std = (centered.square().sum(dim=-1, keepdim=True) / (count - 1).clamp_min(1)).sqrt()
    return torch.where((count > 1) & (std >= 1e-9), centered / std.clamp_min(1e-9), 0.0).float()


def listwise_kd_loss(
    student_raw: torch.Tensor, teacher_scores: torch.Tensor, valid: torch.Tensor, temperature: float,
) -> torch.Tensor:
    """Sample-standardized teacher KL computed in FP64 and returned in FP32."""
    if student_raw.numel() == 0:
        return student_raw.float().sum()

    with torch.amp.autocast(student_raw.device.type, enabled=False):
        valid = valid.bool()
        t64 = float(temperature)
        z = standardize_teacher_logits(teacher_scores, valid)
        log_target = _centered_log_softmax(z, valid, t64)
        log_student = _centered_log_softmax(student_raw, valid, t64)
        per_feed = _masked_kl_per_feed(log_target, log_student, valid)
        active_count = valid.any(dim=-1).sum().clamp_min(1)
        return (per_feed.sum() / active_count * t64 * t64).float()


def _descending_midranks(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Return zero-based average ranks for ties, ignoring padded candidates."""
    scores = scores.masked_fill(~valid, 0.0)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    valid_first = valid.gather(-1, order).int().argsort(dim=-1, descending=True, stable=True)
    order = order.gather(-1, valid_first)
    sorted_valid = valid.gather(-1, order)
    sorted_scores = scores.gather(-1, order)
    positions = torch.arange(scores.size(-1), device=scores.device).expand_as(order)
    changes = (sorted_scores[:, 1:] != sorted_scores[:, :-1]) | (sorted_valid[:, 1:] != sorted_valid[:, :-1])
    boundary = torch.ones_like(valid[:, :1])
    starts = torch.cat((boundary, changes), dim=-1)
    ends = torch.cat((changes, boundary), dim=-1)
    first = torch.where(starts, positions, 0).cummax(dim=-1).values
    last = torch.where(ends, positions, scores.size(-1)).flip((-1,)).cummin(dim=-1).values.flip((-1,))
    sorted_ranks = ((first + last).float() * 0.5).masked_fill(~sorted_valid, 0.0)
    return torch.zeros_like(sorted_ranks).scatter(-1, order, sorted_ranks)


def _centered_log_softmax(
    logits: torch.Tensor, mask: torch.Tensor, temperature: float, log_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.amp.autocast(logits.device.type, enabled=False):
        t64 = float(temperature)
        active = mask.any(dim=-1, keepdim=True)
        logits64 = logits.double().masked_fill(~mask, -math.inf)
        # For T >= 1, scale before subtraction so representable FP64 spans survive.
        if t64 >= 1.0:
            logits64 = logits64 / t64
        peak = logits64.detach().amax(dim=-1, keepdim=True).masked_fill(~active, 0.0)
        centered = torch.where(mask, logits64, peak) - peak
        if t64 < 1.0:
            centered = centered / t64
        if log_weights is not None:
            centered = centered + log_weights
        safe = centered.masked_fill(~mask, -math.inf).masked_fill(~active, 0.0)
        return safe.log_softmax(dim=-1).masked_fill(~mask, 0.0)


def _masked_kl_per_feed(
    log_target: torch.Tensor, log_student: torch.Tensor, support: torch.Tensor,
) -> torch.Tensor:
    target = log_target.exp().masked_fill(~support, 0.0)
    positive = target > 0.0
    log_ratio = torch.where(positive, log_target - log_student, 0.0)
    per_feed = (target * log_ratio).sum(dim=-1).clamp_min(0.0)
    # A supported target remains positive mathematically even if exp underflows.
    has_neginf_student = (support & torch.isneginf(log_student)).any(dim=-1)
    has_nan_student = (support & torch.isnan(log_student)).any(dim=-1)
    per_feed = torch.where(has_neginf_student, math.inf, per_feed)
    return torch.where(has_nan_student, math.nan, per_feed)


def directed_aux_kd_loss(
    aux_logits: torch.Tensor, teacher_logits: torch.Tensor, main_logits: torch.Tensor,
    valid_mask: torch.Tensor, *, temperature: float = 2.0, kappa: float = 2.0,
) -> torch.Tensor:
    """Batch mean of T**2 KL from the rank-discrepancy-weighted teacher to the auxiliary head."""
    if aux_logits.numel() == 0:
        return aux_logits.float().sum()

    with torch.amp.autocast(aux_logits.device.type, enabled=False):
        t64 = float(temperature)
        valid = valid_mask.bool()
        with torch.no_grad():
            teacher = teacher_logits.detach()
            rank_teacher = _descending_midranks(teacher, valid)
            rank_main = _descending_midranks(main_logits.detach(), valid)
            gap = (rank_main - rank_teacher).clamp_min(0.0).double() / valid.sum(dim=-1, keepdim=True).clamp_min(1)
            weights = torch.tanh(kappa * gap)
            support = valid & (weights > 0.0) & ~teacher.isneginf()
            log_weights = weights.masked_fill(~support, 1.0).log()
            log_target = _centered_log_softmax(teacher, support, t64, log_weights)

        student_mask = valid & support.any(dim=-1, keepdim=True)
        log_student = _centered_log_softmax(aux_logits, student_mask, t64)
        per_feed = _masked_kl_per_feed(log_target, log_student, support)
        return (per_feed.mean() * t64 * t64).float()


def combine_teacher_loss(
    hard_loss: torch.Tensor, student_raw: torch.Tensor, teacher_scores: torch.Tensor | None,
    teacher_valid: torch.Tensor | None, weight: float, temperature: float,
) -> torch.Tensor:
    if weight == 0.0 or teacher_scores is None or teacher_valid is None:
        return hard_loss
    return (1.0 - weight) * hard_loss + weight * listwise_kd_loss(
        student_raw, teacher_scores, teacher_valid, temperature,
    )
