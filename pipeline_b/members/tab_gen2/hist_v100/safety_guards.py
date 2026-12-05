"""Host safety guards, EVAL leakage firewall, and g148 Parquet exporter.

Enforces §0 Safety Charter of GPU_HANDOFF_5060TI_V100_PLAYBOOK.md:
- Never touches VPN, routing, or any process other than os.getpid().
- Lowers self priority to BELOW_NORMAL_PRIORITY_CLASS on shared Windows hosts.
- Bounds CPU thread pools, CUDA per-process memory fraction, and self RSS.
- Enforces zero feed_id and zero logged-in user_id (>0) overlap against sealed EVAL.
- Exports strict g148 ZSTD Parquet (feed_id:int32, item_id:int32, score:float32) + SHA256SUMS.txt.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import operator
import os
from pathlib import Path
import sys
import threading
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import numpy as np
import torch

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def _try_enable_local_arrow_overlay() -> None:
    """Allow standalone runs with an optional local package overlay (`./.pyoverlay`) to resolve polars/pyarrow."""
    try:
        import polars  # noqa: F401
        return
    except ImportError:
        pass

    fedos_py = Path(__file__).resolve().parent / ".pyoverlay"
    if fedos_py.is_dir():
        fp_str = str(fedos_py)
        if fp_str not in sys.path:
            sys.path.insert(0, fp_str)
        try:
            import polars  # noqa: F401
            return
        except ImportError:
            pass

    try:
        import pyarrow  # noqa: F401
        return
    except ImportError:
        pass

    if sys.version_info[:2] == (3, 11):
        for anc in Path(__file__).resolve().parents:
            candidate = anc / ".venv" / "Lib" / "site-packages"
            if candidate.is_dir():
                cand_str = str(candidate)
                if cand_str not in sys.path:
                    sys.path.append(cand_str)
                break


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_current_rss_bytes(*, peak: bool = False) -> int:
    """Return current (or peak) resident working set bytes for os.getpid() without external deps."""
    try:
        import psutil  # type: ignore

        info = psutil.Process(os.getpid()).memory_info()
        if peak and hasattr(info, "peak_wset"):
            return int(info.peak_wset)
        return int(info.rss)
    except ImportError:
        pass

    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_proc = kernel32.GetCurrentProcess
        get_proc.argtypes = []
        get_proc.restype = wintypes.HANDLE
        handle = get_proc()

        counters = _PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        ok = fn(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return int(counters.PeakWorkingSetSize if peak else counters.WorkingSetSize)
        err = ctypes.get_last_error()
        raise OSError(f"GetProcessMemoryInfo failed on Windows (winerror={err})")

    statm = Path("/proc/self/statm")
    if statm.is_file():
        parts = statm.read_text(encoding="ascii").split()
        resident_pages = int(parts[1])
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        if peak:
            status_path = Path("/proc/self/status")
            if status_path.is_file():
                for line in status_path.read_text(encoding="ascii").splitlines():
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
        return resident_pages * page_size

    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru * (1 if sys.platform == "darwin" else 1024))


def _set_windows_below_normal_priority() -> bool:
    """Lower ONLY the current process priority to BELOW_NORMAL_PRIORITY_CLASS (0x4000)."""
    if sys.platform != "win32":
        return False
    try:
        import psutil  # type: ignore

        psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        return True
    except ImportError:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_proc = kernel32.GetCurrentProcess
        get_proc.argtypes = []
        get_proc.restype = wintypes.HANDLE
        set_prio = kernel32.SetPriorityClass
        set_prio.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        set_prio.restype = wintypes.BOOL
        ok = bool(set_prio(get_proc(), BELOW_NORMAL_PRIORITY_CLASS))
        return ok


@dataclass
class SafetyHandle:
    """Handle to inspect or cleanly stop the in-process self-RSS & cgroup v2 watchdog."""

    pid: int
    max_rss_gib: float
    vram_fraction: float
    num_threads: int
    priority_lowered: bool
    cuda_fraction_applied: bool
    stop_event: threading.Event
    watchdog_thread: threading.Thread
    cgroup_mem_gib: float | None = None
    cgroup_vcpus: int | None = None
    pressure_event: threading.Event | None = None

    def is_memory_pressured(self) -> bool:
        return bool(self.pressure_event is not None and self.pressure_event.is_set())

    def stop(self, timeout: float = 2.0) -> None:
        self.stop_event.set()
        if self.watchdog_thread.is_alive():
            self.watchdog_thread.join(timeout=timeout)


def resolve_linux_process_cgroup_v2_dir(
    cgroup_mount: str | Path = "/sys/fs/cgroup",
    proc_cgroup_path: str | Path = "/proc/self/cgroup",
) -> Path:
    """Resolve `os.getpid()`'s nested cgroup v2 directory from `/proc/self/cgroup` (`0::<relpath>`),
    falling back safely to `cgroup_mount` if `/proc/self/cgroup` is absent or unreadable (`Sol P1-1`).
    """
    mount = Path(cgroup_mount)
    try:
        proc_cg = Path(proc_cgroup_path)
        if proc_cg.is_file():
            for line in proc_cg.read_text(encoding="utf-8").splitlines():
                if line.startswith("0::"):
                    rel = line.split("::", 1)[1].strip().lstrip("/")
                    if rel and ".." not in Path(rel).parts:
                        cand = mount / rel
                        try:
                            if (cand / "memory.current").is_file() or (cand / "memory.max").is_file():
                                return cand
                        except OSError:
                            pass
                    break
    except OSError:
        pass
    return mount


def detect_linux_cgroup_v2_limits(
    cgroup_root: str | Path = "/sys/fs/cgroup",
    *,
    mount_root: str | Path | None = None,
) -> tuple[float | None, int | None]:
    """Read Linux cgroup v2 `memory.max` (GiB) and `cpu.max` (vCPUs) safely across leaf & ancestor slices."""
    root = Path(cgroup_root)
    probe_dirs: list[Path] = [root]
    if mount_root is not None:
        try:
            m_res = Path(mount_root).resolve()
            cur = root.resolve()
            probe_dirs = [cur]
            while cur != m_res and m_res in cur.parents:
                cur = cur.parent
                probe_dirs.append(cur)
        except OSError:
            probe_dirs = [root]

    mem_gib: float | None = None
    vcpus: int | None = None

    for d in probe_dirs:
        mem_file = d / "memory.max"
        try:
            if mem_file.is_file():
                raw_mem = mem_file.read_text(encoding="utf-8").strip()
                if raw_mem and raw_mem != "max":
                    mem_bytes = int(raw_mem)
                    if mem_bytes > 0:
                        cand_gib = mem_bytes / float(1024**3)
                        mem_gib = cand_gib if mem_gib is None else min(mem_gib, cand_gib)
        except (OSError, ValueError):
            pass

        cpu_file = d / "cpu.max"
        try:
            if cpu_file.is_file():
                parts = cpu_file.read_text(encoding="utf-8").strip().split()
                if len(parts) >= 2 and parts[0] != "max":
                    quota = int(parts[0])
                    period = int(parts[1])
                    if quota > 0 and period > 0:
                        cand_vcpus = max(1, quota // period)
                        vcpus = cand_vcpus if vcpus is None else min(vcpus, cand_vcpus)
        except (OSError, ValueError):
            pass

    return mem_gib, vcpus


def read_linux_cgroup_v2_memory_usage_bytes(
    cgroup_root: str | Path = "/sys/fs/cgroup",
) -> int | None:
    """Sample cgroup v2 non-reclaimable working set (`memory.current - inactive_file`),
    guarding `Path.is_file()` against `OSError`/`PermissionError` and falling back to `current_bytes`
    if separately sampled `inactive_file > current_bytes` (`Sol P1-1`).
    """
    root = Path(cgroup_root)
    cur_file = root / "memory.current"
    try:
        if not cur_file.is_file():
            return None
        current_bytes = int(cur_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if current_bytes < 0:
        return None

    inactive_file = 0
    stat_file = root / "memory.stat"
    try:
        if stat_file.is_file():
            for line in stat_file.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] == "inactive_file":
                    inactive_file = max(0, int(parts[1]))
                    break
    except (OSError, ValueError):
        inactive_file = 0

    if inactive_file > current_bytes:
        return current_bytes
    return max(0, current_bytes - inactive_file)


def cuda_supports_native_bf16(
    device: torch.device | None = None,
    *,
    cuda_capability: tuple[int, int] | None = None,
    bf16_probe_fn: Callable[..., bool] | None = None,
) -> bool:
    """Return True ONLY when CUDA hardware supports native TensorCore BF16 (`sm_80+`, NOT `sm_70` emulation).

    On Tesla V100 (`sm_70`), `torch.cuda.is_bf16_supported()` returns `True` via software emulation
    (`2.3x` slower than FP32!), whereas `torch.cuda.is_bf16_supported(including_emulation=False)` is `False`.
    """
    if cuda_capability is not None:
        major, _minor = cuda_capability
    else:
        if not torch.cuda.is_available():
            return False
        dev = device if device is not None else torch.device("cuda:0")
        major, _minor = torch.cuda.get_device_capability(dev)

    if major < 8:
        return False

    probe = bf16_probe_fn if bf16_probe_fn is not None else (
        torch.cuda.is_bf16_supported if torch.cuda.is_available() else None
    )
    if probe is None:
        return True
    try:
        return bool(probe(including_emulation=False))
    except TypeError:
        return major >= 8


def apply_host_safety(
    max_rss_gib: float = 21.0,
    vram_fraction: float = 0.72,
    num_threads: int = 6,
    is_windows_shared_host: bool = True,
    *,
    poll_interval_sec: float = 1.0,
    on_pressure: Callable[[float], None] | None = None,
    on_exceed: Callable[[float], None] | None = None,
    cgroup_root: str | Path | None = None,
    proc_cgroup_path: str | Path = "/proc/self/cgroup",
) -> SafetyHandle:
    """Configure self-only CPU/RAM/VRAM limits (honoring Linux cgroup v2 hard caps) & start self-RSS watchdog.

    NEVER touches VPN, network config, or any PID other than ``os.getpid()``.
    """
    if max_rss_gib <= 0.0:
        raise ValueError(f"max_rss_gib must be positive, got {max_rss_gib}")
    if not (0.0 < vram_fraction <= 1.0):
        raise ValueError(f"vram_fraction must be in (0, 1], got {vram_fraction}")
    if num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {num_threads}")

    cg_mount: Path | None = None
    if cgroup_root is not None:
        cg_root: Path | None = Path(cgroup_root)
    elif sys.platform.startswith("linux"):
        cg_mount = Path("/sys/fs/cgroup")
        cg_root = resolve_linux_process_cgroup_v2_dir(cg_mount, proc_cgroup_path=proc_cgroup_path)
    else:
        cg_root = None

    cg_mem_gib: float | None = None
    cg_vcpus: int | None = None
    eff_max_rss_gib = float(max_rss_gib)
    eff_threads = int(num_threads)

    if cg_root is not None:
        cg_mem_gib, cg_vcpus = detect_linux_cgroup_v2_limits(cg_root, mount_root=cg_mount)
        if cg_mem_gib is not None:
            # On `aio1` (`memory.max = 32.0 GiB`, `Swap=0B`), clamp `max_rss_gib <= min(24.0, 0.75 * memory.max)`.
            eff_max_rss_gib = min(eff_max_rss_gib, min(24.0, max(0.25, cg_mem_gib * 0.75)))
        if cg_vcpus is not None:
            # On `aio1` (`cpu.max = 8 vCPU`), clamp threads `<= 6` (never > 8!).
            eff_threads = max(1, min(eff_threads, min(6, cg_vcpus)))

    n_thr_str = str(eff_threads)
    for env_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    ):
        os.environ[env_var] = n_thr_str

    torch.set_num_threads(eff_threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, eff_threads // 2)))
    except RuntimeError:
        pass

    priority_lowered = False
    if is_windows_shared_host and sys.platform == "win32":
        priority_lowered = _set_windows_below_normal_priority()

    cuda_applied = False
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction), device=torch.cuda.current_device())
        cuda_applied = True

    my_pid = os.getpid()
    stop_event = threading.Event()
    pressure_event = threading.Event()
    gib = float(1024**3)
    limit_bytes = int(eff_max_rss_gib * gib)
    cg_cap_bytes = int(cg_mem_gib * gib) if cg_mem_gib is not None else 0

    def _watchdog_loop() -> None:
        while not stop_event.wait(timeout=max(0.05, float(poll_interval_sec))):
            if os.getpid() != my_pid:
                return
            try:
                rss_bytes = get_current_rss_bytes()
            except Exception:
                rss_bytes = 0
            try:
                cg_used = read_linux_cgroup_v2_memory_usage_bytes(cg_root) if cg_root is not None else None
            except Exception:
                cg_used = None

            # 1. Graceful pause signal on cgroup / RSS pressure (>= 0.90 * cap) BEFORE hard OOM kill!
            cg_pressured = cg_used is not None and cg_cap_bytes > 0 and cg_used >= int(0.90 * cg_cap_bytes)
            rss_pressured = cg_cap_bytes > 0 and rss_bytes >= int(0.90 * limit_bytes)
            if (cg_pressured or rss_pressured) and not pressure_event.is_set():
                pressure_event.set()
                used_gib = max(rss_bytes, cg_used or 0) / gib
                try:
                    sys.stderr.write(
                        f"[SAFETY_WATCHDOG] Memory pressure PID={my_pid} usage={used_gib:.3f} GiB (>=90% cap); "
                        f"requesting graceful checkpoint stop.\n"
                    )
                    sys.stderr.flush()
                except Exception:
                    pass
                if on_pressure is not None:
                    try:
                        on_pressure(used_gib)
                    except Exception:
                        pass

            # 2. Hard self-only abort at >= 0.98 * cgroup cap or > self max_rss_gib limit.
            cg_critical = cg_used is not None and cg_cap_bytes > 0 and cg_used >= int(0.98 * cg_cap_bytes)
            if cg_critical or rss_bytes > limit_bytes:
                used_gib = max(rss_bytes, cg_used or 0) / gib
                msg = (
                    f"[SAFETY_WATCHDOG] Self PID={my_pid} RSS/cgroup={used_gib:.3f} GiB exceeded "
                    f"cap (max_rss_gib={eff_max_rss_gib:.3f} GiB). Terminating ONLY self PID={my_pid}.\n"
                )
                try:
                    sys.stderr.write(msg)
                    sys.stderr.flush()
                except Exception:
                    pass
                if on_exceed is not None:
                    on_exceed(used_gib)
                    return
                os._exit(137)

    thread = threading.Thread(target=_watchdog_loop, name=f"self-rss-watchdog-{my_pid}", daemon=True)
    thread.start()
    return SafetyHandle(
        pid=my_pid,
        max_rss_gib=eff_max_rss_gib,
        vram_fraction=float(vram_fraction),
        num_threads=eff_threads,
        priority_lowered=priority_lowered,
        cuda_fraction_applied=cuda_applied,
        stop_event=stop_event,
        watchdog_thread=thread,
        cgroup_mem_gib=cg_mem_gib,
        cgroup_vcpus=cg_vcpus,
        pressure_event=pressure_event,
    )


def _as_1d_int64(arr: Sequence[int] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {out.shape}")
    if out.size == 0:
        return np.zeros(0, dtype=np.int64)
    if out.dtype.kind not in "iub":
        if not isinstance(arr, (list, tuple)):
            raise TypeError(f"{name} must have integer dtype, got {out.dtype}")
        # NumPy may infer float64 for a mix of signed and unsigned Python/NumPy integers.
        try:
            values = [operator.index(value) for value in arr]
            return np.asarray(values, dtype=np.int64)
        except TypeError as exc:
            raise TypeError(f"{name} must contain integers") from exc
        except OverflowError as exc:
            raise ValueError(f"{name} exceeds signed int64 range") from exc
    if out.dtype.kind == "u" and int(out.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} exceeds signed int64 range")
    return out.astype(np.int64, copy=False)


def assert_eval_firewall(
    train_feed_ids: Sequence[int] | np.ndarray | torch.Tensor,
    train_user_ids: Sequence[int] | np.ndarray | torch.Tensor,
    eval_feed_ids: Sequence[int] | np.ndarray | torch.Tensor,
    eval_user_ids: Sequence[int] | np.ndarray | torch.Tensor,
) -> dict[str, Any]:
    """Enforce zero EVAL feed overlap and zero logged-in user_id (> 0) overlap.

    Anonymous users (``user_id == 0``) carry no cross-feed user identity and are
    checked strictly by ``feed_id``.
    """
    tr_fids = _as_1d_int64(train_feed_ids, "train_feed_ids")
    tr_uids = _as_1d_int64(train_user_ids, "train_user_ids")
    ev_fids = _as_1d_int64(eval_feed_ids, "eval_feed_ids")
    ev_uids = _as_1d_int64(eval_user_ids, "eval_user_ids")

    if tr_fids.shape[0] != tr_uids.shape[0]:
        raise ValueError(
            f"train_feed_ids ({tr_fids.shape[0]}) and train_user_ids ({tr_uids.shape[0]}) length mismatch"
        )

    leaked_feeds = np.intersect1d(tr_fids, ev_fids)
    if leaked_feeds.size > 0:
        raise RuntimeError(
            f"EVAL firewall breach: {leaked_feeds.size} train feed_ids overlap sealed EVAL "
            f"(sample={leaked_feeds[:5].tolist()})"
        )

    tr_auth = tr_uids[tr_uids > 0]
    ev_auth = ev_uids[ev_uids > 0]
    leaked_users = np.intersect1d(tr_auth, ev_auth)
    if leaked_users.size > 0:
        raise RuntimeError(
            f"EVAL firewall breach: {leaked_users.size} logged-in train user_ids (>0) overlap sealed EVAL "
            f"(sample={leaked_users[:5].tolist()})"
        )

    return {
        "status": "CLEAN",
        "n_train_rows": int(tr_fids.shape[0]),
        "n_unique_train_feeds": int(np.unique(tr_fids).size),
        "n_unique_train_auth_users": int(np.unique(tr_auth).size),
    }


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def atomic_export_generation(
    directory: Path, prediction_names: Sequence[str], *, check_stop: Callable[[], None] = lambda: None,
):
    """Stage a generation and atomically select it with a single CURRENT pointer."""
    directory = directory.resolve()
    names = set(prediction_names)
    if not names or any(not name.endswith(".parquet") or Path(name).name != name for name in names):
        raise ValueError("Export needs prediction filenames within the generation")
    directory.mkdir(parents=True, exist_ok=True)
    generation = directory / f"run-{uuid4().hex}"
    with TemporaryDirectory(dir=directory, prefix=".staging-") as temp:
        workspace = Path(temp)
        staging = workspace / "generation"
        staging.mkdir()
        yield staging, generation
        receipt = "train_cutoff_receipt.json"
        sums = staging / "SHA256SUMS.txt"
        if {file.name for file in staging.iterdir()} != names | {receipt, sums.name}:
            raise ValueError("Incomplete export generation")
        checksums = {}
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, sep, filename = line.partition("  ")
            if not sep or filename not in names or filename in checksums or len(digest) != 64:
                raise ValueError("Invalid predictions checksum in export generation")
            checksums[filename] = digest
        if checksums.keys() != names:
            raise ValueError("Missing predictions checksum in export generation")
        for filename, digest in checksums.items():
            check_stop()
            if _sha256_file(staging / filename) != digest:
                raise ValueError(f"Export generation prediction SHA-256 mismatch: {filename}")
        checksums[receipt] = _sha256_file(staging / receipt)
        sums.write_bytes("".join(f"{sha}  {name}\n" for name, sha in sorted(checksums.items())).encode("utf-8"))
        for path in staging.iterdir():
            with path.open("rb+") as stream:
                os.fsync(stream.fileno())
        _sync_directory(staging)
        check_stop()
        staging.rename(generation)
        _sync_directory(directory)
        pointer = workspace / "CURRENT"
        with pointer.open("wb") as stream:
            stream.write((generation.name + "\n").encode("ascii"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pointer, directory / "CURRENT")
        _sync_directory(directory)


def export_g148_parquet(
    feed_ids: Sequence[int] | np.ndarray | torch.Tensor,
    item_ids: Sequence[int] | np.ndarray | torch.Tensor,
    scores: Sequence[float] | np.ndarray | torch.Tensor,
    out_parquet_path: str | Path,
    sha_path: str | Path | None = None,
    *,
    expected_rows: int | None = None,
    expected_feeds: int | None = None,
    max_constant_feeds: int | None = None,
) -> dict[str, Any]:
    """Validate, canonically sort `(feed_id, item_id)`, break within-feed Float32 ties,
    and atomically write a g148-compliant ZSTD Parquet + SHA256SUMS.txt."""
    fids_i64 = _as_1d_int64(feed_ids, "feed_ids")
    iids_i64 = _as_1d_int64(item_ids, "item_ids")
    if isinstance(scores, torch.Tensor):
        sc_raw = scores.detach().cpu().numpy()
    else:
        sc_raw = np.asarray(scores)

    if sc_raw.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {sc_raw.shape}")

    n = fids_i64.shape[0]
    if n == 0:
        raise ValueError("g148 export failed: empty prediction arrays")
    if iids_i64.shape[0] != n or sc_raw.shape[0] != n:
        raise ValueError(
            f"g148 length mismatch: feed_ids={n}, item_ids={iids_i64.shape[0]}, scores={sc_raw.shape[0]}"
        )

    i32_min, i32_max = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    if fids_i64.min() < i32_min or fids_i64.max() > i32_max:
        raise ValueError("g148 export failed: feed_ids exceed int32 range")
    if iids_i64.min() < i32_min or iids_i64.max() > i32_max:
        raise ValueError("g148 export failed: item_ids exceed int32 range")

    sc_f64 = sc_raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(sc_f64)):
        raise ValueError("g148 export failed: NaN or Inf detected in raw scores")
    sc_f32 = sc_f64.astype(np.float32, copy=True)
    if not np.all(np.isfinite(sc_f32)):
        raise ValueError("g148 export failed: Float32 overflow produced NaN or Inf in scores")

    fids_i32 = fids_i64.astype(np.int32, copy=False)
    iids_i32 = iids_i64.astype(np.int32, copy=False)

    # Canonical g148 / P19 key order: sort ascending by (feed_id, item_id).
    already_sorted = n <= 1 or bool(
        np.all(
            (fids_i32[1:] > fids_i32[:-1])
            | ((fids_i32[1:] == fids_i32[:-1]) & (iids_i32[1:] >= iids_i32[:-1]))
        )
    )
    if not already_sorted:
        order = np.lexsort((iids_i32, fids_i32))
        fids_i32 = fids_i32[order]
        iids_i32 = iids_i32[order]
        sc_f64 = sc_f64[order]
        sc_f32 = sc_f32[order]

    # Duplicate (feed_id, item_id) check on sorted keys (zero extra memory).
    if n > 1 and bool(np.any((fids_i32[1:] == fids_i32[:-1]) & (iids_i32[1:] == iids_i32[:-1]))):
        raise ValueError("g148 export failed: duplicate (feed_id, item_id) pair detected")

    boundaries = np.flatnonzero(fids_i32[1:] != fids_i32[:-1]) + 1
    starts = np.empty(boundaries.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = boundaries
    ends = np.empty_like(starts)
    ends[:-1] = boundaries
    ends[-1] = n
    n_feeds = int(starts.size)

    if expected_rows is not None and n != int(expected_rows):
        raise ValueError(f"g148 export failed: expected {expected_rows} rows, got {n}")
    if expected_feeds is not None and n_feeds != int(expected_feeds):
        raise ValueError(f"g148 export failed: expected {expected_feeds} feeds, got {n_feeds}")

    # Audit constant_feeds & deterministically break within-feed Float32 ties via 1-ULP stepping
    # ordered by (-raw_score_f64, item_id asc), leaving tie-free feeds 100% bit-identical.
    constant_feeds = 0
    n_multi_feeds = 0
    ties_broken_feeds = 0
    for a, b in zip(starts.tolist(), ends.tolist()):
        m_feed = b - a
        if m_feed <= 1:
            continue
        n_multi_feeds += 1
        sub_f32 = sc_f32[a:b]
        if float(sub_f32.min()) == float(sub_f32.max()):
            constant_feeds += 1
        if np.unique(sub_f32).size < m_feed:
            ties_broken_feeds += 1
            rank_ord = np.lexsort((iids_i32[a:b], -sc_f64[a:b]))
            s_ord = sub_f32[rank_ord].copy()
            for k in range(1, m_feed):
                if s_ord[k] >= s_ord[k - 1]:
                    s_ord[k] = np.nextafter(s_ord[k - 1], np.float32(-np.inf))
            if not np.all(np.isfinite(s_ord)):
                raise ValueError("g148 export failed: Float32 ULP tie-break underflowed to -Inf")
            sc_f32[a + rank_ord] = s_ord

    if n_multi_feeds > 0 and constant_feeds == n_multi_feeds:
        raise ValueError(
            f"g148 export failed: model collapsed ({constant_feeds}/{n_multi_feeds} multi-item feeds constant)"
        )
    if max_constant_feeds is not None and constant_feeds > int(max_constant_feeds):
        raise ValueError(
            f"g148 export failed: constant_feeds={constant_feeds} exceeds max_constant_feeds={max_constant_feeds}"
        )

    # Final post-condition: zero Float32 ties within every feed!
    feeds_with_ties = sum(
        1 for a, b in zip(starts.tolist(), ends.tolist()) if (b - a) > 1 and np.unique(sc_f32[a:b]).size < (b - a)
    )
    if feeds_with_ties != 0:
        raise RuntimeError(f"g148 export invariant violated: {feeds_with_ties} feeds still contain Float32 ties")

    out_path = Path(out_parquet_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")

    _try_enable_local_arrow_overlay()
    written = False
    try:
        import polars as pl  # type: ignore

        df = pl.DataFrame(
            {
                "feed_id": pl.Series("feed_id", fids_i32, dtype=pl.Int32),
                "item_id": pl.Series("item_id", iids_i32, dtype=pl.Int32),
                "score": pl.Series("score", sc_f32, dtype=pl.Float32),
            }
        )
        df.write_parquet(tmp_parquet, compression="zstd")
        del df
        written = True
    except ImportError:
        pass

    if not written:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        schema = pa.schema(
            [
                pa.field("feed_id", pa.int32(), nullable=False),
                pa.field("item_id", pa.int32(), nullable=False),
                pa.field("score", pa.float32(), nullable=False),
            ]
        )
        table = pa.Table.from_arrays(
            [
                pa.array(fids_i32, type=pa.int32()),
                pa.array(iids_i32, type=pa.int32()),
                pa.array(sc_f32, type=pa.float32()),
            ],
            schema=schema,
        )
        pq.write_table(table, tmp_parquet, compression="zstd")

    os.replace(tmp_parquet, out_path)
    digest = _sha256_file(out_path)

    resolved_sha = Path(sha_path) if sha_path is not None else (out_path.parent / "SHA256SUMS.txt")
    resolved_sha.parent.mkdir(parents=True, exist_ok=True)
    existing_entries: dict[str, str] = {}
    if resolved_sha.is_file():
        for line in resolved_sha.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                existing_entries[parts[1].strip()] = parts[0].strip()
    existing_entries[out_path.name] = digest

    tmp_sha = resolved_sha.with_name(f".{resolved_sha.name}.tmp.{os.getpid()}")
    content = "".join(f"{h}  {fname}\n" for fname, h in sorted(existing_entries.items()))
    tmp_sha.write_text(content, encoding="utf-8", newline="\n")
    os.replace(tmp_sha, resolved_sha)

    return {
        "parquet_path": str(out_path),
        "sha_path": str(resolved_sha),
        "sha256": digest,
        "n_rows": int(n),
        "n_feeds": n_feeds,
        "constant_feeds": int(constant_feeds),
        "ties_broken_feeds": int(ties_broken_feeds),
        "feeds_with_ties": 0,
    }
