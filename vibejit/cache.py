"""
Persistent SHA-256 content-addressed cache for vibejit:
  - Per-kernel tuned SPIR-V + executable LoopNestSchedule + verification stats
  - Pre-split LoopNest FusionGraph plans (deterministic + agent directives)
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore[assignment]

from .compiler import STATE_DIR

_THREAD_LOCK = threading.RLock()


@contextmanager
def _locked_file(lock_path: Path, exclusive: bool = True) -> Iterator[None]:
    """Cross-thread + cross-process advisory file lock (`fcntl.flock` on POSIX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCK:
        fd = None
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH)
            yield
        finally:
            if fd is not None:
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _default_cache_dir() -> Path:
    if os.environ.get("VIBEJIT_CACHE_DIR"):
        p = Path(os.environ["VIBEJIT_CACHE_DIR"])
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = STATE_DIR / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


DEFAULT_CACHE_DIR = _default_cache_dir()


CACHE_SCHEMA_VERSION = 3  # v3: scale-aware L2/cosine verifier + dynamic-scaled coopmat + mixed batch-range splitting


def kernel_fingerprint(
    src_or_ast_key: str,
    global_size: Any = None,
    local_size: Any = None,
    name: str = "",
    dtype_sig: str = "",
) -> str:
    """Stable content-addressed fingerprint for a unique kernel."""
    payload = json.dumps(
        {
            "v": CACHE_SCHEMA_VERSION,
            "name": name,
            "src": src_or_ast_key,
            "gws": list(global_size) if global_size else None,
            "lws": list(local_size) if local_size else None,
            "mode": dtype_sig,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def megakernel_fingerprint(
    hw_name: str,
    sg: int,
    kind: str,
    wg_x: int,
    subkernel_sigs: Any,
) -> str:
    """Stable content-addressed fingerprint for a megakernel region."""
    payload = json.dumps(
        {
            "v": CACHE_SCHEMA_VERSION,
            "hw": hw_name,
            "sg": int(sg),
            "kind": kind,
            "wg_x": int(wg_x),
            "subs": list(subkernel_sigs),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class VibeJitCache:
    """On-disk incremental cache for tuned kernels, megakernels, and graph fusion plans."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fusion_dir = self.cache_dir / "fusion_plans"
        self.fusion_dir.mkdir(parents=True, exist_ok=True)
        self.mega_dir = self.cache_dir / "megakernels"
        self.mega_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "index.json"
        self.lock_path = self.cache_dir / ".cache.lock"
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._index_mtime_ns: int = -1
        self._load_index()

    def _read_disk_index_unlocked(self) -> Dict[str, Dict[str, Any]]:
        if self.index_path.exists():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def _load_index(self) -> None:
        try:
            with _locked_file(self.lock_path, exclusive=False):
                self._mem = self._read_disk_index_unlocked()
                try:
                    self._index_mtime_ns = self.index_path.stat().st_mtime_ns
                except OSError:
                    self._index_mtime_ns = -1
        except OSError:
            self._mem = {}

    def _maybe_reload_index(self) -> None:
        """Pick up entries written concurrently by other processes when index.json changes."""
        try:
            mtime = self.index_path.stat().st_mtime_ns
        except OSError:
            return
        if mtime != self._index_mtime_ns:
            self._load_index()

    def _save_index(self) -> None:
        try:
            with _locked_file(self.lock_path, exclusive=True):
                merged = self._read_disk_index_unlocked()
                merged.update(self._mem)
                _atomic_write_text(self.index_path, json.dumps(merged, indent=2))
                self._mem = merged
                try:
                    self._index_mtime_ns = self.index_path.stat().st_mtime_ns
                except OSError:
                    pass
        except OSError:
            pass

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        self._maybe_reload_index()
        if key in self._mem:
            return self._mem[key]
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                self._mem[key] = data
                return data
            except Exception:
                return None
        return None

    def get_best_for_prog(self, prog_key: str, orig_gws: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return `(cache_key, entry)` for the FASTEST verified cached variant of `(prog_key, orig_gws)`."""
        if not prog_key:
            return None
        self._maybe_reload_index()
        target_gws = list(orig_gws) if orig_gws is not None else None
        best_pair: Optional[Tuple[str, Dict[str, Any]]] = None
        best_us = float("inf")
        for k, v in self._mem.items():
            if not isinstance(v, dict) or not v.get("ok") or not v.get("verified", True):
                continue
            if int(v.get("cache_schema_v", 1)) < CACHE_SCHEMA_VERSION:
                continue
            if v.get("prog_key") != prog_key:
                continue
            if target_gws is not None and v.get("orig_gws") and list(v.get("orig_gws")) != target_gws:
                continue
            tu = v.get("best_us")
            if isinstance(tu, (int, float)) and 0 < tu < best_us:
                if (self.cache_dir / f"{k}.spv").exists():
                    best_us = float(tu)
                    best_pair = (k, v)
        return best_pair

    def put(self, key: str, entry: Dict[str, Any], spv_bytes: Optional[bytes] = None) -> None:
        entry = dict(entry)
        entry["cache_schema_v"] = CACHE_SCHEMA_VERSION
        entry["updated_at"] = time.time()
        try:
            # Write .spv before .json and index.json so concurrent readers never see a dangling entry
            if spv_bytes is not None:
                _atomic_write_bytes(self.cache_dir / f"{key}.spv", spv_bytes)
            _atomic_write_text(self.cache_dir / f"{key}.json", json.dumps(entry, indent=2))
            with _locked_file(self.lock_path, exclusive=True):
                merged = self._read_disk_index_unlocked()
                merged[key] = entry
                _atomic_write_text(self.index_path, json.dumps(merged, indent=2))
                self._mem = merged
                try:
                    self._index_mtime_ns = self.index_path.stat().st_mtime_ns
                except OSError:
                    pass
        except OSError:
            self._mem[key] = entry

    def load_spv(self, key: str) -> Optional[bytes]:
        p = self.cache_dir / f"{key}.spv"
        if p.exists():
            try:
                return p.read_bytes()
            except OSError:
                return None
        return None

    def get_fusion_plan(self, graph_hash: str) -> Optional[Dict[str, Any]]:
        p = self.fusion_dir / f"{graph_hash}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def put_fusion_plan(self, graph_hash: str, plan: Dict[str, Any]) -> None:
        try:
            _atomic_write_text(self.fusion_dir / f"{graph_hash}.json", json.dumps(plan, indent=2))
        except OSError:
            pass

    def get_megakernel(self, sig: str) -> Optional[Tuple[Dict[str, Any], Optional[bytes]]]:
        p = self.mega_dir / f"{sig}.json"
        if not p.exists():
            return None
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        spv_p = self.mega_dir / f"{sig}.spv"
        spv = None
        if meta.get("active"):
            if not spv_p.exists():
                return None
            try:
                spv = spv_p.read_bytes()
            except OSError:
                return None
        return meta, spv

    def put_megakernel(self, sig: str, meta: Dict[str, Any], spv_bytes: Optional[bytes] = None) -> None:
        meta = dict(meta)
        meta["updated_at"] = time.time()
        try:
            with _locked_file(self.lock_path, exclusive=True):
                if spv_bytes is not None and meta.get("active"):
                    _atomic_write_bytes(self.mega_dir / f"{sig}.spv", spv_bytes)
                _atomic_write_text(self.mega_dir / f"{sig}.json", json.dumps(meta, indent=2))
        except OSError:
            pass

    def stats(self) -> Dict[str, Any]:
        self._maybe_reload_index()
        hits = len(self._mem)
        improved = sum(1 for v in self._mem.values() if v.get("speedup", 1.0) > 1.02)
        megas = len(list(self.mega_dir.glob("*.json"))) if self.mega_dir.exists() else 0
        return {
            "cached_kernels": hits,
            "improved_kernels": improved,
            "cached_megakernels": megas,
            "cache_dir": str(self.cache_dir),
        }
