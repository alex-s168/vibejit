"""Persistent SHA-256 kernel optimization cache for VIBEJIT-CL (tinygrad TinyJit & BEAM)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT / "state" / "vibejit_cache"


def kernel_fingerprint(
    src: str,
    global_size: Any = None,
    local_size: Any = None,
    name: str = "",
    dtype_sig: str = "",
) -> str:
    """Stable content-addressed fingerprint for a tinygrad lowered kernel."""
    payload = json.dumps(
        {
            "name": name,
            "src": src,
            "gws": list(global_size) if global_size else None,
            "lws": list(local_size) if local_size else None,
            "dtypes": dtype_sig,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class VibeJitCache:
    """On-disk incremental cache so @TinyJit optimizes each unique kernel ONCE."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "index.json"
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._load_index()

    def _load_index(self) -> None:
        if self.index_path.exists():
            try:
                self._mem = json.loads(self.index_path.read_text(encoding="utf-8"))
            except Exception:
                self._mem = {}

    def _save_index(self) -> None:
        self.index_path.write_text(json.dumps(self._mem, indent=2), encoding="utf-8")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._mem.get(key)

    def put(self, key: str, entry: Dict[str, Any]) -> None:
        entry = dict(entry)
        entry["updated_at"] = time.time()
        self._mem[key] = entry
        (self.cache_dir / f"{key}.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
        self._save_index()

    def stats(self) -> Dict[str, Any]:
        hits = len(self._mem)
        improved = sum(1 for v in self._mem.values() if v.get("speedup", 1.0) > 1.01)
        return {"cached_kernels": hits, "improved_kernels": improved, "cache_dir": str(self.cache_dir)}
