"""
Persistent SHA-256 content-addressed cache for vibejit:
  - Per-kernel tuned SPIR-V + executable LoopNestSchedule + verification stats
  - Pre-split LoopNest FusionGraph plans (deterministic + agent directives)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .compiler import STATE_DIR


def _default_cache_dir() -> Path:
    if os.environ.get("VIBEJIT_CACHE_DIR"):
        p = Path(os.environ["VIBEJIT_CACHE_DIR"])
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = STATE_DIR / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


DEFAULT_CACHE_DIR = _default_cache_dir()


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
            "v": 2,
            "name": name,
            "src": src_or_ast_key,
            "gws": list(global_size) if global_size else None,
            "lws": list(local_size) if local_size else None,
            "mode": dtype_sig,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class VibeJitCache:
    """On-disk incremental cache for tuned kernels and graph fusion plans."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fusion_dir = self.cache_dir / "fusion_plans"
        self.fusion_dir.mkdir(parents=True, exist_ok=True)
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
        try:
            tmp = self.cache_dir / f".index_{os.getpid()}.json"
            tmp.write_text(json.dumps(self._mem, indent=2), encoding="utf-8")
            tmp.replace(self.index_path)
        except OSError:
            pass

    def get(self, key: str) -> Optional[Dict[str, Any]]:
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

    def put(self, key: str, entry: Dict[str, Any], spv_bytes: Optional[bytes] = None) -> None:
        entry = dict(entry)
        entry["updated_at"] = time.time()
        self._mem[key] = entry
        try:
            if spv_bytes is not None:
                tmp_spv = self.cache_dir / f".{key}_{os.getpid()}.spv"
                tmp_spv.write_bytes(spv_bytes)
                tmp_spv.replace(self.cache_dir / f"{key}.spv")
            tmp_j = self.cache_dir / f".{key}_{os.getpid()}.json"
            tmp_j.write_text(json.dumps(entry, indent=2), encoding="utf-8")
            tmp_j.replace(self.cache_dir / f"{key}.json")
            self._save_index()
        except OSError:
            pass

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
            p = self.fusion_dir / f"{graph_hash}.json"
            p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        except OSError:
            pass

    def stats(self) -> Dict[str, Any]:
        hits = len(self._mem)
        improved = sum(1 for v in self._mem.values() if v.get("speedup", 1.0) > 1.02)
        return {"cached_kernels": hits, "improved_kernels": improved, "cache_dir": str(self.cache_dir)}
