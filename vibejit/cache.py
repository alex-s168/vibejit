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
from typing import Any, Dict, Optional, Tuple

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


CACHE_SCHEMA_VERSION = 2  # v2: scale-aware L2/cosine verifier + dynamic-scaled coopmat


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

    def get_best_for_prog(self, prog_key: str, orig_gws: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return `(cache_key, entry)` for the FASTEST verified cached variant of `(prog_key, orig_gws)`."""
        if not prog_key:
            return None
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
            if spv_bytes is not None and meta.get("active"):
                tmp_spv = self.mega_dir / f".{sig}_{os.getpid()}.spv"
                tmp_spv.write_bytes(spv_bytes)
                tmp_spv.replace(self.mega_dir / f"{sig}.spv")
            tmp_j = self.mega_dir / f".{sig}_{os.getpid()}.json"
            tmp_j.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp_j.replace(self.mega_dir / f"{sig}.json")
        except OSError:
            pass

    def stats(self) -> Dict[str, Any]:
        hits = len(self._mem)
        improved = sum(1 for v in self._mem.values() if v.get("speedup", 1.0) > 1.02)
        megas = len(list(self.mega_dir.glob("*.json"))) if self.mega_dir.exists() else 0
        return {
            "cached_kernels": hits,
            "improved_kernels": improved,
            "cached_megakernels": megas,
            "cache_dir": str(self.cache_dir),
        }
