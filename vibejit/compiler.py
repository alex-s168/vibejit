"""
Single SHA-256 cached Slang -> SPIR-V 1.6 compiler for vibejit.
Automatically uses a writable cache directory when running from a read-only Nix store.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent


def writable_dir(env_var: str, repo_rel: str, cwd_rel: str) -> Path:
    if os.environ.get(env_var):
        p = Path(os.environ[env_var])
        p.mkdir(parents=True, exist_ok=True)
        return p
    candidate = ROOT / repo_rel
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".vibejit_write_check"
        probe.touch()
        probe.unlink()
        return candidate
    except OSError:
        p = Path.cwd() / cwd_rel
        p.mkdir(parents=True, exist_ok=True)
        return p


SPV_CACHE_DIR = writable_dir("VIBEJIT_SPV_CACHE", "build/spv_cache", ".vibejit/spv_cache")
RESULTS_DIR = writable_dir("VIBEJIT_RESULTS_DIR", "results", ".vibejit/results")
STATE_DIR = writable_dir("VIBEJIT_STATE_DIR", "state", ".vibejit")


def compile_slang_to_spv(
    slang_src: str,
    entry: str = "main",
    profile: str = "spirv_1_6",
    opt_level: int = 3,
    extra_flags: Tuple[str, ...] = (),
) -> Tuple[bool, bytes, str, float]:
    """
    Compile Slang compute shader -> raw SPIR-V bytes with SHA-256 caching.
    Returns (ok, spv_bytes_or_empty, status_or_error, compile_ms).
    """
    t0 = time.perf_counter()
    slangc = shutil.which("slangc")
    if not slangc:
        return False, b"", "slangc not found in PATH", 0.0

    key = hashlib.sha256(f"{profile}:O{opt_level}:{entry}:{slang_src}".encode("utf-8")).hexdigest()[:24]
    cached_spv = SPV_CACHE_DIR / f"slang_{key}.spv"
    if cached_spv.exists():
        spv_bytes = cached_spv.read_bytes()
        try:
            spv_hash = hashlib.sha256(spv_bytes).hexdigest()[:24]
            by_spv = SPV_CACHE_DIR / f"by_spv_{spv_hash}.slang"
            if not by_spv.exists():
                by_spv.write_text(slang_src, encoding="utf-8")
        except OSError:
            pass
        return True, spv_bytes, "cache_hit", (time.perf_counter() - t0) * 1000.0

    with tempfile.TemporaryDirectory(prefix="vj_slang_") as td:
        tdir = Path(td)
        src_p = tdir / "kernel.slang"
        out_p = tdir / "kernel.spv"
        src_p.write_text(slang_src, encoding="utf-8")
        cmd = [
            slangc, str(src_p),
            "-target", "spirv",
            "-profile", profile,
            "-entry", entry,
            "-stage", "compute",
            f"-O{opt_level}",
            "-o", str(out_p),
            *extra_flags,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            return False, b"", (proc.stderr or proc.stdout).strip()[:1600], elapsed_ms
        spv_bytes = out_p.read_bytes()

    try:
        cached_spv.write_bytes(spv_bytes)
        spv_hash = hashlib.sha256(spv_bytes).hexdigest()[:24]
        (SPV_CACHE_DIR / f"by_spv_{spv_hash}.slang").write_text(slang_src, encoding="utf-8")
    except OSError:
        pass
    return True, spv_bytes, "ok", elapsed_ms


def lookup_slang_for_spv(spv_bytes: bytes) -> str:
    """Resolve Slang source from SPIR-V bytes across multiprocessing.Pool workers."""
    spv_hash = hashlib.sha256(spv_bytes).hexdigest()[:24]
    p = SPV_CACHE_DIR / f"by_spv_{spv_hash}.slang"
    if p.exists():
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            pass
    return ""


def save_meta_for_spv(spv_bytes: bytes, meta: Dict[str, Any]) -> None:
    spv_hash = hashlib.sha256(spv_bytes).hexdigest()[:24]
    try:
        (SPV_CACHE_DIR / f"by_spv_{spv_hash}.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    except OSError:
        pass


def lookup_meta_for_spv(spv_bytes: bytes) -> Dict[str, Any]:
    spv_hash = hashlib.sha256(spv_bytes).hexdigest()[:24]
    p = SPV_CACHE_DIR / f"by_spv_{spv_hash}.meta.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}
