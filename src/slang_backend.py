"""
Slang -> SPIR-V Backend for LoopNest-Xe2 (Intel Arc B580 / Mesa ANV 26.3.2).

Uses the installed `slangc` (v2026.21-nixpkgs) with SHA-256 SPIR-V caching so
generics, `linalg::CoopMat`, `Ptr<T>`, and clean `uint4` vectorized loads compile
straight into our existing Vulkan 1.3 `build/vk_runner`!
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent


def _writable_spv_cache() -> Path:
    if os.environ.get("VIBEJIT_SPV_CACHE"):
        return Path(os.environ["VIBEJIT_SPV_CACHE"])
    candidate = ROOT / "build" / "spv_cache"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        return Path.cwd() / ".vibejit" / "spv_cache"


SPV_CACHE = _writable_spv_cache()


def find_slangc() -> Optional[str]:
    return shutil.which("slangc")


def compile_slang_to_spv(
    slang_src: str,
    spv_path: Path,
    entry: str = "main",
    slang_path: Optional[Path] = None,
    profile: str = "spirv_1_6",
    opt_level: int = 3,
    extra_flags: Tuple[str, ...] = (),
) -> Tuple[bool, str, float]:
    """
    Compile Slang compute shader -> SPIR-V with SHA-256 caching.
    Returns (ok, status_or_error, compile_ms).
    """
    t0 = time.perf_counter()
    slangc = find_slangc()
    if not slangc:
        return False, "slangc not found in PATH", 0.0

    if slang_path is None:
        slang_path = spv_path.with_suffix(".slang")
    slang_path.parent.mkdir(parents=True, exist_ok=True)
    slang_path.write_text(slang_src, encoding="utf-8")

    SPV_CACHE.mkdir(parents=True, exist_ok=True)
    cache_key = f"slang:{profile}:O{opt_level}:{entry}:{slang_src}"
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
    cached_spv = SPV_CACHE / f"slang_{digest}.spv"
    if cached_spv.exists():
        spv_path.write_bytes(cached_spv.read_bytes())
        return True, "cache_hit", (time.perf_counter() - t0) * 1000.0

    cmd = [
        slangc,
        str(slang_path),
        "-target", "spirv",
        "-profile", profile,
        "-entry", entry,
        "-stage", "compute",
        f"-O{opt_level}",
        "-o", str(spv_path),
        *extra_flags,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return False, err[:2000], elapsed_ms

    try:
        cached_spv.write_bytes(spv_path.read_bytes())
    except OSError:
        pass
    return True, "ok", elapsed_ms
