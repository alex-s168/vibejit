"""
Python wrapper around the compiled Vulkan Xe2 compute runner (build/vk_runner)
and Nix-store glslc/glslangValidator SPIR-V compiler.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VK_RUNNER = ROOT / "build" / "vk_runner"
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
GLSLC = Path("/nix/store/19rwnhag3gk7v23m3fmr16ghsixh12yv-shaderc-2026.1-bin/bin/glslc")
GLSLANG = Path("/nix/store/apvdjc9ircr0h7rghcghamj88wjpw2zl-glslang-16.6.0-bin/bin/glslangValidator")


def probe_gpu() -> Dict[str, Any]:
    out = subprocess.check_output([str(VK_RUNNER), "--probe"], text=True)
    return json.loads(out)


def compile_glsl_to_spv(glsl_src: str, spv_path: Path, shader_path: Optional[Path] = None) -> Tuple[bool, str, float]:
    """Compile GLSL 460 compute shader -> SPIR-V with SHA-256 cache. Returns (ok, err, compile_ms)."""
    t0 = time.perf_counter()
    if shader_path is None:
        shader_path = spv_path.with_suffix(".comp")
    shader_path.write_text(glsl_src, encoding="utf-8")

    SPV_CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(glsl_src.encode("utf-8")).hexdigest()[:24]
    cached_spv = SPV_CACHE / f"{digest}.spv"
    if cached_spv.exists():
        spv_path.write_bytes(cached_spv.read_bytes())
        return True, "cache_hit", (time.perf_counter() - t0) * 1000.0

    # Prefer glslc with Vulkan 1.3 target for subgroup/coopmat support
    if GLSLC.exists():
        cmd = [str(GLSLC), "--target-env=vulkan1.3", "-fshader-stage=comp", "-O", str(shader_path), "-o", str(spv_path)]
    elif GLSLANG.exists():
        cmd = [str(GLSLANG), "-V", "--target-env", "vulkan1.3", "-S", "comp", str(shader_path), "-o", str(spv_path)]
    else:
        return False, "No GLSL compiler found (glslc / glslangValidator)", 0.0

    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return False, err[:1500], elapsed_ms
    try:
        cached_spv.write_bytes(spv_path.read_bytes())
    except OSError:
        pass
    return True, "ok", elapsed_ms


def pack_push_constants(fmt: str, *values: Any) -> str:
    """Pack struct values to little-endian hex string for vk_runner --push."""
    return struct.pack(fmt, *values).hex()


def run_spv(
    spv_path: Path,
    grid: Tuple[int, int, int],
    buffers: List[Tuple[int, Optional[np.ndarray], bool]],
    subgroup_size: int = 32,
    push_hex: str = "",
    warmup: int = 5,
    iters: int = 20,
    timeout: int = 30,
) -> Tuple[bool, Dict[str, Any], List[Optional[np.ndarray]]]:
    """
    Execute a compiled SPIR-V compute shader on Intel Arc B580 via vk_runner.

    buffers: list of (byte_size, input_array_or_None, readback_bool)
    Returns: (ok, timing_or_error_dict, list_of_output_bytes_or_None)
    """
    with tempfile.TemporaryDirectory(prefix="ln_vk_") as td:
        tdir = Path(td)
        cmd = [
            str(VK_RUNNER),
            "--spv", str(spv_path),
            "--gx", str(int(grid[0])),
            "--gy", str(int(grid[1])),
            "--gz", str(int(grid[2])),
            "--subgroup", str(int(subgroup_size)),
            "--warmup", str(int(warmup)),
            "--iters", str(int(iters)),
        ]
        if push_hex:
            cmd.extend(["--push", push_hex])

        out_files: List[Optional[Tuple[Path, int]]] = []
        for idx, (nbytes, arr, want_out) in enumerate(buffers):
            in_spec = "-"
            if arr is not None:
                in_p = tdir / f"in_{idx}.bin"
                arr.tofile(in_p)
                in_spec = str(in_p)
            out_spec = "-"
            if want_out:
                out_p = tdir / f"out_{idx}.bin"
                out_spec = str(out_p)
                out_files.append((out_p, nbytes))
            else:
                out_files.append(None)
            cmd.extend(["--buf", f"{int(nbytes)}:{in_spec}:{out_spec}"])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, {"error": f"GPU dispatch timed out after {timeout}s"}, [None] * len(buffers)

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return False, {"error": err[:1500]}, [None] * len(buffers)

        try:
            stats = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception as e:
            return False, {"error": f"Bad vk_runner JSON: {e}; stdout={proc.stdout[:400]}"}, [None] * len(buffers)

        outputs: List[Optional[np.ndarray]] = []
        for entry in out_files:
            if entry is None:
                outputs.append(None)
            else:
                out_p, _ = entry
                outputs.append(np.fromfile(out_p, dtype=np.float32))
        return True, stats, outputs
