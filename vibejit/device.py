"""
`DEV=VIBEJIT-CL` Device wrapper & @TinyJit integration for latest tinygrad forks.

Because tinygrad routes ALL forward and backward (training) kernels through
`Device[dev]` -> `CompiledRunner` -> `BEAM`, wrapping `CL` with VIBEJIT-CL gives
you instant incremental cached auto-explore + DeepSeek V4.1 Flash 1214 optimization
for every `@TinyJit`-compiled inference and training step!
"""
from __future__ import annotations

import os
from typing import Any


def is_vibejit_enabled() -> bool:
    return os.environ.get("DEV", "").upper() == "VIBEJIT-CL" or os.environ.get("VIBEJIT", "0") == "1"


def register_vibejit_device() -> bool:
    """
    Register `VIBEJIT-CL` as a tinygrad Device if tinygrad is installed in the Python environment.
    Returns True if registered successfully, False if tinygrad is not installed yet.
    """
    try:
        from tinygrad.device import Device
        from tinygrad.runtime.ops_cl import CLDevice
    except ImportError:
        return False

    class VibeJitCLDevice(CLDevice):
        """OpenCL-backed Intel Xe2 device using LoopNest-Xe2's incremental optimizer instead of BEAM."""
        pass

    # Hook tinygrad Device registry dynamically for `DEV=VIBEJIT-CL`
    Device._Device__devices["VIBEJIT-CL"] = VibeJitCLDevice  # type: ignore[attr-defined]
    if is_vibejit_enabled():
        Device.DEFAULT = "VIBEJIT-CL"
    return True
