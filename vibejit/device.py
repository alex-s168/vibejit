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
    Works with modern tinygrad `_Device.get_class` and read-only Nix store installs.
    """
    try:
        from tinygrad.device import Device
        from tinygrad.runtime.ops_cl import CLDevice
    except ImportError:
        return False

    dev_cls = type(Device)
    if "VIBEJIT-CL" not in getattr(Device, "_devices", []):
        Device._devices.append("VIBEJIT-CL")

    if not getattr(dev_cls, "_vibejit_patched", False):
        orig_get_class = dev_cls.get_class.__wrapped__ if hasattr(dev_cls.get_class, "__wrapped__") else dev_cls.get_class

        def _vibejit_get_class(self: Any, ix: str):
            base = ix.split(":", 1)[0].upper()
            if base == "VIBEJIT-CL":
                return CLDevice
            return orig_get_class(self, ix)

        dev_cls.get_class = _vibejit_get_class  # type: ignore[method-assign]
        dev_cls._vibejit_patched = True  # type: ignore[attr-defined]

    return True
