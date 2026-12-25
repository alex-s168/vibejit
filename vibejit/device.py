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

_VIBEJIT_ACTIVE = False
_VIBEJIT_PREFIX = "VIBEJIT-"


def is_vibejit_enabled() -> bool:
    dev = os.environ.get("DEV", "").upper()
    return _VIBEJIT_ACTIVE or dev.startswith(_VIBEJIT_PREFIX) or os.environ.get("VIBEJIT", "0") == "1"


def register_vibejit_device() -> bool:
    """
    Register `VIBEJIT-CL`, `VIBEJIT-WEBGPU`, and `VIBEJIT-VK` in tinygrad.
    Aliases the underlying real backend after latching `_VIBEJIT_ACTIVE` so all
    tinygrad fast-paths (including buffer offsets) work identically.
    Note: tinygrad does not ship a native `ops_vk`; `VIBEJIT-VK` maps to `WEBGPU`
    (which runs on Vulkan/Mesa ANV via Dawn) when available, else `CL`.
    """
    global _VIBEJIT_ACTIVE
    dev_env = os.environ.get("DEV", "").upper()
    if is_vibejit_enabled():
        _VIBEJIT_ACTIVE = True
    try:
        from tinygrad.device import Device
        from tinygrad.helpers import DEV
    except ImportError:
        return False

    def _resolve_target(name: str) -> str:
        sub = name.split(":", 1)[0].upper()
        if sub == "VIBEJIT-WEBGPU":
            return "WEBGPU"
        if sub == "VIBEJIT-VK":
            return "VIBEJIT-VK"
        return "CL"

    for alias in ("VIBEJIT-CL", "VIBEJIT-WEBGPU", "VIBEJIT-VK"):
        if alias not in getattr(Device, "_devices", []):
            Device._devices.append(alias)

    dev_cls = type(Device)
    if not getattr(dev_cls, "_vibejit_patched", False):
        orig_get_class = dev_cls.get_class.__wrapped__ if hasattr(dev_cls.get_class, "__wrapped__") else dev_cls.get_class

        def _vibejit_get_class(self: Any, ix: str):
            base = ix.split(":", 1)[0].upper()
            if base == "VIBEJIT-VK":
                from .ops_vibejit_vk import build_vk_device_class
                return build_vk_device_class()
            if base.startswith(_VIBEJIT_PREFIX):
                return orig_get_class(self, _resolve_target(base))
            return orig_get_class(self, ix)

        dev_cls.get_class = _vibejit_get_class  # type: ignore[method-assign]
        dev_cls._vibejit_patched = True  # type: ignore[attr-defined]

    if dev_env.startswith(_VIBEJIT_PREFIX) and dev_env != "VIBEJIT-VK":
        target = _resolve_target(dev_env)
        _VIBEJIT_ACTIVE = True
        os.environ["DEV"] = target
        try:
            DEV.value = target
        except Exception:
            pass

    return True
