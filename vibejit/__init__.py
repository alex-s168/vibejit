"""
VIBEJIT-CL: Drop-in tinygrad Device & BEAM/TinyJit replacement backed by
LoopNest-Xe2's incremental cached auto-explore + DeepSeek V4.1 Flash 1214 agent pipeline.

Works for BOTH inference and training (forward + backward autograd kernels).
"""
from .cache import VibeJitCache, kernel_fingerprint
from .optimizer_hook import vibejit_optimize_program, vibejit_beam_replacement
from .device import register_vibejit_device, is_vibejit_enabled

__all__ = [
    "VibeJitCache",
    "kernel_fingerprint",
    "vibejit_optimize_program",
    "vibejit_beam_replacement",
    "register_vibejit_device",
    "is_vibejit_enabled",
]
