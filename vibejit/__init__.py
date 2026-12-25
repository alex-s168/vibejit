"""
vibejit: Native Vulkan 1.3 + Slang + LoopStack IR optimizer & tinygrad device (`DEV=VIBEJIT-VK`).
"""
from .ir import BufferSpec, LoopAxis, LoopNestSchedule, LoopStackIR, extract_loopstack_ir
from .compiler import compile_slang_to_spv
from .cache import VibeJitCache, kernel_fingerprint
from .agent import ALLOWED_MODEL, BUDGET_USD, call_agent, load_budget
from .optimizer import optimize_slang_kernel
from .device import is_vibejit_enabled, register_vibejit_device

__all__ = [
    "BufferSpec",
    "LoopAxis",
    "LoopNestSchedule",
    "LoopStackIR",
    "extract_loopstack_ir",
    "compile_slang_to_spv",
    "VibeJitCache",
    "kernel_fingerprint",
    "ALLOWED_MODEL",
    "BUDGET_USD",
    "call_agent",
    "load_budget",
    "optimize_slang_kernel",
    "is_vibejit_enabled",
    "register_vibejit_device",
]
