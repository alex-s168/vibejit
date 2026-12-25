"""
vibejit v2: Pre-split LoopNest IR Fusion + Universal VK_KHR_cooperative_matrix Lowering +
Automatic Horizontal/Persistent Megakernels + Verified Reasoning GPU Agent for `tinygrad` (`DEV=VIBEJIT-VK`).
"""
from .ir import (
    BufferSpec,
    FusionGraph,
    FusionTemplateGroup,
    KernelLoopNest,
    LoopAxis,
    LoopNestSchedule,
    LoopStackIR,
    StageNode,
    extract_kernel_loopnest_from_uop,
    extract_loopstack_ir,
)
from .fusion import get_fusion_history, install_fusion_hook
from .profiler import GLOBAL_PROFILER, SessionProfiler
from .verifier import BufferVerifier, VerifyResult
from .scheduler import ScheduleTrial, run_parametric_autotune
from .compiler import compile_glsl_to_spv, compile_shader_to_spv, compile_slang_to_spv
from .hw import HWProfile, get_hardware_profile, probe_hardware
from .cache import VibeJitCache, kernel_fingerprint
from .agent import ALLOWED_MODEL, BUDGET_USD, call_agent, load_budget, propose_fusion_plan, propose_kernel_rewrite
from .coopmat import ContractionSpec, emit_coopmat_glsl, extract_contraction, generate_coopmat_candidates
from .megakernel import CompiledMegakernel, MegaRegion, SubKernelInfo, emit_megakernel_slang, partition_into_megakernels
from .optimizer import optimize_hot_kernel, optimize_slang_kernel
from .device import is_vibejit_enabled, register_vibejit_device

__all__ = [
    "BufferSpec",
    "StageNode",
    "FusionTemplateGroup",
    "FusionGraph",
    "KernelLoopNest",
    "LoopAxis",
    "LoopNestSchedule",
    "LoopStackIR",
    "extract_kernel_loopnest_from_uop",
    "extract_loopstack_ir",
    "install_fusion_hook",
    "get_fusion_history",
    "GLOBAL_PROFILER",
    "SessionProfiler",
    "BufferVerifier",
    "VerifyResult",
    "ScheduleTrial",
    "run_parametric_autotune",
    "compile_slang_to_spv",
    "VibeJitCache",
    "kernel_fingerprint",
    "ALLOWED_MODEL",
    "BUDGET_USD",
    "call_agent",
    "load_budget",
    "propose_fusion_plan",
    "propose_kernel_rewrite",
    "optimize_hot_kernel",
    "optimize_slang_kernel",
    "is_vibejit_enabled",
    "register_vibejit_device",
]
