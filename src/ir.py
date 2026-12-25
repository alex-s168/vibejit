"""
LoopStack-inspired Tensor Algebra IR & LoopNest Schedule Specification.

Design goals (faithful to LoopStack / LoopNest + Xe2 Vulkan compute):
  1. Minimal, human- and LLM-readable DFG (Data Flow Graph) of tensor ops.
  2. Explicit LoopNest schedule separating *what* (IR math) from *how* (schedule):
     - loop order, tiling (workgroup / subgroup / SLM / register), unroll, vec_width
     - Intel Xe2 ANV levers: subgroup_size (16|32), slm_pad, subgroup_reduce,
       use_coop_mat (XMX 8x16x16 fp16->fp32 DPAS), online_softmax, fusion flags
  3. Serialization to/from compact LoopStack text IR and JSON so an LLM agent
     can inspect, reason about, and directly rewrite both IR and schedules.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TensorNode:
    name: str
    op: str  # INPUT, ADD, MUL, SILU, EXP, RSQRT, SUM, MAX, MATMUL, ROPE, SOFTMAX, EMBED, RESIDUAL_RMSNORM, FLASH_ATTN, ...
    inputs: List[str] = field(default_factory=list)
    axes: List[str] = field(default_factory=list)
    shape: List[int] = field(default_factory=list)
    reduce_axes: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)

    def to_loopstack_line(self) -> str:
        shape_s = ",".join(str(x) for x in self.shape)
        axes_s = ",".join(self.axes)
        if self.op == "INPUT":
            return f"%{self.name} = input([{axes_s}] : [{shape_s}])"
        ins = ", ".join(f"%{i}" for i in self.inputs)
        red = f" reduce=[{','.join(self.reduce_axes)}]" if self.reduce_axes else ""
        attr = f" {self.attrs}" if self.attrs else ""
        return f"%{self.name} = {self.op.lower()}({ins}) -> [{axes_s} : {shape_s}]{red}{attr}"


@dataclass
class LoopNestSchedule:
    """Explicit LoopNest schedule lowered to GLSL 460 compute on Intel Xe2 ANV."""
    # Execution geometry
    workgroup_size: List[int] = field(default_factory=lambda: [256, 1, 1])
    subgroup_size: int = 32  # 16 or 32 via VK_EXT_subgroup_size_control on Xe2 ANV
    # Tiling / Blocking
    tile_m: int = 16
    tile_n: int = 16
    tile_k: int = 16
    reg_tile_m: int = 1
    reg_tile_n: int = 1
    # Memory & Vectorization
    vec_width: int = 1  # 1, 2, or 4 (float/vec2/vec4 coalesced memory ops)
    use_slm: bool = False  # Promote tile/reduction scratch to shared memory (<= 48 KB)
    slm_pad: int = 0  # Padding floats to break Xe2 SLM bank conflicts (0, 1, 4)
    # Loop transforms
    unroll: int = 1  # 1, 2, 4, 8
    loop_order: List[str] = field(default_factory=list)
    # Reduction & Compute strategies
    subgroup_reduce: bool = True  # Use subgroupAdd / subgroupMax on Xe2
    use_coop_mat: bool = False  # Lower contraction to VK_KHR_cooperative_matrix (XMX 8x16x16 fp16->fp32)
    two_pass_reduce: bool = False  # Split reduction across workgroups when applicable
    items_per_thread: int = 1  # Elements processed per invocation (instruction-level parallelism)
    # Optional agent-written note explaining the transformation hypothesis
    rationale: str = ""
    # Optional custom GLSL source override (written by the LLM agent, always verified!)
    custom_glsl: Optional[str] = None
    custom_dispatch: Optional[List[int]] = None  # [gx, gy, gz]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoopNestSchedule":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)

    def to_loopnest_text(self) -> str:
        parts = [
            f"wg={tuple(self.workgroup_size)}",
            f"sg={self.subgroup_size}",
            f"tile=({self.tile_m},{self.tile_n},{self.tile_k})",
            f"reg=({self.reg_tile_m},{self.reg_tile_n})",
            f"vec={self.vec_width}",
            f"slm={int(self.use_slm)}(+{self.slm_pad})",
            f"unroll={self.unroll}",
            f"ipt={self.items_per_thread}",
            f"sg_red={int(self.subgroup_reduce)}",
            f"xmx={int(self.use_coop_mat)}",
        ]
        if self.loop_order:
            parts.append(f"order=[{','.join(self.loop_order)}]")
        if self.custom_glsl:
            parts.append("mode=agent_custom_glsl")
        return "schedule { " + " ".join(parts) + " }"


@dataclass
class LoopStackKernel:
    """A single compilable compute kernel in LoopStack IR."""
    name: str
    category: str  # norm, pos_emb, gemm, gemv, softmax, attention, activation, elementwise, gather
    description: str
    nodes: List[TensorNode]
    params: Dict[str, int]
    flops: float
    bytes_moved: float
    default_schedule: LoopNestSchedule
    atol: float = 1e-3
    rtol: float = 1e-3

    def to_loopstack_text(self, schedule: Optional[LoopNestSchedule] = None) -> str:
        lines = [
            f"kernel @{self.name} // {self.description}",
            f"  params: {self.params}",
            "  dfg {",
        ]
        for n in self.nodes:
            lines.append(f"    {n.to_loopstack_line()}")
        lines.append("  }")
        sched = schedule or self.default_schedule
        lines.append(f"  {sched.to_loopnest_text()}")
        return "\n".join(lines)


def validate_schedule(kernel: LoopStackKernel, sched: LoopNestSchedule, max_wg: int = 1024, max_slm: int = 49152) -> Tuple[bool, str]:
    """Validate basic LoopNest schedule legality against Xe2 hardware limits."""
    if len(sched.workgroup_size) != 3 or any(x <= 0 for x in sched.workgroup_size):
        return False, "workgroup_size must be 3 positive integers"
    total_inv = sched.workgroup_size[0] * sched.workgroup_size[1] * sched.workgroup_size[2]
    if total_inv > max_wg:
        return False, f"workgroup invocations {total_inv} > max {max_wg}"
    if sched.subgroup_size not in (0, 16, 32):
        return False, f"Xe2 ANV supports subgroup_size in (16, 32), got {sched.subgroup_size}"
    if sched.subgroup_size > 0 and total_inv % sched.subgroup_size != 0:
        return False, f"workgroup invocations {total_inv} not multiple of subgroup_size {sched.subgroup_size}"
    if sched.vec_width not in (1, 2, 4):
        return False, f"vec_width must be 1, 2, or 4, got {sched.vec_width}"
    if sched.unroll not in (1, 2, 4, 8):
        return False, f"unroll must be 1, 2, 4, or 8, got {sched.unroll}"
    if sched.slm_pad < 0 or sched.slm_pad > 8:
        return False, f"slm_pad must be in [0, 8], got {sched.slm_pad}"
    if sched.tile_m <= 0 or sched.tile_n <= 0 or sched.tile_k <= 0:
        return False, "tile dimensions must be positive"
    if sched.reg_tile_m <= 0 or sched.reg_tile_n <= 0:
        return False, "reg_tile dimensions must be positive"
    if sched.items_per_thread <= 0 or sched.items_per_thread > 16:
        return False, "items_per_thread must be in [1, 16]"

    # Estimate SLM footprint for tiled matmul
    if kernel.category == "gemm" and sched.use_slm and not sched.custom_glsl:
        slm_bytes = 4 * (
            sched.tile_m * (sched.tile_k + sched.slm_pad)
            + sched.tile_k * (sched.tile_n + sched.slm_pad)
        )
        if slm_bytes > max_slm:
            return False, f"estimated GEMM SLM {slm_bytes}B > max {max_slm}B"
    if kernel.category == "attention" and sched.use_slm and not sched.custom_glsl:
        d = kernel.params.get("D", 128)
        slm_bytes = 4 * (sched.tile_n * (d + sched.slm_pad) * 2 + sched.tile_m * sched.tile_n)
        if slm_bytes > max_slm:
            return False, f"estimated Attention SLM {slm_bytes}B > max {max_slm}B"
    return True, "ok"
