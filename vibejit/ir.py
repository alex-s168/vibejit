"""
Unified LoopStack IR & LoopNest Schedule Specification for vibejit.

Designed as the single source of truth shared between:
  - tinygrad UOp -> Slang lowering (VibeJitVKRenderer)
  - Automated schedule exploration (subgroup 16/32, tiling, SLM, vec, unroll)
  - DeepSeek V4.1 Flash 1214 agent (loop configs, kernel fusion, buffer planning, XMX DPAS)
  - Rust egui Optimization Graph Viewer (LoopStack IR & Schedule tab)
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class BufferSpec:
    slot: int
    name: str
    dtype: str
    space: str = "global"  # global | slm | reg
    access: str = "rw"     # r | w | rw
    bytes_est: int = 0


@dataclass
class LoopAxis:
    var: str
    start: str
    end: str
    kind: str = "parallel"  # parallel | reduce | tile | serial


@dataclass
class LoopNestSchedule:
    """Explicit schedule knobs lowered or rewritten on the target backend."""
    workgroup_size: List[int] = field(default_factory=lambda: [256, 1, 1])
    subgroup_size: int = 32       # 16 or 32 via VK_EXT_subgroup_size_control (Xe2 DPAS requires 16)
    tile_m: int = 16
    tile_n: int = 16
    tile_k: int = 16
    reg_tile_m: int = 1
    reg_tile_n: int = 1
    vec_width: int = 1            # 1 | 2 | 4
    unroll: int = 1               # 1 | 2 | 4 | 8
    use_slm: bool = False         # promote tiles/scratch to SLM (<= 48 KB on B580)
    slm_pad: int = 0              # bank-conflict padding
    subgroup_reduce: bool = False # WaveActiveSum / WaveActiveMax
    use_xmx: bool = False         # VK_KHR_cooperative_matrix (8x16x16 fp16->fp32 DPAS)
    fusion_group: str = ""        # reserved for multi-kernel fusion passes
    buffer_plan: Dict[str, str] = field(default_factory=dict)  # tensor -> global|slm|reg|l2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        parts = [
            f"wg={tuple(self.workgroup_size)}",
            f"sg={self.subgroup_size}",
            f"tile=({self.tile_m},{self.tile_n},{self.tile_k})",
            f"reg=({self.reg_tile_m},{self.reg_tile_n})",
            f"vec={self.vec_width}",
            f"unroll={self.unroll}",
            f"slm={int(self.use_slm)}(+{self.slm_pad})",
            f"wave={int(self.subgroup_reduce)}",
            f"xmx={int(self.use_xmx)}",
        ]
        if self.fusion_group:
            parts.append(f"fuse={self.fusion_group}")
        if self.buffer_plan:
            parts.append(f"bufs={self.buffer_plan}")
        return "schedule { " + " ".join(parts) + " }"


@dataclass
class LoopStackIR:
    """Compact, human- & LLM-editable LoopStack kernel IR."""
    name: str
    grid: List[int] = field(default_factory=lambda: [1, 1, 1])
    buffers: List[BufferSpec] = field(default_factory=list)
    loops: List[LoopAxis] = field(default_factory=list)
    slm_allocs: List[str] = field(default_factory=list)
    ops: List[str] = field(default_factory=list)
    flops: float = 0.0
    bytes_moved: float = 0.0
    schedule: LoopNestSchedule = field(default_factory=LoopNestSchedule)

    def to_text(self) -> str:
        lines = [
            f"kernel @{self.name}",
            f"  grid: {self.grid} | flops={self.flops:.0f} | bytes={self.bytes_moved:.0f}",
            "  buffers {",
        ]
        for b in self.buffers:
            lines.append(f"    %{b.name} : {b.dtype} [slot={b.slot}, space={b.space}, {b.access}]")
        lines.append("  }")
        if self.slm_allocs:
            lines.append(f"  slm {{ {', '.join(self.slm_allocs)} }}")
        if self.loops:
            lines.append("  loops {")
            for lp in self.loops[:10]:
                lines.append(f"    for {lp.var} in [{lp.start} .. {lp.end}] ({lp.kind})")
            lines.append("  }")
        if self.ops:
            lines.append(f"  ops {{ {', '.join(self.ops)} }}")
        lines.append(f"  {self.schedule.to_text()}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "grid": self.grid,
            "buffers": [asdict(b) for b in self.buffers],
            "loops": [asdict(l) for l in self.loops],
            "slm_allocs": self.slm_allocs,
            "ops": self.ops,
            "flops": self.flops,
            "bytes_moved": self.bytes_moved,
            "schedule": self.schedule.to_dict(),
            "loopstack_ir": self.to_text(),
        }


def extract_loopstack_ir(
    name: str,
    slang_src: str,
    grid: Tuple[int, int, int],
    subgroup_size: int = 32,
    flops: float = 0.0,
    bytes_moved: float = 0.0,
) -> LoopStackIR:
    """Build a unified LoopStackIR directly from a rendered Slang compute shader."""
    raw_bufs = re.findall(r"binding\((\d+),\s*\d+\)\]\s*RWStructuredBuffer<(\w+)>\s+(\w+)", slang_src)
    buffers = [BufferSpec(slot=int(s), name=bn, dtype=dt) for s, dt, bn in raw_bufs]

    nt_m = re.search(r"numthreads\((\d+),\s*(\d+),\s*(\d+)\)", slang_src)
    lws = [int(nt_m.group(i)) for i in (1, 2, 3)] if nt_m else [1, 1, 1]

    raw_loops = re.findall(r"for\s*\(\s*(?:int|uint)\s+(\w+)\s*=\s*([^;]+);\s*([^;]+);", slang_src)
    loops = [LoopAxis(var=v, start=st.strip(), end=cond.strip()) for v, st, cond in raw_loops]

    slm_allocs = re.findall(r"groupshared\s+[\w<>]+\s+(\w+(?:\[\d+\])?)", slang_src)
    has_wave = "WaveActive" in slang_src or "subgroup" in slang_src
    has_xmx = "CoopMat" in slang_src or "coopmat" in slang_src
    has_barrier = "GroupMemoryBarrierWithGroupSync" in slang_src or "barrier(" in slang_src

    ops: List[str] = []
    if has_wave:
        ops.append("wave_reduce")
    if has_xmx:
        ops.append("xmx_dpas")
    if has_barrier:
        ops.append("barrier")
    if "exp2(" in slang_src or "exp(" in slang_src:
        ops.append("exp")
    if "sqrt(" in slang_src:
        ops.append("sqrt")

    sched = LoopNestSchedule(
        workgroup_size=lws,
        subgroup_size=subgroup_size,
        use_slm=bool(slm_allocs),
        subgroup_reduce=has_wave,
        use_xmx=has_xmx,
    )
    return LoopStackIR(
        name=name,
        grid=list(grid),
        buffers=buffers,
        loops=loops,
        slm_allocs=slm_allocs,
        ops=ops,
        flops=flops,
        bytes_moved=bytes_moved,
        schedule=sched,
    )
