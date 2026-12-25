"""
Real LoopNest IR & Whole-Graph Fusion IR for vibejit.

Built directly from tinygrad UOps (NOT regex scraping of Slang!):
  1. Pre-split Graph IR (`StageNode`, `FusionGraph`):
       Represents the entire rangeified computation graph (`Ops.STAGE`, `Ops.RANGE`, `Ops.REDUCE`)
       BEFORE `split_kernels` freezes kernel boundaries. Groups repeated layers (e.g., 3x Attn
       blocks, 38x AdamW updates) into deduplicated structural templates for fusion planning.
  2. Per-Kernel LoopNest IR (`KernelLoopNest`, `LoopNestSchedule`):
       Built directly from tinygrad's `Ops.SINK` / `Scheduler` with real axis kinds
       (`GLOBAL`, `LOCAL`, `REDUCE`, `UPCAST`, `UNROLL`, `GROUP_REDUCE`), real buffer specs
       (slot, dtype, numel, r/w), real FLOPs & memory byte estimates, and an **executable**
       `LoopNestSchedule` that lowers directly via tinygrad `Opt(OptOps.*)` -> Slang -> SPIR-V.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class BufferSpec:
    slot: int
    name: str
    dtype: str
    numel: int = 0
    bytes_est: int = 0
    space: str = "global"   # global | slm | reg
    access: str = "r"       # r | w | rw


@dataclass
class LoopAxis:
    axis: int
    var: str
    size: int
    kind: str = "global"    # global | local | reduce | upcast | unroll | group_reduce | serial


@dataclass
class LoopNestSchedule:
    """Executable schedule lowered directly onto tinygrad's Scheduler + Vulkan subgroup control."""
    opts: List[Tuple[str, int, int]] = field(default_factory=list)  # e.g. [("LOCAL", 0, 16), ("UPCAST", 1, 4)]
    subgroup_size: int = 32
    workgroup_size: List[int] = field(default_factory=lambda: [1, 1, 1])
    grid_size: List[int] = field(default_factory=lambda: [1, 1, 1])
    use_slm: bool = False
    subgroup_reduce: bool = False
    use_xmx: bool = False
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        opt_s = ", ".join(f"{op}({ax},{amt})" for op, ax, amt in self.opts) if self.opts else "heuristic"
        return (
            f"schedule {{ grid={tuple(self.grid_size)} wg={tuple(self.workgroup_size)} "
            f"sg={self.subgroup_size} opts=[{opt_s}] slm={int(self.use_slm)} "
            f"wave={int(self.subgroup_reduce)} xmx={int(self.use_xmx)} }}"
        )


@dataclass
class StageNode:
    """One pre-split `Ops.STAGE` materialization point in the whole-graph rangeify LoopNest IR."""
    stage_id: int
    template_sig: str
    motif: str                 # matmul_or_conv | reduce | softmax_or_norm | elemwise | copy_or_view
    shape: Tuple[int, ...]
    numel: int
    dtype: str
    bytes_est: int
    addrspace: str             # GLOBAL | LOCAL
    removable: bool
    has_reduce: bool
    reduce_ops: List[str] = field(default_factory=list)
    reduce_numel: int = 1
    alu_ops: int = 0
    accessed_bufs: int = 0
    consumer_count: int = 0
    producers: List[int] = field(default_factory=list)
    consumers: List[int] = field(default_factory=list)
    fusible_inline: bool = False
    fusible_slm: bool = False
    slm_bytes_est: int = 0


@dataclass
class FusionTemplateGroup:
    """Deduplicated group of structurally identical `StageNode`s (e.g., 3x Attn blocks)."""
    template_sig: str
    motif: str
    stage_ids: List[int]
    count: int
    shape: Tuple[int, ...]
    numel: int
    bytes_per_stage: int
    total_bytes: int
    has_reduce: bool
    reduce_numel: int
    accessed_bufs: int
    consumer_count: int
    fusible_inline: bool
    fusible_slm: bool
    slm_bytes_est: int
    producer_motifs: List[str] = field(default_factory=list)
    consumer_motifs: List[str] = field(default_factory=list)


@dataclass
class FusionGraph:
    """Whole-step pre-split LoopNest IR graph used for deterministic + agent fusion BEFORE `split_kernels`."""
    graph_hash: str
    total_stages: int
    removable_stages: int
    stages: List[StageNode]
    templates: List[FusionTemplateGroup]

    def to_compact_text(self, max_templates: int = 30) -> str:
        """Compact, high-signal LoopNest Fusion IR representation for LLM agents & logs."""
        lines = [
            f"fusion_graph #{self.graph_hash} | stages={self.total_stages} "
            f"(removable={self.removable_stages}) | unique_templates={len(self.templates)}",
            "templates (sorted by total global traffic = count * bytes):",
        ]
        ranked = sorted(self.templates, key=lambda t: (t.total_bytes, t.count), reverse=True)
        for idx, t in enumerate(ranked[:max_templates], 1):
            flags = []
            if t.has_reduce:
                flags.append(f"reduce={t.reduce_numel}")
            if t.fusible_inline:
                flags.append("CAN_INLINE")
            if t.fusible_slm:
                flags.append(f"CAN_SLM({t.slm_bytes_est}B)")
            flag_s = " ".join(flags) if flags else "elemwise"
            mb = t.total_bytes / (1024.0 * 1024.0)
            lines.append(
                f"  T{idx:02d} sig={t.template_sig} x{t.count:<3d} motif={t.motif:15s} "
                f"shape={list(t.shape)} bufs={t.accessed_bufs} cons={t.consumer_count} "
                f"traffic={mb:6.2f}MB [{flag_s}] "
                f"in={t.producer_motifs[:3]} -> out={t.consumer_motifs[:3]}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_hash": self.graph_hash,
            "total_stages": self.total_stages,
            "removable_stages": self.removable_stages,
            "unique_templates": len(self.templates),
            "templates": [asdict(t) for t in self.templates[:50]],
        }


@dataclass
class KernelLoopNest:
    """Real per-kernel LoopNest IR extracted from tinygrad UOp AST (with Slang fallback)."""
    name: str
    ast_key: str = ""
    motif: str = "generic"
    grid: List[int] = field(default_factory=lambda: [1, 1, 1])
    buffers: List[BufferSpec] = field(default_factory=list)
    loops: List[LoopAxis] = field(default_factory=list)
    slm_allocs: List[str] = field(default_factory=list)
    ops: List[str] = field(default_factory=list)
    flops: float = 0.0
    bytes_moved: float = 0.0
    schedule: LoopNestSchedule = field(default_factory=LoopNestSchedule)

    def arithmetic_intensity(self) -> float:
        return self.flops / max(self.bytes_moved, 1.0)

    def workgroup_count(self) -> int:
        g = self.grid
        return max(1, int(g[0]) * int(g[1] if len(g) > 1 else 1) * int(g[2] if len(g) > 2 else 1))

    def threads_per_wg(self) -> int:
        w = self.schedule.workgroup_size
        return max(1, int(w[0]) * int(w[1] if len(w) > 1 else 1) * int(w[2] if len(w) > 2 else 1))

    def diagnosis(self, time_us: Optional[float] = None) -> str:
        """Compute concrete Intel Arc B580 (Xe2) hardware bottleneck diagnosis."""
        wgs = self.workgroup_count()
        thr = self.threads_per_wg()
        ai = self.arithmetic_intensity()
        parts = [f"wgs={wgs} (20 Xe2 cores)", f"wg_threads={thr}", f"AI={ai:.2f} F/B"]
        if wgs < 40:
            parts.append("LOW_OCCUPANCY(<2 WG/core)")
        if thr < 32:
            parts.append("UNDERFILLED_WAVE(<32 thr/WG)")
        if time_us and time_us > 0:
            sec = time_us * 1e-6
            gbs = (self.bytes_moved / sec) / 1e9 if self.bytes_moved > 0 else 0.0
            gf = (self.flops / sec) / 1e9 if self.flops > 0 else 0.0
            bw_sol = (gbs / 456.0) * 100.0
            comp_sol = (gf / 12600.0) * 100.0
            parts.append(f"BW={gbs:.1f}GB/s({bw_sol:.1f}% SOL)")
            parts.append(f"FP32={gf:.1f}GF/s({comp_sol:.1f}% SOL)")
            if ai < 12.0:
                parts.append("MEM_BOUND")
            else:
                parts.append("COMPUTE_BOUND")
        return " | ".join(parts)

    def to_text(self, time_us: Optional[float] = None) -> str:
        lines = [
            f"kernel @{self.name} [motif={self.motif}]",
            f"  grid={self.grid} | flops={self.flops:.0f} | bytes={self.bytes_moved:.0f} | {self.diagnosis(time_us)}",
            "  buffers {",
        ]
        for b in self.buffers:
            lines.append(
                f"    %{b.name} : {b.dtype} [slot={b.slot}, numel={b.numel}, "
                f"{b.bytes_est/1e6:.2f}MB, space={b.space}, {b.access}]"
            )
        lines.append("  }")
        if self.slm_allocs:
            lines.append(f"  slm {{ {', '.join(self.slm_allocs)} }}")
        if self.loops:
            lines.append("  loops {")
            for lp in self.loops[:16]:
                lines.append(f"    axis[{lp.axis}] {lp.var} : [0 .. {lp.size}) ({lp.kind})")
            lines.append("  }")
        if self.ops:
            lines.append(f"  ops {{ {', '.join(self.ops)} }}")
        lines.append(f"  {self.schedule.to_text()}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ast_key": self.ast_key,
            "motif": self.motif,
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


# Backwards-compatible alias
LoopStackIR = KernelLoopNest


def classify_uop_motif(uops: Sequence[Any]) -> str:
    """Classify a UOp subgraph into a clean ML kernel motif."""
    try:
        from tinygrad.uop.ops import Ops
    except ImportError:
        return "generic"
    ops_set = {u.op for u in uops}
    has_red = Ops.REDUCE in ops_set
    has_exp = Ops.EXP2 in ops_set
    has_sqrt = Ops.SQRT in ops_set
    has_mul = Ops.MUL in ops_set
    if has_red:
        if has_exp:
            return "softmax_or_attn"
        if has_sqrt:
            return "layernorm"
        if has_mul:
            return "matmul_or_conv"
        return "reduce"
    if has_exp or has_sqrt:
        return "elemwise_trans"
    return "elemwise"


def extract_kernel_loopnest_from_uop(
    name: str,
    ast_or_prg: Any,
    slang_src: str = "",
    grid: Tuple[int, int, int] = (1, 1, 1),
    local_size: Tuple[int, int, int] = (1, 1, 1),
    subgroup_size: int = 32,
    opts: Sequence[Tuple[str, int, int]] = (),
    outs: Sequence[int] = (),
    ins: Sequence[int] = (),
    flops: float = 0.0,
    bytes_moved: float = 0.0,
    ast_key: str = "",
) -> KernelLoopNest:
    """Build a REAL KernelLoopNest directly from tinygrad's Ops.SINK / Ops.PROGRAM UOp."""
    try:
        from tinygrad.uop.ops import Ops, AxisType, sym_infer
        from tinygrad.helpers import prod
    except ImportError:
        return extract_loopstack_ir(name, slang_src, grid, subgroup_size, flops, bytes_moved)

    sink = ast_or_prg
    if sink is not None and getattr(sink, "op", None) is Ops.PROGRAM:
        # Extract estimates, outs, ins from ProgramInfo if not passed
        pinfo = sink.arg
        if not outs and hasattr(pinfo, "outs"):
            outs = tuple(pinfo.outs)
        if not ins and hasattr(pinfo, "ins"):
            ins = tuple(pinfo.ins)
        if hasattr(sink.src[0], "arg") and getattr(sink.src[0].arg, "estimates", None) is not None:
            est = sink.src[0].arg.estimates
            try:
                if flops <= 0:
                    flops = float(sym_infer(est.ops, {}))
                if bytes_moved <= 0:
                    bytes_moved = float(sym_infer(est.mem, {}))
            except Exception:
                pass
        sink = sink.src[0]

    if sink is None:
        return extract_loopstack_ir(name, slang_src, grid, subgroup_size, flops, bytes_moved)

    nodes = list(sink.toposort())
    motif = classify_uop_motif(nodes)

    # Buffers from Ops.PARAM
    out_set = set(outs)
    in_set = set(ins)
    buffers: List[BufferSpec] = []
    seen_slots = set()
    for u in nodes:
        if u.op is Ops.PARAM and getattr(u.arg, "slot", -1) >= 0:
            slot = int(u.arg.slot)
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            numel = 0
            try:
                numel = int(u.max_numel())
            except Exception:
                pass
            itemsize = getattr(u.dtype, "itemsize", 4)
            acc = "rw" if (slot in out_set and slot in in_set) else ("w" if slot in out_set else "r")
            buffers.append(BufferSpec(
                slot=slot,
                name=f"data{slot}",
                dtype=str(u.dtype.name if hasattr(u.dtype, "name") else u.dtype),
                numel=numel,
                bytes_est=numel * itemsize,
                space="global",
                access=acc,
            ))
    buffers.sort(key=lambda b: b.slot)

    # Loops from Ops.RANGE and Ops.SPECIAL
    axis_kind_map = {
        AxisType.GLOBAL: "global",
        AxisType.LOCAL: "local",
        AxisType.REDUCE: "reduce",
        AxisType.UPCAST: "upcast",
        AxisType.UNROLL: "unroll",
        AxisType.GROUP_REDUCE: "group_reduce",
        AxisType.LOOP: "serial",
        AxisType.THREAD: "thread",
    }
    loops: List[LoopAxis] = []
    idx_counter = 0
    for u in nodes:
        if u.op is Ops.SPECIAL:
            sz = 1
            try:
                sz = int(u.src[0].ssimplify())
            except Exception:
                pass
            kind = "global" if str(u.arg).startswith("g") else "local"
            loops.append(LoopAxis(axis=idx_counter, var=str(u.arg), size=sz, kind=kind))
            idx_counter += 1
        elif u.op is Ops.RANGE:
            sz = 1
            try:
                sz = int(u.src[0].ssimplify())
            except Exception:
                pass
            at = u.arg[1] if isinstance(u.arg, tuple) and len(u.arg) > 1 else AxisType.LOOP
            kind = axis_kind_map.get(at, str(at).lower())
            loops.append(LoopAxis(axis=idx_counter, var=f"r{u.arg[0] if isinstance(u.arg, tuple) else idx_counter}", size=sz, kind=kind))
            idx_counter += 1

    # Ops summary
    ops: List[str] = []
    op_set = {u.op for u in nodes}
    if Ops.REDUCE in op_set:
        ops.append("reduce")
    if Ops.EXP2 in op_set:
        ops.append("exp2")
    if Ops.LOG2 in op_set:
        ops.append("log2")
    if Ops.SQRT in op_set:
        ops.append("sqrt")
    if Ops.BARRIER in op_set:
        ops.append("barrier")
    if Ops.WMMA in op_set:
        ops.append("xmx_dpas")

    slm_allocs = re.findall(r"groupshared\s+[\w<>]+\s+(\w+(?:\[\d+\])?)", slang_src) if slang_src else []
    has_wave = bool(slang_src and ("WaveActive" in slang_src or "subgroup" in slang_src))
    has_xmx = (Ops.WMMA in op_set) or bool(slang_src and ("CoopMat" in slang_src or "coopmat" in slang_src))

    lws = list(local_size)
    if slang_src and lws == [1, 1, 1]:
        nt_m = re.search(r"numthreads\((\d+),\s*(\d+),\s*(\d+)\)", slang_src)
        if nt_m:
            lws = [int(nt_m.group(i)) for i in (1, 2, 3)]

    sched = LoopNestSchedule(
        opts=list(opts),
        subgroup_size=subgroup_size,
        workgroup_size=lws,
        grid_size=list(grid),
        use_slm=bool(slm_allocs),
        subgroup_reduce=has_wave,
        use_xmx=has_xmx,
    )
    return KernelLoopNest(
        name=name,
        ast_key=ast_key,
        motif=motif,
        grid=list(grid),
        buffers=buffers,
        loops=loops,
        slm_allocs=slm_allocs,
        ops=ops,
        flops=flops,
        bytes_moved=bytes_moved,
        schedule=sched,
    )


def extract_loopstack_ir(
    name: str,
    slang_src: str,
    grid: Tuple[int, int, int],
    subgroup_size: int = 32,
    flops: float = 0.0,
    bytes_moved: float = 0.0,
) -> KernelLoopNest:
    """Fallback builder from rendered Slang when a UOp AST is not available."""
    raw_bufs = re.findall(r"binding\((\d+),\s*\d+\)\]\s*RWStructuredBuffer<(\w+)>\s+(\w+)", slang_src)
    buffers = [BufferSpec(slot=int(s), name=bn, dtype=dt, access="rw") for s, dt, bn in raw_bufs]
    nt_m = re.search(r"numthreads\((\d+),\s*(\d+),\s*(\d+)\)", slang_src)
    lws = [int(nt_m.group(i)) for i in (1, 2, 3)] if nt_m else [1, 1, 1]
    raw_loops = re.findall(r"for\s*\(\s*(?:int|uint)\s+(\w+)\s*=\s*[^;]+;\s*\w+\s*<\s*(\d+);", slang_src)
    loops = [LoopAxis(axis=i, var=v, size=int(sz), kind="reduce") for i, (v, sz) in enumerate(raw_loops)]
    slm_allocs = re.findall(r"groupshared\s+[\w<>]+\s+(\w+(?:\[\d+\])?)", slang_src)
    ops: List[str] = []
    if "WaveActive" in slang_src:
        ops.append("wave_reduce")
    if "CoopMat" in slang_src or "coopmat" in slang_src:
        ops.append("xmx_dpas")
    if "GroupMemoryBarrierWithGroupSync" in slang_src:
        ops.append("barrier")
    if "exp2(" in slang_src or "exp(" in slang_src:
        ops.append("exp")
    if "sqrt(" in slang_src:
        ops.append("sqrt")

    sched = LoopNestSchedule(
        subgroup_size=subgroup_size,
        workgroup_size=lws,
        grid_size=list(grid),
        use_slm=bool(slm_allocs),
        subgroup_reduce="WaveActive" in slang_src,
        use_xmx=("CoopMat" in slang_src or "coopmat" in slang_src),
    )
    return KernelLoopNest(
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
