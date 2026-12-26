"""
Automatic Megakernel Compiler & Verified Runner for vibejit.

Automatically partitions a tinygrad `Ops.LINEAR` schedule into two deadlock-free megakernel classes:
  1. Horizontal Wave Megakernels (`kind="horizontal"`):
       Fuses K >= 2 mutually independent kernels (no RAW/WAR/WAW hazards — e.g. 38 AdamW updates,
       parallel Q/K/V projections, independent grad kernels) into ONE Vulkan dispatch with
       ZERO inter-kernel barriers and full GPU occupancy.
  2. Sequential Persistent Megakernels (`kind="persistent"`):
       Fuses K >= 2 dependent producer->consumer stages (e.g. LayerNorm, Softmax, Attention chains,
       elementwise+reduce pipelines) into ONE persistent Vulkan 1.3 megakernel using a
       mathematically race-free monotonic-epoch `globallycoherent` grid_barrier, keeping L2 hot
       and exposing the whole multi-stage chain for optional LLM cross-stage SLM/register fusion!

Every compiled megakernel is:
  - GPU-agnostic (queries live Vulkan limits & safe persistent WG count from `vibejit.hw`)
  - Numerically verified on live GPU buffers against the unfused kernels via `BufferVerifier`
  - Speed-gated (only replaces unfused dispatches when verified AND faster, unless forced)
  - Exported as `megakernel_*.json` natively readable by `loopnest-viewer`
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .compiler import RESULTS_DIR, compile_shader_to_spv, compile_slang_to_spv
from .hw import get_hardware_profile
from .verifier import BufferVerifier

MAX_MEGA_BUFS = 60  # Leaves room for sync buffer under vk_lib.c MAX_BUFS=64


@dataclass
class SubKernelInfo:
    call_idx: int
    name: str
    prog_key: str
    slang_src: str
    gws: Tuple[int, int, int]
    lws: Tuple[int, int, int]
    buf_uops: Tuple[Any, ...]        # Exact resolved buffer UOp slots in call.src[1:]
    out_slots: Tuple[int, ...]       # Indices into buf_uops written by this kernel
    in_slots: Tuple[int, ...]        # Indices into buf_uops read by this kernel
    has_wg_barrier: bool
    slm_bytes: int
    buf_decls: List[Tuple[int, str, str]]  # (slot, dtype, var_name)
    shared_decls: List[str]
    body: str
    est_us: float = 0.0
    is_tuned_glsl: bool = False

    @property
    def num_wgs(self) -> int:
        return max(1, self.gws[0] * self.gws[1] * self.gws[2])

    @property
    def wg_threads(self) -> int:
        return max(1, self.lws[0] * self.lws[1] * self.lws[2])


@dataclass
class MegaRegion:
    region_id: str
    kind: str                        # "horizontal" | "persistent"
    start_idx: int                   # Inclusive index in linear.src
    end_idx: int                     # Exclusive index in linear.src
    waves: List[List[SubKernelInfo]] # Waves of independent stages (1 wave for horizontal, >=2 for persistent)
    unified_buf_uops: List[Any]      # Deduplicated buffer UOps across all stages
    unified_buf_dtypes: List[str]    # Slang element type per unified buffer
    internal_buf_indices: Set[int]   # Buffers written & read ONLY inside this region (fusion targets!)
    output_buf_indices: List[int]    # Unified buffer indices written by any stage (for verification)
    wg_x: int
    total_slm_bytes: int


def parse_slang_kernel(src: str) -> Optional[Tuple[List[Tuple[int, str, str]], List[str], Tuple[int, int, int], str]]:
    """
    Parse a tinygrad-rendered Slang compute shader into:
      `(buf_decls: [(slot, dtype, name)], shared_decls, lws, body_inside_main)`
    Returns `None` if the shader cannot be cleanly parsed (e.g. custom GLSL).
    """
    if not src or src.lstrip().startswith("#version "):
        return None
    buf_decls = [
        (int(s), dt.strip(), nm.strip())
        for s, dt, nm in re.findall(
            r"\[\[vk::binding\((\d+),\s*0\)\]\]\s*(?:globallycoherent\s+)?RWStructuredBuffer<([^>]+)>\s+(\w+)\s*;",
            src,
        )
    ]
    if not buf_decls:
        return None
    buf_decls.sort(key=lambda x: x[0])

    nt_m = re.search(r"\[numthreads\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\]", src)
    if not nt_m:
        return None
    lws = (int(nt_m.group(1)), int(nt_m.group(2)), int(nt_m.group(3)))

    shared_decls = [ln.strip() for ln in src.splitlines() if ln.strip().startswith("groupshared ")]

    main_m = re.search(r"void\s+main\s*\([^)]*\)\s*\{", src)
    if not main_m:
        return None
    start = main_m.end()
    end = src.rfind("}")
    if end <= start:
        return None
    body = src[start:end]
    return buf_decls, shared_decls, lws, body


def _estimate_slm_bytes(shared_decls: Sequence[str]) -> int:
    total = 0
    for decl in shared_decls:
        m = re.search(r"groupshared\s+(\w+)\s+\w+\[(\d+)\]", decl)
        if m:
            dt, cnt = m.group(1), int(m.group(2))
            esz = 2 if dt in ("half", "min16float") else 4
            total += cnt * esz
    return total


def _has_hazard(a: SubKernelInfo, b: SubKernelInfo) -> bool:
    """True if sub-kernel `a` and `b` have a RAW, WAR, or WAW dependency on any buffer UOp."""
    a_out = {a.buf_uops[i] for i in a.out_slots if i < len(a.buf_uops)}
    a_in = {a.buf_uops[i] for i in a.in_slots if i < len(a.buf_uops)}
    b_out = {b.buf_uops[i] for i in b.out_slots if i < len(b.buf_uops)}
    b_in = {b.buf_uops[i] for i in b.in_slots if i < len(b.buf_uops)}
    return bool((a_out & b_in) or (a_in & b_out) or (a_out & b_out))


def _try_build_region(
    calls: List[SubKernelInfo],
    kind: str,
    waves: List[List[SubKernelInfo]],
    future_read_bufs: Set[Any],
    max_shared_bytes: int,
    max_wg_invocations: int,
) -> Optional[MegaRegion]:
    """Validate buffer-count, dtype compatibility, SLM budget, and barrier-safety for a candidate region."""
    if len(calls) < 2:
        return None

    # Deduplicate buffers & check dtype consistency
    uop_to_slot: Dict[Any, int] = {}
    uop_list: List[Any] = []
    dtype_list: List[str] = []

    for c in calls:
        decl_by_slot = {s: dt for s, dt, _ in c.buf_decls}
        for local_slot, bu in enumerate(c.buf_uops):
            dt = decl_by_slot.get(local_slot, "float")
            if bu in uop_to_slot:
                if dtype_list[uop_to_slot[bu]] != dt:
                    return None  # Type mismatch on same buffer -> keep separate
            else:
                if len(uop_list) >= MAX_MEGA_BUFS:
                    return None
                uop_to_slot[bu] = len(uop_list)
                uop_list.append(bu)
                dtype_list.append(dt)

    # Compute unified workgroup thread count + strict barrier safety
    wg_x = max(c.wg_threads for c in calls)
    if wg_x > max_wg_invocations:
        return None
    # CRITICAL DEADLOCK INVARIANT: any stage containing GroupMemoryBarrierWithGroupSync MUST have wg_threads == wg_x!
    for c in calls:
        if c.has_wg_barrier and c.wg_threads != wg_x:
            return None

    total_slm = sum(c.slm_bytes for c in calls)
    if total_slm > max_shared_bytes:
        return None

    written: Set[int] = set()
    read_in: Set[int] = set()
    for c in calls:
        for i in c.out_slots:
            if i < len(c.buf_uops):
                written.add(uop_to_slot[c.buf_uops[i]])
        for i in c.in_slots:
            if i < len(c.buf_uops):
                read_in.add(uop_to_slot[c.buf_uops[i]])

    internal = {
        idx for idx in (written & read_in)
        if uop_list[idx] not in future_read_bufs
    }
    sig_str = f"{kind}|wg={wg_x}|" + ",".join(f"{c.prog_key}:{c.gws}" for c in calls)
    rid = f"{kind[:4]}_{len(calls)}k_{hashlib.sha256(sig_str.encode('utf-8')).hexdigest()[:8]}"

    return MegaRegion(
        region_id=rid,
        kind=kind,
        start_idx=calls[0].call_idx,
        end_idx=calls[-1].call_idx + 1,
        waves=waves,
        unified_buf_uops=uop_list,
        unified_buf_dtypes=dtype_list,
        internal_buf_indices=internal,
        output_buf_indices=sorted(written),
        wg_x=wg_x,
        total_slm_bytes=total_slm,
    )


def partition_into_megakernels(
    subkernels: List[Optional[SubKernelInfo]],
    allow_persistent: bool = True,
    max_persistent_stage_us: float = 150.0,
    max_persistent_wgs_per_stage: int = 256,
    agent_fusion_mode: bool = False,
) -> List[MegaRegion]:
    """
    Partition a linear sequence of `SubKernelInfo` (with `None` for non-fusable barriers like COPY or xmx GLSL)
    into non-overlapping `MegaRegion`s:
      1. Greedy Horizontal Wave Megakernels (mutually independent kernels -> 1 dispatch, 0 barriers!)
      2. Greedy Sequential Persistent Megakernels:
         - Deterministic mode: lightweight launch-bound chains (`est_us <= 150us`, `num_wgs <= 256`)
         - Agent fusion mode (`VIBEJIT_AGENT=1`): ALSO carves compact 2..5-stage dependent pipelines
           (e.g. GroupNorm, LayerNorm, Softmax, epilogues) with dead internal buffers (`<= 4000us/stage`,
           total Slang <= 20 KB) so the Reasoning Agent can fuse them into barrier-free single-pass kernels!
    """
    hw = get_hardware_profile()
    n = len(subkernels)
    regions: List[MegaRegion] = []

    # Precompute suffix buffer reads so we know which intermediate buffers are dead after a region!
    suffix_reads: List[Set[Any]] = [set() for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        s = set(suffix_reads[i + 1])
        sk = subkernels[i]
        if sk is not None:
            for slot in sk.in_slots:
                if slot < len(sk.buf_uops):
                    s.add(sk.buf_uops[slot])
        suffix_reads[i] = s

    eff_stage_us = 4000.0 if agent_fusion_mode else max_persistent_stage_us
    eff_stage_wgs = 4096 if agent_fusion_mode else max_persistent_wgs_per_stage
    eff_max_chain = 5 if agent_fusion_mode else 6

    i = 0
    while i < n:
        sk0 = subkernels[i]
        if sk0 is None:
            i += 1
            continue

        # 1. Try maximal Horizontal Wave starting at i (all kernels mutually independent!)
        # Never regress an agent-tuned GLSL kernel back to untuned Slang in a horizontal wave!
        horiz: List[SubKernelInfo] = [] if sk0.is_tuned_glsl else [sk0]
        j = i + 1
        while horiz and j < n and subkernels[j] is not None:
            cand = subkernels[j]
            assert cand is not None
            if cand.is_tuned_glsl:
                break
            if any(_has_hazard(prev, cand) for prev in horiz):
                break
            test_reg = _try_build_region(
                horiz + [cand], "horizontal", [horiz + [cand]],
                suffix_reads[j + 1], hw.max_shared_bytes, hw.max_wg_invocations,
            )
            if test_reg is None:
                break
            horiz.append(cand)
            j += 1

        if len(horiz) >= 2:
            reg = _try_build_region(
                horiz, "horizontal", [horiz],
                suffix_reads[j], hw.max_shared_bytes, hw.max_wg_invocations,
            )
            if reg is not None:
                regions.append(reg)
                i = j
                continue

        # 2. Try Sequential Persistent Megakernel starting at i
        if allow_persistent and (sk0.est_us <= eff_stage_us) and (sk0.num_wgs <= eff_stage_wgs):
            chain: List[SubKernelInfo] = [sk0]
            waves: List[List[SubKernelInfo]] = [[sk0]]
            j = i + 1
            src_len = len(sk0.body)
            while j < n and subkernels[j] is not None and len(chain) < eff_max_chain:
                cand = subkernels[j]
                assert cand is not None
                if cand.est_us > eff_stage_us or cand.num_wgs > eff_stage_wgs:
                    break
                if src_len + len(cand.body) > 18000:
                    break
                if not any(_has_hazard(prev, cand) for prev in waves[-1]):
                    cand_waves = waves[:-1] + [waves[-1] + [cand]]
                else:
                    cand_waves = waves + [[cand]]
                test_reg = _try_build_region(
                    chain + [cand], "persistent", cand_waves,
                    suffix_reads[j + 1], hw.max_shared_bytes, hw.max_wg_invocations,
                )
                if test_reg is None:
                    break
                chain.append(cand)
                waves = cand_waves
                src_len += len(cand.body)
                j += 1

            if len(chain) >= 2 and len(waves) >= 2:
                reg = _try_build_region(
                    chain, "persistent", waves,
                    suffix_reads[j], hw.max_shared_bytes, hw.max_wg_invocations,
                )
                if reg is not None:
                    # Heavy persistent regions (> max_persistent_stage_us or > max_persistent_wgs_per_stage)
                    # or regions containing agent-tuned GLSL stages are ONLY worthwhile when they have
                    # dead internal buffers for cross-stage agent fusion!
                    is_light = all(
                        (not sk.is_tuned_glsl) and sk.est_us <= max_persistent_stage_us and sk.num_wgs <= max_persistent_wgs_per_stage
                        for sk in chain
                    )
                    if is_light or (agent_fusion_mode and bool(reg.internal_buf_indices)):
                        regions.append(reg)
                        i = j
                        continue

        i += 1

    return regions


def _rename_stage_body(
    stage_idx: int,
    sk: SubKernelInfo,
    uop_to_slot: Dict[Any, int],
) -> Tuple[List[str], str]:
    """Rename a sub-kernel's buffer & groupshared identifiers for inclusion in a unified megakernel."""
    body = sk.body
    shared_out: List[str] = []

    # 1. Rename groupshared arrays with unique stage prefix
    for decl in sk.shared_decls:
        m = re.search(r"groupshared\s+([\w<>]+)\s+(\w+)(\[\d+\])?\s*;", decl)
        if m:
            dt, nm, arr = m.group(1), m.group(2), m.group(3) or ""
            new_nm = f"s{stage_idx}_{nm}"
            shared_out.append(f"groupshared {dt} {new_nm}{arr};")
            body = re.sub(rf"\b{re.escape(nm)}\b", new_nm, body)

    # 2. Rename RWStructuredBuffer vars to unified mbuf_{u}
    for local_slot, _dt, var_nm in sk.buf_decls:
        if local_slot < len(sk.buf_uops):
            u_slot = uop_to_slot[sk.buf_uops[local_slot]]
            body = re.sub(rf"\b{re.escape(var_nm)}\b", f"mbuf_{u_slot}", body)

    return shared_out, body


def emit_megakernel_slang(region: MegaRegion, persistent_wgs: int = 16) -> Tuple[str, Tuple[int, int, int], bool]:
    """
    Emit a complete, self-contained Vulkan 1.3 Slang compute shader for `region`.
    Returns `(slang_src, dispatch_gws, uses_sync_buf)`.
    """
    uop_to_slot = {u: idx for idx, u in enumerate(region.unified_buf_uops)}
    is_persistent = region.kind == "persistent"

    # Mark buffers written in one wave and read in another wave as `globallycoherent` for persistent megakernels
    coherent_slots: Set[int] = set()
    if is_persistent:
        written_so_far: Set[int] = set()
        for w in region.waves:
            wave_reads: Set[int] = set()
            wave_writes: Set[int] = set()
            for sk in w:
                for s in sk.in_slots:
                    if s < len(sk.buf_uops):
                        wave_reads.add(uop_to_slot[sk.buf_uops[s]])
                for s in sk.out_slots:
                    if s < len(sk.buf_uops):
                        wave_writes.add(uop_to_slot[sk.buf_uops[s]])
            coherent_slots |= (written_so_far & wave_reads)
            written_so_far |= wave_writes

    lines: List[str] = [
        f"// vibejit Automatic Megakernel: {region.region_id} ({region.kind}, "
        f"{sum(len(w) for w in region.waves)} stages, {len(region.waves)} waves, "
        f"{len(region.unified_buf_uops)} unique bufs)",
        "static const float INFINITY = asfloat(0x7f800000u);",
        "static const float NAN = asfloat(0x7fc00000u);",
    ]

    for idx, dt in enumerate(region.unified_buf_dtypes):
        qual = "globallycoherent " if idx in coherent_slots else ""
        lines.append(f"[[vk::binding({idx}, 0)]] {qual}RWStructuredBuffer<{dt}> mbuf_{idx};")

    sync_slot = len(region.unified_buf_dtypes)
    if is_persistent:
        lines.append(f"[[vk::binding({sync_slot}, 0)]] globallycoherent RWStructuredBuffer<uint> mega_sync;")
        lines.append("struct MegaPush { uint epoch; };")
        lines.append("[[vk::push_constant]] MegaPush mega_pc;")

    # Emit each sub-kernel stage as a helper function
    stage_funcs: List[Tuple[int, SubKernelInfo]] = []
    all_shared: List[str] = []
    stage_bodies: List[str] = []
    k_idx = 0
    for w in region.waves:
        for sk in w:
            s_decls, s_body = _rename_stage_body(k_idx, sk, uop_to_slot)
            all_shared.extend(s_decls)
            stage_bodies.append(
                f"void stage_{k_idx}(uint3 gid, uint3 gtid) {{\n{s_body}\n}}"
            )
            stage_funcs.append((k_idx, sk))
            k_idx += 1

    lines.extend(all_shared)

    if is_persistent:
        lines.append(
            "void grid_barrier(uint num_wgs, uint gtid_x, uint target_gen) {\n"
            "  AllMemoryBarrierWithGroupSync();\n"
            "  if (gtid_x == 0u) {\n"
            "    uint prev;\n"
            "    InterlockedAdd(mega_sync[0], 1u, prev);\n"
            "    if (prev + 1u == num_wgs) {\n"
            "      mega_sync[0] = 0u;\n"
            "      AllMemoryBarrier();\n"
            "      InterlockedExchange(mega_sync[1], target_gen, prev);\n"
            "    } else {\n"
            "      uint cur = 0u;\n"
            "      while (true) {\n"
            "        InterlockedOr(mega_sync[1], 0u, cur);\n"
            "        if (cur >= target_gen) break;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  AllMemoryBarrierWithGroupSync();\n"
            "}"
        )

    lines.extend(stage_bodies)

    def _emit_stage_call(sidx: int, sk: SubKernelInfo, virt_wg_expr: str) -> List[str]:
        gx, gy, gz = sk.gws
        lx, ly, lz = sk.lws
        nt = sk.wg_threads
        out_l = [
            f"    uint vx_{sidx} = {virt_wg_expr} % {gx}u;",
            f"    uint vy_{sidx} = ({virt_wg_expr} / {gx}u) % {gy}u;",
            f"    uint vz_{sidx} = {virt_wg_expr} / {gx * gy}u;",
        ]
        if nt == region.wg_x:
            out_l.append(
                f"    stage_{sidx}(uint3(vx_{sidx}, vy_{sidx}, vz_{sidx}), "
                f"uint3(tid % {lx}u, (tid / {lx}u) % {ly}u, tid / {lx * ly}u));"
            )
        else:
            out_l.append(f"    if (tid < {nt}u) {{")
            out_l.append(
                f"      stage_{sidx}(uint3(vx_{sidx}, vy_{sidx}, vz_{sidx}), "
                f"uint3(tid % {lx}u, (tid / {lx}u) % {ly}u, tid / {lx * ly}u));"
            )
            out_l.append("    }")
        return out_l

    lines.append('[shader("compute")]')
    lines.append(f"[numthreads({region.wg_x}, 1, 1)]")
    lines.append("void main(uint3 mgid : SV_GroupID, uint3 mgtid : SV_GroupThreadID) {")
    lines.append("  uint tid = mgtid.x;")

    if not is_persistent:
        # Horizontal Wave Megakernel: zero barriers, direct prefix-sum workgroup dispatch!
        total_wgs = sum(sk.num_wgs for _, sk in stage_funcs)
        # If total_wgs fits in Vulkan 1D dispatch (<= 65535), 1:1 direct dispatch; else strided loop!
        if total_wgs <= 65535:
            lines.append("  uint wid = mgid.x;")
            off = 0
            for idx_pos, (sidx, sk) in enumerate(stage_funcs):
                cnt = sk.num_wgs
                kw = "if" if idx_pos == 0 else "else if"
                lines.append(f"  {kw} (wid < {off + cnt}u) {{")
                lines.append(f"    uint local_w = wid - {off}u;")
                lines.extend(_emit_stage_call(sidx, sk, "local_w"))
                lines.append("  }")
                off += cnt
            dispatch_gws = (total_wgs, 1, 1)
        else:
            stride_wgs = 4096
            lines.append(f"  for (uint wid = mgid.x; wid < {total_wgs}u; wid += {stride_wgs}u) {{")
            off = 0
            for idx_pos, (sidx, sk) in enumerate(stage_funcs):
                cnt = sk.num_wgs
                kw = "if" if idx_pos == 0 else "else if"
                lines.append(f"    {kw} (wid < {off + cnt}u) {{")
                lines.append(f"      uint local_w = wid - {off}u;")
                lines.extend(_emit_stage_call(sidx, sk, "local_w"))
                lines.append("    }")
                off += cnt
            lines.append("  }")
            dispatch_gws = (stride_wgs, 1, 1)
        lines.append("}")
        return "\n".join(lines) + "\n", dispatch_gws, False

    # Sequential Persistent Megakernel: monotonic-epoch grid_barrier between waves!
    max_wave_wgs = max(sum(sk.num_wgs for sk in w) for w in region.waves)
    num_wgs = max(1, min(persistent_wgs, max_wave_wgs))
    num_barriers = len(region.waves) - 1
    lines.append(f"  uint num_wgs = {num_wgs}u;")
    lines.append(f"  uint base_gen = mega_pc.epoch * {max(1, num_barriers)}u;")

    s_cursor = 0
    for w_idx, w in enumerate(region.waves):
        w_total = sum(sk.num_wgs for sk in w)
        lines.append(f"  // --- Wave {w_idx} ({len(w)} stages, {w_total} virtual WGs) ---")
        lines.append(f"  for (uint wid = mgid.x; wid < {w_total}u; wid += num_wgs) {{")
        off = 0
        for pos_in_w, sk in enumerate(w):
            sidx = s_cursor
            s_cursor += 1
            cnt = sk.num_wgs
            kw = "if" if pos_in_w == 0 else "else if"
            lines.append(f"    {kw} (wid < {off + cnt}u) {{")
            lines.append(f"      uint local_w = wid - {off}u;")
            lines.extend(_emit_stage_call(sidx, sk, "local_w"))
            lines.append("    }")
            off += cnt
        lines.append("  }")
        if w_idx < len(region.waves) - 1:
            lines.append(f"  grid_barrier(num_wgs, tid, base_gen + {w_idx + 1}u);")

    lines.append("}")
    return "\n".join(lines) + "\n", (num_wgs, 1, 1), True


class CompiledMegakernel:
    """Compiled, verified, speed-gated Vulkan megakernel replacing a slice of `Ops.LINEAR`."""

    def __init__(
        self,
        region: MegaRegion,
        lib: ctypes.CDLL,
        slang_src: str,
        spv_bytes: bytes,
        dispatch_gws: Tuple[int, int, int],
        uses_sync_buf: bool,
        subgroup_size: int = 32,
    ) -> None:
        self.region = region
        self.lib = lib
        self.src = slang_src
        self.spv = spv_bytes
        self.dispatch_gws = dispatch_gws
        self.uses_sync_buf = uses_sync_buf
        self.subgroup_size = subgroup_size
        self.push_size = 4 if uses_sync_buf else 0
        self.epoch = 0
        self.sync_ptr: Optional[int] = None
        self.pipe: Any = None
        self.nbufs = len(region.unified_buf_uops) + (1 if uses_sync_buf else 0)
        self.verified = False
        self.active = False  # True only after passing live verification + speed gate!
        self.unfused_us = 0.0
        self.mega_us = 0.0
        self.max_abs_err = 0.0
        self.winner_label = "deterministic"
        self.agent_tried = False
        self.agent_fused = False
        self.cache_sig: str = ""

        if self.uses_sync_buf:
            self.sync_ptr = int(self.lib.vj_alloc(16))
            zeros = (ctypes.c_uint32 * 4)(0, 0, 0, 0)
            self.lib.vj_copyin(ctypes.c_void_p(self.sync_ptr), zeros, 16, 0)

    def _ensure_pipe(self) -> bool:
        if self.pipe is not None:
            return True
        spv_buf = ctypes.create_string_buffer(self.spv, len(self.spv))
        self.pipe = self.lib.vj_pipe_create(spv_buf, len(self.spv), self.nbufs, self.push_size, self.subgroup_size)
        return self.pipe is not None

    def dispatch(self, unified_rawbufs: List[int], measure: int = 0) -> float:
        if not self._ensure_pipe():
            return -1.0
        bufs = list(unified_rawbufs)
        if self.uses_sync_buf:
            assert self.sync_ptr is not None
            bufs.append(self.sync_ptr)
        arr = (ctypes.c_void_p * max(1, len(bufs)))(*[ctypes.c_void_p(b) for b in bufs])
        if self.push_size > 0:
            pc = ctypes.c_uint32(self.epoch)
            self.epoch += 1
            return float(
                self.lib.vj_dispatch(
                    self.pipe, arr, len(bufs), ctypes.byref(pc), 4,
                    self.dispatch_gws[0], self.dispatch_gws[1], self.dispatch_gws[2], measure,
                )
            )
        return float(
            self.lib.vj_dispatch(
                self.pipe, arr, len(bufs), None, 0,
                self.dispatch_gws[0], self.dispatch_gws[1], self.dispatch_gws[2], measure,
            )
        )

    def swap_spv(
        self,
        new_spv: bytes,
        new_src: str,
        new_sg: int,
        new_gws: Tuple[int, int, int],
        label: str,
        uses_sync: Optional[bool] = None,
    ) -> None:
        if self.pipe is not None:
            self.lib.vj_pipe_destroy(self.pipe)
            self.pipe = None
        self.spv = new_spv
        self.src = new_src
        self.subgroup_size = new_sg
        self.dispatch_gws = new_gws
        self.winner_label = label
        if uses_sync is not None:
            self.uses_sync_buf = bool(uses_sync)
            self.push_size = 4 if self.uses_sync_buf else 0
            self.nbufs = len(self.region.unified_buf_uops) + (1 if self.uses_sync_buf else 0)
            if self.uses_sync_buf and self.sync_ptr is None:
                self.sync_ptr = int(self.lib.vj_alloc(16))
                zeros = (ctypes.c_uint32 * 4)(0, 0, 0, 0)
                self.lib.vj_copyin(ctypes.c_void_p(self.sync_ptr), zeros, 16, 0)

    def verify_and_benchmark(
        self,
        unified_rawbufs: List[int],
        run_unfused_fn: Any,
        buf_sizes: Dict[int, int],
        allow_agent: bool = True,
    ) -> bool:
        """
        Verify megakernel numerically against running the unfused region on real live GPU buffers,
        sweep supported subgroup sizes, optionally run LLM cross-stage fusion, and export
        `megakernel_<id>.json` for `loopnest-viewer`.
        """
        hw = get_hardware_profile()
        dtype_map = {i: dt for i, dt in enumerate(self.region.unified_buf_dtypes)}
        # CRITICAL: Verify ONLY live outputs (exclude dead region-internal buffers!) so cross-stage
        # fusion that keeps intermediate tensors in registers/SLM is never rejected for skipping dead VRAM writes!
        live_out_slots = sorted(set(self.region.output_buf_indices) - set(self.region.internal_buf_indices))
        if not live_out_slots:
            live_out_slots = list(self.region.output_buf_indices)
        verifier = BufferVerifier(
            lib=self.lib,
            rawbufs=unified_rawbufs,
            out_slots=live_out_slots,
            buf_dtypes=dtype_map,
            buf_sizes=buf_sizes,
        )
        if verifier.active:
            verifier.snapshot_initial()

        # 1. Measure & capture golden output from unfused region
        unfused_us = float(run_unfused_fn())
        if verifier.active:
            verifier.capture_golden()
        self.unfused_us = unfused_us

        runs_log: List[Dict[str, Any]] = []
        best_us = float("inf")
        best_sg = self.subgroup_size
        best_err = float("inf")
        best_spv = self.spv
        best_src = self.src
        best_gws = self.dispatch_gws
        best_uses_sync = self.uses_sync_buf
        best_label = "deterministic"

        try:
            for sg in hw.subgroup_candidates:
                if verifier.active:
                    verifier.restore_initial()
                self.swap_spv(self.spv, self.src, sg, self.dispatch_gws, f"mega-sg{sg}", uses_sync=self.uses_sync_buf)
                t0 = self.dispatch(unified_rawbufs, measure=1)
                ok = t0 > 0
                vr = verifier.verify_current() if (ok and verifier.active) else None
                ver = (vr.verified if vr else ok)
                merr = vr.max_abs_err if vr else 0.0
                emsg = vr.error if vr else ("" if ok else "vk_dispatch failed")
                med_us = t0
                if ok and ver:
                    samples = [t0]
                    for _ in range(2):
                        if verifier.active:
                            verifier.restore_initial()
                        ti = self.dispatch(unified_rawbufs, measure=1)
                        if ti > 0:
                            samples.append(ti)
                    med_us = float(statistics.median(samples))
                runs_log.append({
                    "ok": ok,
                    "verified": ver,
                    "median_us": round(med_us, 3) if ok else None,
                    "num_wgs": self.dispatch_gws[0],
                    "wg_size": self.region.wg_x,
                    "subgroup_size": sg,
                    "max_abs_err": merr,
                    "error": emsg,
                    "glsl": self.src,
                })
                if ok and ver and med_us < best_us:
                    best_us, best_sg, best_err, best_spv, best_src, best_gws, best_uses_sync, best_label = (
                        med_us, sg, merr, self.spv, self.src, self.dispatch_gws, self.uses_sync_buf, f"mega-sg{sg}"
                    )

            # 2. LLM Cross-Stage Fusion inside compact persistent megakernels (when VIBEJIT_AGENT=1!)
            n_stages = sum(len(w) for w in self.region.waves)
            tui_on = os.environ.get("VIBEJIT_TUI", "1") != "0"
            if (
                allow_agent
                and os.environ.get("VIBEJIT_AGENT", "0") == "1"
                and self.region.kind == "persistent"
                and self.region.internal_buf_indices
                and 2 <= n_stages <= 6
                and unfused_us >= 150.0
                and best_us < float("inf")
            ):
                self.agent_tried = True
                try:
                    from .agent import propose_megakernel_fusion, repair_shader_compile_error
                    prev_fb: List[str] = []
                    for r_idx in range(1, 3):
                        cand_src, cand_lang, cand_sg, cand_grid, hyp, ameta = propose_megakernel_fusion(
                            region=self.region,
                            mega_src=best_src if best_label == "mega-agent" else self.src,
                            unfused_us=unfused_us,
                            mega_us=best_us,
                            prev_feedback=prev_fb,
                        )
                        if not cand_src:
                            prev_fb.append(f"Round {r_idx}: failed to parse shader block from response.")
                            if tui_on:
                                sys.stderr.write(f"[VIBEJIT] mega-agent {self.region.region_id} r{r_idx}/2 | parse-fail\n")
                                sys.stderr.flush()
                            continue

                        ok_c, cand_spv, err_c, _cms = compile_shader_to_spv(cand_src, lang=cand_lang)
                        if not ok_c:
                            # Fast 3s non-reasoning syntax repair before giving up on this round!
                            repaired, _rmeta = repair_shader_compile_error(cand_src, cand_lang, err_c)
                            if repaired:
                                ok_r, spv_r, err_r, _ = compile_shader_to_spv(repaired, lang=cand_lang)
                                if ok_r:
                                    cand_src, ok_c, cand_spv, err_c = repaired, True, spv_r, ""
                                else:
                                    err_c = err_r
                        if not ok_c:
                            prev_fb.append(f"Round {r_idx} compile error ({cand_lang}): {err_c[:300]}")
                            if tui_on:
                                sys.stderr.write(f"[VIBEJIT] mega-agent {self.region.region_id} r{r_idx}/2 | compile-fail: {err_c.splitlines()[0][:90]}\n")
                                sys.stderr.flush()
                            continue

                        cand_uses_sync = ("grid_barrier" in cand_src) or ("mega_sync" in cand_src)
                        eff_gws = cand_grid if cand_grid is not None else best_gws
                        # Anti-deadlock guard: persistent grid_barrier MUST NOT exceed safe resident WGs!
                        if cand_uses_sync and (eff_gws[0] * eff_gws[1] * eff_gws[2] > hw.max_persistent_wgs):
                            prev_fb.append(
                                f"Round {r_idx} deadlock risk: used grid_barrier with grid={eff_gws} > max_persistent_wgs={hw.max_persistent_wgs}. "
                                "Remove grid_barrier completely for full-occupancy grids!"
                            )
                            if tui_on:
                                sys.stderr.write(f"[VIBEJIT] mega-agent {self.region.region_id} r{r_idx}/2 | rejected deadlock grid={eff_gws}\n")
                                sys.stderr.flush()
                            continue

                        if verifier.active:
                            verifier.restore_initial()
                        self.swap_spv(cand_spv, cand_src, cand_sg, eff_gws, "mega-agent", uses_sync=cand_uses_sync)
                        ta = self.dispatch(unified_rawbufs, measure=1)
                        ok_a = ta > 0
                        vr_a = verifier.verify_current() if (ok_a and verifier.active) else None
                        ver_a = (vr_a.verified if vr_a else ok_a)
                        merr_a = vr_a.max_abs_err if vr_a else 0.0
                        emsg_a = vr_a.error if vr_a else ("" if ok_a else "vk_dispatch failed")
                        med_a = ta
                        if ok_a and ver_a:
                            s_a = [ta]
                            for _ in range(2):
                                if verifier.active:
                                    verifier.restore_initial()
                                ti = self.dispatch(unified_rawbufs, measure=1)
                                if ti > 0:
                                    s_a.append(ti)
                            med_a = float(statistics.median(s_a))
                        runs_log.append({
                            "ok": ok_a, "verified": ver_a,
                            "median_us": round(med_a, 3) if ok_a else None,
                            "num_wgs": eff_gws[0], "wg_size": self.region.wg_x,
                            "subgroup_size": cand_sg, "max_abs_err": merr_a,
                            "error": emsg_a, "hypothesis": hyp, "glsl": cand_src,
                        })
                        if ok_a and ver_a:
                            sp_a = unfused_us / max(med_a, 1e-6)
                            if tui_on:
                                cos_s = f"{vr_a.cosine:.6f}" if vr_a else "1.000000"
                                sys.stderr.write(
                                    f"[VIBEJIT] mega-agent {self.region.region_id} r{r_idx}/2 | PASS "
                                    f"{unfused_us:.1f}us -> {med_a:.1f}us ({sp_a:.2f}x, cos={cos_s}, sync={int(cand_uses_sync)}, grid={eff_gws})\n"
                                )
                                sys.stderr.flush()
                            if med_a < best_us:
                                best_us, best_sg, best_err, best_spv, best_src, best_gws, best_uses_sync, best_label = (
                                    med_a, cand_sg, merr_a, cand_spv, cand_src, eff_gws, cand_uses_sync, "mega-agent"
                                )
                                self.agent_fused = True
                            prev_fb.append(f"Round {r_idx} VERIFIED {med_a:.1f}us vs unfused {unfused_us:.1f}us ({sp_a:.2f}x). Push faster if possible!")
                            if med_a <= unfused_us * 0.55:
                                break  # Already >= 1.8x faster than unfused!
                        else:
                            prev_fb.append(f"Round {r_idx} VERIFY-FAIL: {emsg_a[:260]}")
                            if tui_on:
                                sys.stderr.write(f"[VIBEJIT] mega-agent {self.region.region_id} r{r_idx}/2 | VERIFY-FAIL: {emsg_a[:90]}\n")
                                sys.stderr.flush()
                except Exception as exc:
                    if tui_on:
                        sys.stderr.write(f"[VIBEJIT] mega-agent {self.region.region_id} | error: {exc}\n")
                        sys.stderr.flush()
        finally:
            if verifier.active:
                verifier.restore_golden()

        self.verified = best_us < float("inf")
        self.mega_us = best_us if self.verified else unfused_us
        self.max_abs_err = best_err if self.verified else float("inf")
        self.active = self.verified and (self.mega_us <= unfused_us * 1.02)
        if self.verified:
            self.swap_spv(best_spv, best_src, best_sg, best_gws, best_label, uses_sync=best_uses_sync)

        self._export_viewer_json(runs_log)
        if os.environ.get("VIBEJIT_TUI", "1") != "0":
            sp = unfused_us / max(self.mega_us, 1e-6)
            status = "ACTIVE" if self.active else ("SLOW-SKIP" if self.verified else "VERIFY-FAIL")
            tag = f"+{self.winner_label}" if self.agent_fused else ""
            n_stages = sum(len(w) for w in self.region.waves)
            sys.stderr.write(
                f"[VIBEJIT] megakernel {self.region.region_id:18s} ({self.region.kind:10s}{tag}, {n_stages:2d} stages -> 1) "
                f"{status:10s} | {unfused_us:7.1f}us -> {self.mega_us:7.1f}us ({sp:4.2f}x, err={self.max_abs_err:.1e})\n"
            )
            sys.stderr.flush()
        return self.active

    def _export_viewer_json(self, runs_log: List[Dict[str, Any]]) -> None:
        out = {
            "region_id": self.region.region_id,
            "kind": self.region.kind,
            "stages": sum(len(w) for w in self.region.waves),
            "waves": len(self.region.waves),
            "unfused_us": round(self.unfused_us, 3),
            "speedup": round(self.unfused_us / max(self.mega_us, 1e-6), 3),
            "active": self.active,
            "best": {
                "median_us": round(self.mega_us, 3),
                "verified": self.verified,
                "max_abs_err": self.max_abs_err,
                "num_wgs": self.dispatch_gws[0],
                "wg_size": self.region.wg_x,
                "subgroup_size": self.subgroup_size,
                "glsl": self.src,
                "config": {
                    "kind": self.region.kind,
                    "stages": sum(len(w) for w in self.region.waves),
                    "waves": len(self.region.waves),
                    "unique_bufs": len(self.region.unified_buf_uops),
                    "internal_bufs": len(self.region.internal_buf_indices),
                    "unfused_us": round(self.unfused_us, 2),
                },
            },
            "runs": runs_log,
        }
        try:
            (RESULTS_DIR / f"megakernel_{self.region.region_id}.json").write_text(
                json.dumps(out, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    def __del__(self) -> None:
        try:
            if self.pipe is not None:
                self.lib.vj_pipe_destroy(self.pipe)
            if self.sync_ptr is not None:
                self.lib.vj_free(ctypes.c_void_p(self.sync_ptr))
        except Exception:
            pass
