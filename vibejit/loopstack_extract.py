"""
Extract a compact LoopStack / LoopNest IR summary directly from a Slang compute shader
so every `DEV=VIBEJIT-VK` kernel displays & optimizes through LoopStack IR — both in the
DeepSeek V4.1 Flash 1214 prompt AND in the Rust `egui` viewer's LoopStack IR tab!
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def extract_loopstack_ir(
    name: str,
    slang_src: str,
    gws: Tuple[int, int, int],
    subgroup_size: int = 32,
) -> Tuple[str, Dict[str, Any]]:
    """Parse bindings, threadgroup geometry, loops, reductions, and memory ops into LoopStack IR text."""
    bindings = re.findall(r"binding\((\d+),\s*\d+\)\]\s*RWStructuredBuffer<(\w+)>\s+(\w+)", slang_src)
    nt_m = re.search(r"numthreads\((\d+),\s*(\d+),\s*(\d+)\)", slang_src)
    lws = [int(nt_m.group(i)) for i in (1, 2, 3)] if nt_m else [1, 1, 1]
    loops = re.findall(r"for\s*\(\s*(?:int|uint)\s+(\w+)\s*=\s*([^;]+);\s*([^;]+);", slang_src)
    shared = re.findall(r"groupshared\s+[\w<>]+\s+(\w+(?:\[\d+\])?)", slang_src)
    has_wave = "WaveActive" in slang_src or "subgroup" in slang_src
    has_barrier = "GroupMemoryBarrierWithGroupSync" in slang_src or "barrier(" in slang_src
    has_coop = "CoopMat" in slang_src or "coopmat" in slang_src

    lines = [
        f"kernel @{name} // extracted from Slang compute kernel",
        f"  grid: {list(gws)} | wg: {lws} | sg: {subgroup_size}",
        "  dfg {",
    ]
    for slot, ty, bname in bindings:
        lines.append(f"    %{bname} = buffer(slot={slot}, dtype={ty})")
    if shared:
        lines.append(f"    // slm: {', '.join(shared)}")
    for var, init, cond in loops[:8]:
        lines.append(f"    for {var} in [{init.strip()} .. {cond.strip()}]")
    if has_wave:
        lines.append("    // op: subgroup/wave reduction")
    if has_coop:
        lines.append("    // op: XMX CoopMat DPAS")
    lines.append("  }")
    lines.append(
        f"  schedule {{ wg={tuple(lws)} sg={subgroup_size} "
        f"slm={int(bool(shared))} barrier={int(has_barrier)} wave={int(has_wave)} xmx={int(has_coop)} }}"
    )
    ir_text = "\n".join(lines)
    sched_dict = {
        "workgroup_size": lws,
        "subgroup_size": subgroup_size,
        "use_slm": bool(shared),
        "subgroup_reduce": has_wave,
        "use_coop_mat": has_coop,
        "loopstack_ir": ir_text,
    }
    return ir_text, sched_dict
