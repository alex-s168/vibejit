"""
Pre-split LoopNest IR Fusion Engine for vibejit.

Hooks tinygrad's `get_kernel_graph()` RIGHT BEFORE `split_kernels()` so kernel fusion,
SLM promotion, and low-occupancy Split-K happen on the unified whole-graph LoopNest IR
(`Ops.STAGE`, `Ops.RANGE`, `Ops.REDUCE`) instead of after 500+ kernels are already frozen.

Pipeline inside `get_kernel_graph(sink)`:
  1. Pre-rangeify Split-K (`vibejit_split_reduceop`):
       Detects heavy reductions with starved output parallelism (e.g., Conv weight-grad
       emitting only 8..48 workgroups) and splits their reduce axis for full GPU occupancy.
  2. Whole-Graph LoopNest `FusionGraph` Extraction (right after `run_rangeify`):
       Deduplicates structurally repeated stages (e.g., 3x Attn blocks -> 1 template).
  3. Deterministic + Agent-Guided `Ops.STAGE` Fusion:
       - Lifts tinygrad's conservative 3-buffer elementwise fusion cap up to `VIBEJIT_MAX_FUSE_BUFS`
         (default 12, well within Vulkan's 64 bindings) with recompute-cost guard.
       - Optional safe `AddrSpace.LOCAL` (SLM <= 32KB) promotion for producer-consumer reductions.
       - Optional LLM Agent Fusion Planner (`VIBEJIT_AGENT_FUSION=1` or `VIBEJIT_AGENT=1`) that
         reads the compact deduplicated `FusionGraph` and emits structured JSON directives
         (`fuse_inline`, `promote_slm`, `keep_global`) — cached per graph hash!
  4. Kernel Registry:
       Records every emitted pre-opt `Ops.SINK` kernel AST BEFORE `lower_and_compile`,
       giving the downstream parametric scheduler & verified agent exact UOp ASTs!
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .cache import VibeJitCache
from .compiler import RESULTS_DIR
from .ir import FusionGraph, FusionTemplateGroup, StageNode, classify_uop_motif

# Global registry mapping pre-opt & post-opt kernel AST keys -> metadata
_PREOPT_AST_BY_KEY: Dict[bytes, Any] = {}
_PREOPT_AST_BY_NAME: Dict[str, Any] = {}
_FUSION_HISTORY: List[Dict[str, Any]] = []
_HOOK_INSTALLED = False


def get_preopt_ast(key: Optional[bytes] = None, name: str = "") -> Any:
    if key is not None and key in _PREOPT_AST_BY_KEY:
        return _PREOPT_AST_BY_KEY[key]
    if name and name in _PREOPT_AST_BY_NAME:
        return _PREOPT_AST_BY_NAME[name]
    return None


def get_fusion_history() -> List[Dict[str, Any]]:
    return list(_FUSION_HISTORY)


def _stage_template_sig(stage: Any) -> Tuple[str, str, Dict[str, Any]]:
    """Compute a canonical structural signature & stats for an `Ops.STAGE` node."""
    from tinygrad.uop.ops import Ops
    from tinygrad.dtype import AddrSpace
    from tinygrad.helpers import prod, dedup

    src = stage.src[0]
    accessed_bufs: List[Any] = []
    reduces: List[Any] = []
    alu_ops = 0
    op_hist: Counter[str] = Counter()

    def _gate(x: Any) -> bool:
        nonlocal alu_ops
        if x.op is Ops.AFTER:
            accessed_bufs.append(x.buf_uop)
            return False
        if (x.op is Ops.STAGE and x.arg.addrspace == AddrSpace.GLOBAL) or x.op is Ops.MSTACK:
            accessed_bufs.append(x)
            return False
        if x.op is Ops.STORE:
            return False
        if x.op is Ops.PARAM:
            accessed_bufs.append(x)
        if x.op is Ops.REDUCE:
            reduces.append(x)
        op_hist[x.op.name] += 1
        if x.op not in (Ops.INDEX, Ops.RANGE, Ops.CONST, Ops.PARAM, Ops.LOAD, Ops.NOOP):
            alu_ops += 1
        return True

    nodes = list(src.toposort(gate=_gate))
    accessed_bufs = dedup(accessed_bufs)
    motif = classify_uop_motif(nodes)
    shape = tuple(int(s) if isinstance(s, int) else -1 for s in (stage.shape or ()))
    numel = int(prod(s for s in shape if s > 0)) if shape else 1
    itemsize = getattr(stage.dtype, "itemsize", 4)

    red_numel = 1
    red_ops: List[str] = []
    for r in reduces:
        red_ops.append(str(r.arg))
        for rs in r.src[1:]:
            if rs.op is Ops.RANGE:
                try:
                    red_numel *= max(1, int(rs.src[0].ssimplify()))
                except Exception:
                    pass

    # Check if any reduce touches a buffer/stage
    buf_in_reduce = False
    if reduces:
        from tinygrad.uop.ops import UOp
        def _bgate(x: Any) -> bool:
            nonlocal buf_in_reduce
            if x.op in (Ops.PARAM, Ops.STAGE, Ops.AFTER):
                buf_in_reduce = True
            return not buf_in_reduce
        UOp.sink(*[r.src[0] for r in reduces]).toposort(gate=_bgate)

    sig_payload = f"{motif}|{shape}|{stage.dtype}|r={red_numel}|b={len(accessed_bufs)}|alu={alu_ops}|{sorted(op_hist.items())[:8]}"
    sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:10]
    info = {
        "shape": shape,
        "numel": numel,
        "bytes_est": numel * itemsize,
        "dtype": str(stage.dtype.name if hasattr(stage.dtype, "name") else stage.dtype),
        "has_reduce": bool(reduces),
        "reduce_ops": red_ops,
        "reduce_numel": red_numel,
        "buf_in_reduce": buf_in_reduce,
        "alu_ops": alu_ops,
        "accessed_bufs": len(accessed_bufs),
    }
    return sig, motif, info


def build_fusion_graph(tsink: Any) -> Tuple[FusionGraph, Dict[Any, int], Dict[int, Any]]:
    """Build the whole-step pre-split LoopNest `FusionGraph` directly from rangeified UOps."""
    from tinygrad.uop.ops import Ops
    from tinygrad.dtype import AddrSpace

    nodes = list(tsink.toposort())
    stage_uops = [u for u in nodes if u.op is Ops.STAGE]
    uop_to_id: Dict[Any, int] = {u: i for i, u in enumerate(stage_uops)}
    id_to_uop: Dict[int, Any] = {i: u for i, u in enumerate(stage_uops)}

    # Count consumers & build producer/consumer adjacency among Ops.STAGE nodes
    consumers_of: Dict[int, List[int]] = defaultdict(list)
    producers_of: Dict[int, List[int]] = defaultdict(list)
    index_uses: Counter[int] = Counter()

    for u in nodes:
        if u.op is Ops.INDEX and u.src and u.src[0] in uop_to_id:
            index_uses[uop_to_id[u.src[0]]] += 1

    for sid, st in id_to_uop.items():
        seen_p: Set[int] = set()
        def _pgate(x: Any) -> bool:
            if x is st:
                return True
            if x in uop_to_id:
                pid = uop_to_id[x]
                if pid not in seen_p:
                    seen_p.add(pid)
                    producers_of[sid].append(pid)
                    consumers_of[pid].append(sid)
                return False
            return True
        st.src[0].toposort(gate=_pgate)

    stage_nodes: List[StageNode] = []
    stage_meta: Dict[int, Dict[str, Any]] = {}
    for sid, st in id_to_uop.items():
        sig, motif, info = _stage_template_sig(st)
        stage_meta[sid] = info
        removable = bool(getattr(st.arg, "removable", False))
        addr = st.arg.addrspace.name if getattr(st.arg, "addrspace", None) else "GLOBAL"
        cons = max(index_uses[sid], len(consumers_of[sid]))
        # Inline-fusible if removable, not a buffer-reading reduce, and reasonable buffer/recompute footprint
        fusible_inline = removable and (not info["buf_in_reduce"]) and info["accessed_bufs"] <= 16
        # SLM-promotable candidate: buffer-reading reduce with compact output or partial tile
        slm_bytes = info["bytes_est"] if info["bytes_est"] <= 32768 else 0
        fusible_slm = removable and info["buf_in_reduce"] and (0 < info["bytes_est"] <= 32768)

        stage_nodes.append(StageNode(
            stage_id=sid,
            template_sig=sig,
            motif=motif,
            shape=info["shape"],
            numel=info["numel"],
            dtype=info["dtype"],
            bytes_est=info["bytes_est"],
            addrspace=addr,
            removable=removable,
            has_reduce=info["has_reduce"],
            reduce_ops=info["reduce_ops"],
            reduce_numel=info["reduce_numel"],
            alu_ops=info["alu_ops"],
            accessed_bufs=info["accessed_bufs"],
            consumer_count=cons,
            producers=producers_of[sid],
            consumers=consumers_of[sid],
            fusible_inline=fusible_inline,
            fusible_slm=fusible_slm,
            slm_bytes_est=slm_bytes,
        ))

    # Group by canonical template_sig so repeated layers (3x Attn, 38x AdamW) collapse cleanly!
    by_sig: Dict[str, List[StageNode]] = defaultdict(list)
    by_id: Dict[int, StageNode] = {s.stage_id: s for s in stage_nodes}
    for s in stage_nodes:
        by_sig[s.template_sig].append(s)

    templates: List[FusionTemplateGroup] = []
    for sig, grp in by_sig.items():
        rep = grp[0]
        pm = sorted({by_id[p].motif for s in grp for p in s.producers if p in by_id})
        cm = sorted({by_id[c].motif for s in grp for c in s.consumers if c in by_id})
        templates.append(FusionTemplateGroup(
            template_sig=sig,
            motif=rep.motif,
            stage_ids=[s.stage_id for s in grp],
            count=len(grp),
            shape=rep.shape,
            numel=rep.numel,
            bytes_per_stage=rep.bytes_est,
            total_bytes=sum(s.bytes_est for s in grp),
            has_reduce=rep.has_reduce,
            reduce_numel=rep.reduce_numel,
            accessed_bufs=rep.accessed_bufs,
            consumer_count=max(s.consumer_count for s in grp),
            fusible_inline=any(s.fusible_inline for s in grp),
            fusible_slm=any(s.fusible_slm for s in grp),
            slm_bytes_est=rep.slm_bytes_est,
            producer_motifs=pm,
            consumer_motifs=cm,
        ))

    ghash_src = "|".join(sorted(f"{t.template_sig}x{t.count}" for t in templates))
    graph_hash = hashlib.sha256(ghash_src.encode("utf-8")).hexdigest()[:16]
    fg = FusionGraph(
        graph_hash=graph_hash,
        total_stages=len(stage_nodes),
        removable_stages=sum(1 for s in stage_nodes if s.removable),
        stages=stage_nodes,
        templates=templates,
    )
    return fg, uop_to_id, id_to_uop


def _vibejit_split_reduceop(reduce: Any, x: Any) -> Any:
    """
    Occupancy-aware Split-K pre-rangeify pass for low-parallelism weight-gradient contractions.
    Tinygrad's default `split_reduceop` only triggers at reduce_ratio >= 32768, leaving
    medium-output heavy reductions (like Conv weight-grad with 8..48 workgroups!) starved.
    """
    from tinygrad.helpers import prod, all_int, SPLIT_REDUCEOP
    from tinygrad.uop.ops import UOp, Ops, resolve
    from tinygrad.schedule.rangeify import pm_mops

    if not SPLIT_REDUCEOP or prod(reduce.shape) == 0 or not all_int(x.shape):
        return None
    out_numel = int(prod(reduce.shape))
    in_numel = int(prod(x.shape))
    ratio = in_numel // max(1, out_numel)

    min_ratio = int(os.environ.get("VIBEJIT_SPLITK_RATIO", "4096"))
    max_out = int(os.environ.get("VIBEJIT_SPLITK_MAX_OUT", "65536"))
    # Only split when output parallelism is low enough that GPU cores would starve,
    # and the reduction work is heavy enough to amortize the tiny second-stage reduce.
    if out_numel > max_out or ratio < min_ratio:
        return None
    # Let tinygrad's own split_reduceop handle extreme ratios >= 32768 too, or unify here:
    indexed = x.index(*[UOp.range(s, i) if resolve(s > 1) else 0 for i, s in enumerate(x.shape)])
    range_nums = [y.arg[0] for y in indexed.substitute({x.base: UOp(Ops.NOOP)}, extra_pm=pm_mops).ranges]
    is_expanded = [i not in range_nums for i in range(len(x.shape))]

    # Target ~16..64 splits (keeping intermediate buffer <= 16 MB = 4M floats)
    max_div = min(64, max(8, (4 * 1024 * 1024) // max(1, out_numel)))
    split_candidates = [
        (i, d)
        for i in range(reduce.arg[1])
        for d in range(max_div, 3, -1)
        if x.shape[i] % d == 0 and not is_expanded[i] and (x.shape[i] // d) >= 4
    ]
    if not split_candidates:
        return None
    # Prefer a divisor close to 16..32 for ideal Xe2 occupancy without huge intermediate traffic
    dim_to_split, divisor = min(split_candidates, key=lambda cd: abs(cd[1] - 16))
    splitted_shape = (
        x.shape[:dim_to_split]
        + (divisor, x.shape[dim_to_split] // divisor)
        + x.shape[dim_to_split + 1 :]
    )
    splitted = x.reshape(splitted_shape).permute(
        tuple([d for d in range(len(splitted_shape)) if d != dim_to_split] + [dim_to_split])
    )
    return (
        splitted._rop(reduce.arg[0], tuple(range(reduce.arg[1])))
        .contiguous()
        ._rop(reduce.arg[0], (len(reduce.shape),))
        .reshape(reduce.shape)
    )


@dataclass
class _StageFusionCtx:
    max_fuse_bufs: int
    allow_slm_promote: bool
    force_inline_sigs: Set[str]
    force_slm_sigs: Set[str]
    keep_global_sigs: Set[str]
    uop_sig_map: Dict[Any, str]
    stats: Dict[str, int]


def _vibejit_remove_bufferize(ctx: _StageFusionCtx, src: Any, buf: Any, idx: Any) -> Any:
    """Module-level (closure-free) PatternMatcher handler for pre-split `Ops.STAGE` fusion."""
    from tinygrad.uop.ops import Ops, UOp, AxisType
    from tinygrad.dtype import AddrSpace, Invalid
    from tinygrad.helpers import prod, dedup, partition
    from tinygrad.schedule.rangeify import ALWAYS_RUN_OPS, pm_gate_substitute, BufferizeOpts

    if len(buf.src) != len(idx.src):
        return None
    if not all(x.op in (Ops.RANGE, Ops.CONST) for x in buf.src[1:]):
        return None
    if src.op in ALWAYS_RUN_OPS or not buf.arg.removable:
        return None

    sig = ctx.uop_sig_map.get(buf, "")
    if sig and sig in ctx.keep_global_sigs:
        return None

    accessed_buffers: List[UOp] = []
    indexes: List[UOp] = []
    reduces: List[UOp] = []

    def red_gate(x: UOp) -> bool:
        if x.op is Ops.AFTER:
            accessed_buffers.append(x.buf_uop)
            return False
        if (x.op is Ops.STAGE and x.arg.addrspace == AddrSpace.GLOBAL) or x.op is Ops.MSTACK:
            accessed_buffers.append(x)
            return False
        if x.op is Ops.STORE:
            return False
        if x.op is Ops.PARAM:
            accessed_buffers.append(x)
        if x.op is Ops.INDEX:
            indexes.append(x)
        if x.op is Ops.REDUCE:
            reduces.append(x)
        return True

    src.toposort(gate=red_gate)
    accessed_buffers = dedup(accessed_buffers)

    buf_cap = max(ctx.max_fuse_bufs, 16) if (sig and sig in ctx.force_inline_sigs) else ctx.max_fuse_bufs
    if len(accessed_buffers) > buf_cap:
        return None

    buffer_in_reduce = False
    if reduces:
        def buf_gate(x: UOp) -> bool:
            nonlocal buffer_in_reduce
            if x.op in (Ops.PARAM, Ops.STAGE, Ops.AFTER):
                buffer_in_reduce = True
            return not buffer_in_reduce
        UOp.sink(*[x.src[0] for x in reduces]).toposort(gate=buf_gate)

    if buffer_in_reduce:
        if not ctx.allow_slm_promote:
            return None
        want_slm = ctx.allow_slm_promote or (sig and sig in ctx.force_slm_sigs)
        if not want_slm:
            return None
        try:
            out_numel = int(prod(buf.shape))
            in_numel = sum(int(x.numel()) for x in accessed_buffers)
            out_in_ratio = (out_numel + 1) / (in_numel + 1)
        except Exception:
            return None
        if (sig not in ctx.force_slm_sigs) and out_in_ratio < 8.0:
            return None
        local_indexes = [x for x in indexes if x.src[0].op is Ops.STAGE and x.src[0].arg.addrspace == AddrSpace.LOCAL]
        exclude_ranges = UOp.group(*[UOp.group(*x.src[1:]) for x in local_indexes]).ranges
        subs = [(k, v) for k, v in zip(buf.src[1:], idx.src[1:]) if k.op is not Ops.CONST]
        is_pcontig, is_subs = partition(
            subs,
            lambda x: x[0] in exclude_ranges or any(r.arg[-1] == AxisType.REDUCE for r in x[1].ranges),
        )
        if not is_subs:
            return None
        if is_pcontig:
            try:
                slm_elems = prod(int(x[0].src[0].ssimplify()) for x in is_pcontig)
                if slm_elems * getattr(buf.dtype, "itemsize", 4) > 32768:
                    return None
            except Exception:
                return None
            ret = src.substitute(dict(is_subs), extra_pm=pm_gate_substitute)
            ctx.stats["slm_promoted"] += 1
            return ret.bufferize(*[x[0] for x in is_pcontig], arg=BufferizeOpts(None, AddrSpace.LOCAL)).index(*[x[1] for x in is_pcontig])
        return None

    replaced = {
        k: v
        for k, v in zip(buf.src[1:], idx.src[1:])
        if k.op is not Ops.CONST and not (v.op is Ops.CONST and v.val is Invalid)
    }
    ctx.stats["inline_fused"] += 1
    return src.substitute(replaced, extra_pm=pm_gate_substitute)


_PM_STAGE_FUSION: Any = None


def _store_self_noop(x: Any) -> Any:
    from tinygrad.uop.ops import Ops, UOp
    return UOp(Ops.NOOP)


def _end_noop(x: Any) -> Any:
    return x


def _get_stage_fusion_pm() -> Any:
    global _PM_STAGE_FUSION
    if _PM_STAGE_FUSION is None:
        from tinygrad.uop.ops import PatternMatcher, UPat, Ops
        _PM_STAGE_FUSION = PatternMatcher([
            (UPat.var("src").f(Ops.STAGE, allow_any_len=True, name="buf").f(Ops.INDEX, allow_any_len=True, name="idx"), _vibejit_remove_bufferize),
            (UPat.var("x").store(UPat.var("x")), _store_self_noop),
            (UPat(Ops.END, src=(UPat(Ops.NOOP, name="x"),), allow_any_len=True), _end_noop),
        ])
    return _PM_STAGE_FUSION


def _get_or_plan_agent_fusion(fg: FusionGraph) -> Dict[str, Any]:
    """
    Ask the LLM agent ONCE per unique FusionGraph (cached on disk!) for high-level
    LoopNest fusion directives (`fuse_inline`, `promote_slm`, `keep_global`) BEFORE `split_kernels`.
    """
    cache = VibeJitCache()
    cached = cache.get_fusion_plan(fg.graph_hash)
    if cached is not None:
        return cached

    want_agent = (
        os.environ.get("VIBEJIT_AGENT_FUSION", "") == "1"
        or (os.environ.get("VIBEJIT_AGENT", "0") == "1" and os.environ.get("VIBEJIT_AGENT_FUSION", "1") != "0")
    )
    if not want_agent or fg.removable_stages < 8 or not os.environ.get("OPENROUTER_API_KEY"):
        return {}

    try:
        from .agent import propose_fusion_plan
        plan = propose_fusion_plan(fg)
        if plan:
            cache.put_fusion_plan(fg.graph_hash, plan)
            return plan
    except Exception as e:
        if os.environ.get("VIBEJIT_TUI", "1") != "0":
            sys.stderr.write(f"[VIBEJIT] fusion-agent skipped: {str(e)[:80]}\n")
            sys.stderr.flush()
    return {}


def install_fusion_hook() -> bool:
    """Install the pre-split LoopNest IR fusion hook into tinygrad's `rangeify.get_kernel_graph`."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True

    try:
        import tinygrad.schedule as tg_sched
        import tinygrad.schedule.rangeify as rg
        from tinygrad.uop.ops import Ops, UOp, PatternMatcher, UPat, graph_rewrite, ParamArg
        from tinygrad.uop.symbolic import symbolic
        from tinygrad.codegen.simplify import pm_reduce_simplify
        from tinygrad.dtype import AddrSpace
        from tinygrad.helpers import DEBUG_RANGEIFY, OPENPILOT_HACKS, VIZ, SPEC
    except Exception:
        return False

    orig_get_kernel_graph = rg.get_kernel_graph

    def _vibejit_get_kernel_graph(sink: UOp) -> UOp:
        if os.environ.get("VIBEJIT_FUSE", "1") == "0":
            ret = orig_get_kernel_graph(sink)
            _record_emitted_kernels(ret)
            return ret

        # 1. Pre-rangeify rewrites + occupancy-aware Split-K
        tsink = graph_rewrite(sink, rg.multi_pm, name="multi_pm")
        if OPENPILOT_HACKS:
            tsink = graph_rewrite(tsink, rg.pm_fold_moved_after, ctx={}, name="fold moved afters")

        # Inject occupancy-aware Split-K BEFORE tinygrad's default earliest_rewrites
        if os.environ.get("VIBEJIT_SPLITK", "1") != "0":
            pm_splitk = PatternMatcher([
                (UPat(Ops.REDUCE, name="reduce", src=(UPat.var("x"),)), _vibejit_split_reduceop),
            ])
            tsink = graph_rewrite(tsink, pm_splitk, bottom_up=True, name="vibejit split-k")

        tsink = graph_rewrite(tsink, rg.pm_mops + rg.earliest_rewrites, bottom_up=True, name="earliest rewrites")
        tsink = graph_rewrite(tsink, rg.pm_copy_to_store, ctx=itertools.count(0), bottom_up=True, name="convert copy to store")

        # 2. Rangeify -> unified whole-graph LoopNest IR!
        tsink = rg.run_rangeify(tsink, bool(DEBUG_RANGEIFY))

        # 3. Symbolic + constant/noop stage cleanup
        tsink = graph_rewrite(
            tsink,
            symbolic + pm_reduce_simplify + rg.pm_const_buffer_folding,
            name="vibejit pre-fusion cleanups",
        )

        # 4. Build whole-graph LoopNest FusionGraph BEFORE kernel splitting!
        fg, uop_to_id, _ = build_fusion_graph(tsink)
        uop_sig_map = {u: fg.stages[sid].template_sig for u, sid in uop_to_id.items()}

        # Optional Agent LoopNest Fusion Planner (structured JSON directives on templates!)
        plan = _get_or_plan_agent_fusion(fg)
        force_inline = set(plan.get("fuse_inline", []))
        force_slm = set(plan.get("promote_slm", []))
        keep_global = set(plan.get("keep_global", []))

        max_fuse_bufs = int(os.environ.get("VIBEJIT_MAX_FUSE_BUFS", "12"))
        allow_slm = os.environ.get("VIBEJIT_SLM_FUSE", "0") == "1"
        fuse_stats = {"inline_fused": 0, "slm_promoted": 0}

        fuse_ctx = _StageFusionCtx(
            max_fuse_bufs=max_fuse_bufs,
            allow_slm_promote=allow_slm,
            force_inline_sigs=force_inline,
            force_slm_sigs=force_slm,
            keep_global_sigs=keep_global,
            uop_sig_map=uop_sig_map,
            stats=fuse_stats,
        )
        # Apply LoopNest stage fusion with ctx, followed by symbolic+reduce cleanup
        tsink = graph_rewrite(
            tsink,
            _get_stage_fusion_pm(),
            ctx=fuse_ctx,
            name="vibejit loopnest stage fusion",
        )
        tsink = graph_rewrite(
            tsink,
            symbolic + pm_reduce_simplify + rg.pm_const_buffer_folding,
            name="vibejit post-fusion cleanups",
        )

        # 5. Buffer limits + materialize remaining STAGEs -> split_kernels
        next_range = max((x.arg[0] for x in tsink.toposort() if x.op is Ops.RANGE), default=-1) + 1
        tsink = graph_rewrite(
            tsink,
            rg.pm_limit_bufs,
            ctx=rg.LimitBufsContext(range_idx=itertools.count(next_range)),
            name="limit buffers",
        )
        if VIZ:
            graph_rewrite(tsink, PatternMatcher([]), name="View Rangeify")

        slots = [
            x.arg.slot
            for x in tsink.toposort()
            if x.op is Ops.BUFFER and isinstance(x.arg, ParamArg) and x.addrspace is AddrSpace.GLOBAL
        ]
        paramarg_start = max([-1] + slots) + 1
        tsink = graph_rewrite(
            tsink,
            rg.pm_add_buffers + rg.pm_add_param_range_tags,
            ctx=itertools.count(paramarg_start),
            bottom_up=True,
            name="stage to store",
        )
        tsink = graph_rewrite(tsink, rg.split_kernels, bottom_up=True, name="split kernels")
        tsink = graph_rewrite(tsink, rg.pm_no_indexing_calls, name="remove indexing from call args")

        if VIZ:
            graph_rewrite(tsink, PatternMatcher([]), name="View Kernel Graph")
        if SPEC:
            from tinygrad.uop.spec import type_verify, spec_kernel_graph
            type_verify(tsink, spec_kernel_graph, enter_calls=False)

        emitted_calls, unique_asts = _record_emitted_kernels(tsink)

        summary = {
            "graph_hash": fg.graph_hash,
            "pre_fusion_stages": fg.total_stages,
            "removable_stages": fg.removable_stages,
            "unique_stage_templates": len(fg.templates),
            "inline_fused": fuse_stats["inline_fused"],
            "slm_promoted": fuse_stats["slm_promoted"],
            "emitted_calls": emitted_calls,
            "unique_kernels": unique_asts,
            "agent_plan": bool(plan),
            "agent_rationale": plan.get("rationale", "") if plan else "",
        }
        _FUSION_HISTORY.append(summary)
        if emitted_calls >= 5:
            try:
                (RESULTS_DIR / "fusion_summary.json").write_text(
                    json.dumps({"summary": summary, "fusion_graph": fg.to_dict()}, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass
            if os.environ.get("VIBEJIT_TUI", "1") != "0":
                agent_tag = " +agent-plan" if plan else ""
                sys.stderr.write(
                    f"[VIBEJIT] loopnest-fusion{agent_tag} | stages={fg.total_stages} "
                    f"(inline={fuse_stats['inline_fused']} slm={fuse_stats['slm_promoted']}) "
                    f"-> {emitted_calls} calls ({unique_asts} unique kernels)\n"
                )
                sys.stderr.flush()
        return tsink

    rg.get_kernel_graph = _vibejit_get_kernel_graph
    tg_sched.get_kernel_graph = _vibejit_get_kernel_graph
    _HOOK_INSTALLED = True
    return True


def _record_emitted_kernels(tsink: Any) -> Tuple[int, int]:
    """Capture every pre-opt `Ops.SINK` kernel AST emitted by `split_kernels`."""
    from tinygrad.uop.ops import Ops
    calls = [u for u in tsink.toposort() if u.op is Ops.CALL and u.src and u.src[0].op is Ops.SINK]
    uniq: Set[bytes] = set()
    for c in calls:
        ast = c.src[0]
        uniq.add(ast.key)
        _PREOPT_AST_BY_KEY[ast.key] = ast
    return len(calls), len(uniq)
