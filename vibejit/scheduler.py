"""
Executable Parametric LoopNest Schedule Auto-Tuner for vibejit (NO LLM needed!).

Operates directly on tinygrad's real `Scheduler` + `Opt(OptOps.*)` + Vulkan `subgroup_size`
so every candidate schedule is **provably semantically equivalent by construction** AND
verified numerically on real live GPU buffers via `BufferVerifier`.

Schedule space explored in 2 fast coordinate-beam stages (~10-16 trials):
  - Subgroup size: 32 vs 16 (`VK_EXT_subgroup_size_control`)
  - `GROUP` / `GROUPTOP` (4, 8, 16, 32): SLM parallel reduction for starved-occupancy reduce kernels
  - `LOCAL` (8, 16, 32, 64, 128): Xe2 SIMD16/32-aligned workgroup shapes
  - `UPCAST` (2, 4, 8): register tiling & 512-bit Xe2 GRF reuse
  - `UNROLL` (2, 4, 8): reduce-loop unrolling
  - `SWAP`: loop/memory coalescing axis permutation
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .coopmat import generate_coopmat_candidates
from .hw import get_hardware_profile
from .ir import LoopNestSchedule


@dataclass
class ScheduleTrial:
    idx: int
    stage: str
    opts: List[Tuple[str, int, int]]
    subgroup_size: int
    gws: Tuple[int, int, int]
    lws: Tuple[int, int, int]
    ok: bool
    verified: bool
    time_us: Optional[float] = None
    max_abs_err: float = 0.0
    compile_ms: float = 0.0
    rationale: str = ""
    error: str = ""
    spv: bytes = b""
    slang_src: str = ""


def render_clean_reference(preopt_ast: Any, renderer: Any) -> Tuple[str, Optional[Tuple[int, int, int]]]:
    """
    Render the clean, un-tiled `NOOPT` (`opts_to_apply=()`) Slang reference shader directly from
    `preopt_ast` (WITHOUT compiling SPIR-V!) so the LLM sees a crisp 15-30 line mathematical formula
    instead of 350 lines of tinygrad-unrolled register arrays.
    """
    from dataclasses import replace
    from tinygrad.codegen import full_rewrite_to_sink, pm_to_program, do_linearize, do_render
    from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, UOp, PatternMatcher, UPat, graph_rewrite

    try:
        ki = preopt_ast.arg if isinstance(preopt_ast.arg, KernelInfo) else KernelInfo()
        clean_ast = preopt_ast.replace(arg=replace(ki, opts_to_apply=()))
        full_sink = full_rewrite_to_sink(clean_ast, renderer, optimize=True)
        pinfo = ProgramInfo.from_sink(full_sink, renderer.target)
        prg = UOp(Ops.PROGRAM, src=(full_sink,), arg=pinfo)
        pm_render_only = PatternMatcher([
            (UPat(Ops.PROGRAM, src=(UPat(Ops.SINK, name="sink"),), name="prg"), do_linearize),
            (UPat(Ops.PROGRAM, src=(UPat(), UPat(Ops.LINEAR, name="lin")), name="prg"), do_render),
        ])
        prg = graph_rewrite(prg, pm_render_only, ctx=renderer, name="vibejit clean ref render")
        src_uop = next((s for s in prg.src if s.op is Ops.SOURCE), None)
        if src_uop is None or not src_uop.arg:
            return "", None
        gs_raw, _ = pinfo.launch_dims({})
        gws = (
            int(gs_raw[0]) if len(gs_raw) > 0 else 1,
            int(gs_raw[1]) if len(gs_raw) > 1 else 1,
            int(gs_raw[2]) if len(gs_raw) > 2 else 1,
        )
        return str(src_uop.arg), gws
    except Exception:
        return "", None


def _lower_opts_to_program(
    preopt_ast: Any,
    opts: Sequence[Tuple[str, int, int]],
    renderer: Any,
) -> Optional[Tuple[bytes, str, Tuple[int, int, int], Tuple[int, int, int], float]]:
    """
    Lower `(preopt_ast, opts)` through tinygrad's real `do_to_program` -> Slang -> SPIR-V.
    Returns `(spv_bytes, slang_src, gws, lws, compile_ms)` or `None` if opts are invalid.
    """
    from dataclasses import replace
    from tinygrad.codegen import do_to_program
    from tinygrad.codegen.opt import Opt, OptOps
    from tinygrad.uop.ops import KernelInfo, Ops

    t0 = time.perf_counter()
    try:
        tg_opts = tuple(Opt(OptOps[op], int(ax), int(amt)) for op, ax, amt in opts)
        ki = preopt_ast.arg if isinstance(preopt_ast.arg, KernelInfo) else KernelInfo()
        opt_ast = preopt_ast.replace(arg=replace(ki, opts_to_apply=tg_opts))
        prg = do_to_program(opt_ast, renderer)
        pinfo = prg.arg
        gs_raw, ls_raw = pinfo.launch_dims({})
        gws = (
            int(gs_raw[0]) if len(gs_raw) > 0 else 1,
            int(gs_raw[1]) if len(gs_raw) > 1 else 1,
            int(gs_raw[2]) if len(gs_raw) > 2 else 1,
        )
        lws = (
            int(ls_raw[0]) if ls_raw and len(ls_raw) > 0 else 1,
            int(ls_raw[1]) if ls_raw and len(ls_raw) > 1 else 1,
            int(ls_raw[2]) if ls_raw and len(ls_raw) > 2 else 1,
        )
        # Guard Vulkan workgroup invocation limit queried from live device
        if lws[0] * lws[1] * lws[2] > get_hardware_profile().max_wg_invocations:
            return None
        src_uop = next((s for s in prg.src if s.op is Ops.SOURCE), None)
        bin_uop = next((s for s in prg.src if s.op is Ops.BINARY), None)
        if bin_uop is None or not bin_uop.arg:
            return None
        slang_src = str(src_uop.arg) if src_uop is not None else ""
        spv_bytes = bytes(bin_uop.arg)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        return spv_bytes, slang_src, gws, lws, compile_ms
    except Exception:
        return None


def generate_xe2_candidate_opts(
    preopt_ast: Any,
    renderer: Any,
    base_applied_opts: Sequence[Any] = (),
) -> List[Tuple[str, List[Tuple[str, int, int]]]]:
    """
    Generate valid, high-leverage Xe2 LoopNest schedule candidates by mutating & refining
    tinygrad's heuristic `base_applied_opts` (NEVER throwing away tiling into degenerate 1D loops!).
    """
    from tinygrad.codegen.opt.postrange import Scheduler
    from tinygrad.codegen.opt import Opt, OptOps
    from tinygrad.uop.ops import AxisType

    try:
        sch = Scheduler(preopt_ast, renderer)
        sch.convert_loop_to_global()
    except Exception:
        return []

    def _valid(seq: Sequence[Tuple[str, int, int]]) -> bool:
        try:
            k = sch.copy()
            for op, ax, amt in seq:
                k.apply_opt(Opt(OptOps[op], ax, amt))
            return True
        except Exception:
            return False

    # Normalize tinygrad's applied_opts into [(op_name, axis, arg), ...]
    base_seq: List[Tuple[str, int, int]] = []
    for o in base_applied_opts:
        try:
            if isinstance(o, Opt) and isinstance(o.arg, int) and o.axis is not None:
                base_seq.append((o.op.name, int(o.axis), int(o.arg)))
            elif isinstance(o, (tuple, list)) and len(o) == 3:
                base_seq.append((str(o[0]), int(o[1]), int(o[2])))
        except Exception:
            pass

    cands: List[Tuple[str, List[Tuple[str, int, int]]]] = []
    seen: set = {tuple(base_seq)}

    def _add(label: str, seq: List[Tuple[str, int, int]]) -> None:
        key = tuple(seq)
        if key in seen or not seq:
            return
        if _valid(seq):
            seen.add(key)
            cands.append((label, seq))

    # --- Family 1: Refine / extend the heuristic schedule directly ---
    if base_seq and _valid(base_seq):
        # 1a. Mutate existing LOCAL / UPCAST / UNROLL / GROUP amounts (2x up/down)
        for i, (op, ax, amt) in enumerate(base_seq):
            if op == "LOCAL":
                for new_amt in (amt * 2, amt // 2, 16, 32):
                    if new_amt >= 2 and new_amt != amt:
                        mut = list(base_seq)
                        mut[i] = ("LOCAL", ax, new_amt)
                        _add(f"loc{ax}={new_amt}", mut)
            elif op == "UPCAST":
                for new_amt in (amt * 2, amt // 2, 4):
                    if new_amt >= 2 and new_amt != amt and new_amt <= 8:
                        mut = list(base_seq)
                        mut[i] = ("UPCAST", ax, new_amt)
                        _add(f"up{ax}={new_amt}", mut)
            elif op == "UNROLL":
                for new_amt in (amt * 2, amt // 2, 4, 8):
                    if new_amt >= 2 and new_amt != amt and new_amt <= 8:
                        mut = list(base_seq)
                        mut[i] = ("UNROLL", ax, new_amt)
                        _add(f"ur{ax}={new_amt}", mut)
            elif op in ("GROUP", "GROUPTOP"):
                for new_amt in (amt * 2, amt // 2, 16, 32):
                    if new_amt >= 4 and new_amt != amt and new_amt <= 64:
                        mut = list(base_seq)
                        mut[i] = (op, ax, new_amt)
                        _add(f"grp{ax}={new_amt}", mut)

        # 1b. Swap two LOCAL sizes (e.g. 16x8 <-> 8x16)
        loc_idxs = [i for i, (op, _, _) in enumerate(base_seq) if op == "LOCAL"]
        if len(loc_idxs) >= 2:
            i0, i1 = loc_idxs[0], loc_idxs[1]
            if base_seq[i0][2] != base_seq[i1][2]:
                mut = list(base_seq)
                mut[i0] = ("LOCAL", base_seq[i0][1], base_seq[i1][2])
                mut[i1] = ("LOCAL", base_seq[i1][1], base_seq[i0][2])
                _add("swap-loc2d", mut)

        # 1c. Append extra UPCAST / UNROLL / GROUP / LOCAL onto heuristic schedule
        try:
            k_base = sch.copy()
            for op, ax, amt in base_seq:
                k_base.apply_opt(Opt(OptOps[op], ax, amt))
            g_axes = list(k_base.axes_of(AxisType.GLOBAL))
            r_axes = list(k_base.axes_of(AxisType.REDUCE))
            for r0 in r_axes[:1]:
                for amt in (16, 32, 8):
                    _add(f"+grp({r0},{amt})", base_seq + [("GROUP", r0, amt)])
                    _add(f"+grptop({r0},{amt})", base_seq + [("GROUPTOP", r0, amt)])
                for amt in (4, 2):
                    _add(f"+ur({r0},{amt})", base_seq + [("UNROLL", r0, amt)])
            for g0 in g_axes[:2]:
                for amt in (2, 4):
                    _add(f"+up({g0},{amt})", base_seq + [("UPCAST", g0, amt)])
                for amt in (2, 4):
                    _add(f"+loc({g0},{amt})", base_seq + [("LOCAL", g0, amt)])
            if len(g_axes) >= 2:
                _add("+swapG", base_seq + [("SWAP", g_axes[0], g_axes[1])])
        except Exception:
            pass

    # --- Family 2: Clean Xe2 2D register-tiled recipes (always well-tiled, never 1D scalar!) ---
    global_axes = list(sch.axes_of(AxisType.GLOBAL))
    reduce_axes = list(sch.axes_of(AxisType.REDUCE))
    if len(global_axes) >= 2:
        g0, g1 = global_axes[0], global_axes[1]
        if reduce_axes:
            r0 = reduce_axes[0]
            _add("tile8x8+up4x4+ur4", [("UPCAST", g0, 4), ("UPCAST", g1, 4), ("LOCAL", g0, 8), ("LOCAL", g1, 8), ("UNROLL", r0, 4)])
            _add("tile16x8+up4+ur4", [("UPCAST", g0, 4), ("LOCAL", g0, 16), ("LOCAL", g1, 8), ("UNROLL", r0, 4)])
        _add("tile8x8+up4x4", [("UPCAST", g0, 4), ("UPCAST", g1, 4), ("LOCAL", g0, 8), ("LOCAL", g1, 8)])
        _add("tile16x8+up4", [("UPCAST", g0, 4), ("LOCAL", g0, 16), ("LOCAL", g1, 8)])

    return cands


def run_parametric_autotune(
    preopt_ast: Any,
    renderer: Any,
    base_spv: bytes,
    base_src: str,
    base_gws: Tuple[int, int, int],
    base_lws: Tuple[int, int, int],
    eval_candidate: Callable[..., Tuple[bool, bool, float, float, str]],
    on_trial: Optional[Callable[[ScheduleTrial], None]] = None,
    max_trials: Optional[int] = None,
    base_applied_opts: Sequence[Any] = (),
) -> Tuple[ScheduleTrial, List[ScheduleTrial]]:
    """
    Run verified parametric LoopNest schedule exploration on a single hot unique kernel.

    `eval_candidate(spv, subgroup_size, gws)` must restore initial buffers, execute & time
    (median GPU us), verify outputs against golden, and return:
      `(ok, verified, time_us, max_abs_err, error_str)`
    """
    budget_trials = max_trials if max_trials is not None else int(os.environ.get("VIBEJIT_AUTO_TRIALS", "12"))
    trials: List[ScheduleTrial] = []

    hw = get_hardware_profile()
    sg0 = hw.subgroup_candidates[0] if hw.subgroup_candidates else 32

    # Trial 0: Baseline (heuristic, default subgroup size)
    ok0, ver0, t0, err0, msg0 = eval_candidate(base_spv, sg0, base_gws)
    best = ScheduleTrial(
        idx=0, stage=f"sg{sg0}", opts=[], subgroup_size=sg0,
        gws=base_gws, lws=base_lws, ok=ok0, verified=ver0,
        time_us=t0 if ok0 else None, max_abs_err=err0,
        rationale=f"baseline heuristic (sg={sg0})", error=msg0,
        spv=base_spv, slang_src=base_src,
    )
    trials.append(best)
    if on_trial:
        on_trial(best)
    if not ok0:
        return best, trials

    # Trial 1+: Alternate subgroup sizes supported by live device (`VK_EXT_subgroup_size_control`)
    for alt_sg in hw.subgroup_candidates[1:]:
        ok_a, ver_a, t_a, err_a, msg_a = eval_candidate(base_spv, alt_sg, base_gws)
        tr_a = ScheduleTrial(
            idx=len(trials), stage=f"sg{alt_sg}", opts=[], subgroup_size=alt_sg,
            gws=base_gws, lws=base_lws, ok=ok_a, verified=ver_a,
            time_us=t_a if ok_a else None, max_abs_err=err_a,
            rationale=f"baseline heuristic (sg={alt_sg})", error=msg_a,
            spv=base_spv, slang_src=base_src,
        )
        trials.append(tr_a)
        if on_trial:
            on_trial(tr_a)
        if ok_a and ver_a and (best.time_us is None or t_a < best.time_us):
            best = tr_a

    if preopt_ast is None or renderer is None or budget_trials <= 2:
        return best, trials

    # Stage A.5: Automatic Universal `VK_KHR_cooperative_matrix` Implicit-GEMM Lowering!
    # Lowers Conv2d (fwd/bwd_in/bwd_w), Linear GEMM, and Batched Attention contractions straight
    # to hardware tensor cores (querying live CMxCNxCK from Vulkan — 100% GPU-agnostic!).
    coop_won = False
    for cm_lbl, cm_spv, cm_src, cm_gws, cm_lws, cm_sg, cm_cms in generate_coopmat_candidates(preopt_ast, hw=hw):
        ok_c, ver_c, t_c, merr_c, emsg_c = eval_candidate(cm_spv, cm_sg, cm_gws, True)
        tr_c = ScheduleTrial(
            idx=len(trials),
            stage=cm_lbl,
            opts=[],
            subgroup_size=cm_sg,
            gws=cm_gws,
            lws=cm_lws,
            ok=ok_c,
            verified=ver_c,
            time_us=t_c if ok_c else None,
            max_abs_err=merr_c,
            compile_ms=round(cm_cms, 2),
            rationale=f"VK_KHR_cooperative_matrix Implicit-GEMM {cm_lbl} (wg={cm_lws}, sg={cm_sg})",
            error=emsg_c,
            spv=cm_spv,
            slang_src=cm_src,
        )
        trials.append(tr_c)
        if on_trial:
            on_trial(tr_c)
        if ok_c and ver_c and (best.time_us is None or t_c < best.time_us):
            best = tr_c
            coop_won = True

    # If hardware tensor cores already beat baseline by >2x, skip slow scalar Opt sweeps!
    if coop_won and best.time_us is not None and trials[0].time_us and best.time_us < trials[0].time_us * 0.5:
        return best, trials

    # Stage B: Mutate & refine heuristic LoopNest Opt schedules with hang-safety guard
    cand_opts = generate_xe2_candidate_opts(preopt_ast, renderer, base_applied_opts=base_applied_opts)
    pref_sg = best.subgroup_size
    base_total_thr = max(1, base_gws[0] * base_gws[1] * base_gws[2] * base_lws[0] * base_lws[1] * base_lws[2])
    is_very_heavy = (best.time_us or 0.0) > 40000.0

    tested_spvs: set = {hash(base_spv)}
    opt_budget = max(0, budget_trials - len(trials) - 1)

    for label, opt_seq in cand_opts:
        if len(trials) >= 2 + opt_budget:
            break
        lowered = _lower_opts_to_program(preopt_ast, opt_seq, renderer)
        if lowered is None:
            continue
        spv, src, gws, lws, cms = lowered
        wg_thr = lws[0] * lws[1] * lws[2]
        cand_total_thr = max(1, gws[0] * gws[1] * gws[2] * wg_thr)
        # Safety guard: skip degenerate schedules that collapse thread parallelism on heavy kernels (>40ms)
        # (prevents >2s single-dispatch Linux DRM hangcheck resets!)
        if is_very_heavy and (wg_thr < 32 or cand_total_thr < base_total_thr // 8):
            continue
        h = hash((spv, gws))
        if h in tested_spvs:
            continue
        tested_spvs.add(h)

        sg = 16 if (wg_thr > 0 and wg_thr % 32 != 0 and wg_thr % 16 == 0) else pref_sg
        ok, ver, t_us, merr, emsg = eval_candidate(spv, sg, gws)
        tr = ScheduleTrial(
            idx=len(trials),
            stage=f"opt-{label}",
            opts=list(opt_seq),
            subgroup_size=sg,
            gws=gws,
            lws=lws,
            ok=ok,
            verified=ver,
            time_us=t_us if ok else None,
            max_abs_err=merr,
            compile_ms=round(cms, 2),
            rationale=f"LoopNest Opt {label} (wg={lws}, sg={sg})",
            error=emsg,
            spv=spv,
            slang_src=src,
        )
        trials.append(tr)
        if on_trial:
            on_trial(tr)
        if not ok:
            # Stop immediately if Vulkan returned a device error
            break
        if ver and (best.time_us is None or t_us < best.time_us):
            best = tr

    # Stage C: 2nd-hop coordinate refinement on the winning Opt schedule (if it beat baseline!)
    if best.opts and best.time_us is not None and (best.time_us < (trials[0].time_us or float("inf")) * 0.92):
        hop2_cands = generate_xe2_candidate_opts(preopt_ast, renderer, base_applied_opts=best.opts)
        hop2_budget = 2
        hop2_ran = 0
        for label, opt_seq in hop2_cands:
            if hop2_ran >= hop2_budget:
                break
            lowered = _lower_opts_to_program(preopt_ast, opt_seq, renderer)
            if lowered is None:
                continue
            spv, src, gws, lws, cms = lowered
            wg_thr = lws[0] * lws[1] * lws[2]
            cand_total_thr = max(1, gws[0] * gws[1] * gws[2] * wg_thr)
            if is_very_heavy and (wg_thr < 32 or cand_total_thr < base_total_thr // 8):
                continue
            h = hash((spv, gws))
            if h in tested_spvs:
                continue
            tested_spvs.add(h)
            hop2_ran += 1

            sg = best.subgroup_size
            ok, ver, t_us, merr, emsg = eval_candidate(spv, sg, gws)
            tr = ScheduleTrial(
                idx=len(trials),
                stage=f"hop2-{label}",
                opts=list(opt_seq),
                subgroup_size=sg,
                gws=gws,
                lws=lws,
                ok=ok,
                verified=ver,
                time_us=t_us if ok else None,
                max_abs_err=merr,
                compile_ms=round(cms, 2),
                rationale=f"2nd-hop LoopNest Opt {label} (wg={lws}, sg={sg})",
                error=emsg,
                spv=spv,
                slang_src=src,
            )
            trials.append(tr)
            if on_trial:
                on_trial(tr)
            if not ok:
                break
            if ver and (best.time_us is None or t_us < best.time_us):
                best = tr

    # Stage D: Cross-check the winning Opt schedule with the alternate subgroup size!
    if best.opts:
        other_sg = 16 if best.subgroup_size == 32 else 32
        ok_a, ver_a, t_a, merr_a, emsg_a = eval_candidate(best.spv, other_sg, best.gws)
        tr_a = ScheduleTrial(
            idx=len(trials),
            stage=f"opt-sg{other_sg}",
            opts=list(best.opts),
            subgroup_size=other_sg,
            gws=best.gws,
            lws=best.lws,
            ok=ok_a,
            verified=ver_a,
            time_us=t_a if ok_a else None,
            max_abs_err=merr_a,
            rationale=f"Best LoopNest Opt at sg={other_sg}",
            error=emsg_a,
            spv=best.spv,
            slang_src=best.slang_src,
        )
        trials.append(tr_a)
        if on_trial:
            on_trial(tr_a)
        if ok_a and ver_a and (best.time_us is None or t_a < best.time_us):
            best = tr_a

    return best, trials
