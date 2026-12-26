"""
Unified Verified Optimizer for vibejit (Top-K Hot Kernels Only).

Pipeline per Hot Unique Kernel:
  1. SHA-256 disk cache lookup (keyed by AST/src + grid + mode) -> instant hit on repeat runs
  2. Zero-copy ReBAR `BufferVerifier` snapshot + golden baseline capture
  3. Parametric LoopNest Schedule Auto-Tuner (`scheduler.py`: real tinygrad `Opt` + `sg16`/`sg32`,
     median GPU timestamps, strict numerical verification on EVERY trial)
  4. Optional Verified Xe2 Slang Agent (`VIBEJIT_AGENT=1`, Top-K hot kernels only, with real
     LoopNest IR + hardware bottleneck diagnosis + compiler/verifier error feedback)
  5. Restore golden output buffers -> persist cache -> export `loopnest-viewer` JSON
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .agent import ALLOWED_MODEL, BUDGET_USD, load_budget, propose_kernel_rewrite, repair_shader_compile_error
from .cache import VibeJitCache, kernel_fingerprint
from .compiler import RESULTS_DIR, compile_shader_to_spv, compile_slang_to_spv
from .hw import get_hardware_profile
from .ir import KernelLoopNest, extract_kernel_loopnest_from_uop, extract_loopstack_ir
from .scheduler import ScheduleTrial, render_clean_reference, run_parametric_autotune
from .tui import VibeJitTUI
from .verifier import BufferVerifier

_VIEWER_PROC: Optional[subprocess.Popen] = None
_CFG_PRINTED = False


def print_config_banner() -> None:
    global _CFG_PRINTED
    if _CFG_PRINTED or os.environ.get("VIBEJIT_TUI", "1") == "0":
        return
    _CFG_PRINTED = True
    hw = get_hardware_profile()
    cstats = VibeJitCache().stats()
    cm_s = f"{hw.coop_m}x{hw.coop_n}x{hw.coop_k}" if hw.has_coop_matrix and hw.coop_m > 0 else "off"
    agent_on = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    if agent_on:
        spent = load_budget().get("spent_usd", 0.0)
        key_s = "ok" if os.environ.get("OPENROUTER_API_KEY") else "NO-KEY"
        agent_s = f"on ({ALLOWED_MODEL.split('/')[-1]}, key={key_s}, ${spent:.2f}/${BUDGET_USD:.2f})"
    else:
        agent_s = "off"
    q_s = f"compute(qf={hw.queue_family})" if hw.queue_is_compute_only else f"gfx+compute(qf={hw.queue_family})"
    sys.stderr.write(
        f"[VIBEJIT] {hw.device_name} ({hw.template_name}) | "
        f"queue={q_s} | coopmat={cm_s} | megakernels=auto | "
        f"cache={cstats['cached_kernels']}k+{cstats['cached_megakernels']}m | "
        f"agent={agent_s}\n"
    )
    sys.stderr.flush()


def maybe_launch_viewer() -> None:
    global _VIEWER_PROC
    if os.environ.get("VIBEJIT_VIEWER", "0") != "1":
        return
    if _VIEWER_PROC is not None and _VIEWER_PROC.poll() is None:
        return
    vbin = os.environ.get("VIBEJIT_VIEWER_BIN") or shutil.which("loopnest-viewer")
    if vbin:
        try:
            view_root = RESULTS_DIR.parent if RESULTS_DIR.name == "results" else RESULTS_DIR
            _VIEWER_PROC = subprocess.Popen(
                [vbin, "--root", str(view_root)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            sys.stderr.write(f"[VIBEJIT] viewer -> {RESULTS_DIR}\n")
            sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[VIBEJIT] warn: viewer launch failed: {e}\n")


def _perf_metrics(ir: KernelLoopNest, t_us: Optional[float]) -> Tuple[float, float, float]:
    if not t_us or t_us <= 0:
        return 0.0, 0.0, 0.0
    sec = t_us * 1e-6
    gbs = (ir.bytes_moved / sec) / 1e9 if ir.bytes_moved > 0 else 0.0
    gflops = (ir.flops / sec) / 1e9 if ir.flops > 0 else 0.0
    return round(gbs, 2), round(gflops, 2), 0.0


def _parse_wg_from_shader(src: str, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    m = re.search(r"numthreads\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", src)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    mx = re.search(r"local_size_x\s*=\s*(\d+)", src)
    my = re.search(r"local_size_y\s*=\s*(\d+)", src)
    mz = re.search(r"local_size_z\s*=\s*(\d+)", src)
    if mx:
        return (int(mx.group(1)), int(my.group(1)) if my else 1, int(mz.group(1)) if mz else 1)
    return fallback


def _export_viewer_json(
    ir: KernelLoopNest,
    entry: Dict[str, Any],
    auto_trials: Sequence[ScheduleTrial],
    best_auto: ScheduleTrial,
    agent_records: Sequence[Dict[str, Any]],
) -> None:
    b_gbs, b_gf, b_sol = _perf_metrics(ir, entry.get("best_us"))
    base_gbs, base_gf, base_sol = _perf_metrics(ir, entry.get("base_us"))
    out = {
        "kernel": ir.name,
        "category": ir.motif or "vibejit-vk",
        "flops": ir.flops,
        "bytes_moved": ir.bytes_moved,
        "params": {
            "grid": list(entry.get("best_gws", ir.grid)),
            "wg": list(entry.get("best_lws", ir.schedule.workgroup_size)),
            "sg": int(entry.get("subgroup_size", 32)),
            "share_pct": entry.get("share_pct", 0.0),
            "calls": entry.get("calls", 1),
        },
        "baseline": {
            "time_us": entry.get("base_us"),
            "gb_s": base_gbs,
            "gflops": base_gf,
            "sol_pct": base_sol,
            "verified": True,
            "max_abs_err": 0.0,
        },
        "best_auto": {
            "time_us": best_auto.time_us,
            "grid": list(best_auto.gws),
            "max_abs_err": best_auto.max_abs_err,
            "glsl": best_auto.slang_src,
            "schedule": {
                "opts": best_auto.opts,
                "subgroup_size": best_auto.subgroup_size,
                "workgroup_size": list(best_auto.lws),
                "rationale": best_auto.rationale,
            },
        },
        "best": {
            "stage": entry.get("winner", "sg32"),
            "time_us": entry.get("best_us"),
            "gb_s": b_gbs,
            "gflops": b_gf,
            "sol_pct": b_sol,
            "max_abs_err": entry.get("max_abs_err", 0.0),
            "grid": list(entry.get("best_gws", ir.grid)),
            "glsl": entry.get("best_src", ""),
            "schedule": ir.to_dict(),
        },
        "trials": [
            {
                "stage": t.stage,
                "idx": t.idx,
                "ok": t.ok,
                "verified": t.verified,
                "time_us": round(t.time_us, 3) if t.time_us is not None else None,
                "gb_s": _perf_metrics(ir, t.time_us)[0],
                "gflops": _perf_metrics(ir, t.time_us)[1],
                "sol_pct": _perf_metrics(ir, t.time_us)[2],
                "max_abs_err": t.max_abs_err,
                "compile_ms": t.compile_ms,
                "error": t.error,
                "rationale": t.rationale,
            }
            for t in auto_trials
        ],
        "agent_history": [
            {
                "round": a.get("round", i + 1),
                "ok": a.get("ok", False),
                "verified": a.get("verified", False),
                "time_us": a.get("time_us"),
                "gb_s": _perf_metrics(ir, a.get("time_us"))[0],
                "gflops": _perf_metrics(ir, a.get("time_us"))[1],
                "sol_pct": _perf_metrics(ir, a.get("time_us"))[2],
                "max_abs_err": a.get("max_abs_err"),
                "error": a.get("error", ""),
                "hypothesis": a.get("hypothesis", ""),
                "cost_usd": a.get("cost_usd", 0.0),
                "elapsed_s": a.get("elapsed_s", 0.0),
            }
            for i, a in enumerate(agent_records)
        ],
    }
    try:
        safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in ir.name)[:48]
        (RESULTS_DIR / f"{safe_name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except OSError:
        pass


def optimize_hot_kernel(
    name: str,
    prog_key: str,
    slang_src: str,
    base_spv: bytes,
    gws: Tuple[int, int, int],
    lws: Tuple[int, int, int],
    dispatch_fn: Callable[[bytes, int, Tuple[int, int, int]], float],
    verifier: Optional[BufferVerifier] = None,
    preopt_ast: Any = None,
    prg_uop: Any = None,
    renderer: Any = None,
    outs: Sequence[int] = (),
    ins: Sequence[int] = (),
    flops: float = 0.0,
    bytes_moved: float = 0.0,
    hot_rank: int = 0,
    hot_total: int = 0,
    share_pct: float = 0.0,
    calls: int = 1,
) -> Tuple[bytes, int, Tuple[int, int, int], str]:
    """
    Tune a SINGLE hot unique kernel with real LoopNest schedule search + optional verified agent.
    Returns `(best_spv, best_sg, best_gws, best_src)`.
    """
    print_config_banner()
    maybe_launch_viewer()

    do_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    auto_trials_cap = 10
    agent_top_k = 6
    max_total_agent_rounds = 2
    allow_agent_here = do_agent and (hot_rank == 0 or hot_rank <= agent_top_k) and bool(slang_src)
    tui_on = os.environ.get("VIBEJIT_TUI", "1") != "0"

    cache = VibeJitCache()
    prev_best = cache.get_best_for_prog(prog_key, gws)
    prev_rounds_done = int(prev_best[1].get("agent_rounds_done") or 0) if prev_best else 0
    prev_feedback_hist: List[str] = list(prev_best[1].get("agent_feedback") or []) if prev_best else []
    prev_winner = str(prev_best[1].get("winner", "")) if prev_best else ""

    # Never waste extra LLM rounds on kernels that already ran `max_total_agent_rounds` OR already won via xmx_* CoopMat!
    remaining_agent_rounds = max(0, max_total_agent_rounds - prev_rounds_done)
    if prev_winner.startswith("xmx_"):
        remaining_agent_rounds = 0
    if not allow_agent_here:
        remaining_agent_rounds = 0
    planned_agent = remaining_agent_rounds

    # Reuse the fastest verified cached winner immediately whenever no new agent rounds remain!
    if planned_agent == 0 and prev_best is not None:
        pk, hit = prev_best
        cached_spv = cache.load_spv(pk)
        if cached_spv:
            best_gws_raw = hit.get("best_gws") or list(gws)
            best_gws = (int(best_gws_raw[0]), int(best_gws_raw[1]), int(best_gws_raw[2]))
            if tui_on:
                t = VibeJitTUI(name, 1, BUDGET_USD, enabled=True, hot_rank=hot_rank, hot_total=hot_total, share_pct=share_pct)
                t.base_us = hit.get("base_us")
                t.best_us = hit.get("best_us")
                t.total_cost_usd = load_budget().get("spent_usd", 0.0)
                t.finish(hit.get("winner", "cache"), hit.get("speedup", 1.0), cache_hit=True, max_abs_err=hit.get("max_abs_err", 0.0))
            return cached_spv, int(hit.get("subgroup_size", 32)), best_gws, hit.get("best_src", slang_src)

    next_total_rounds = prev_rounds_done + planned_agent
    mode_sig = f"vk_v5|cm=dyn2+split|auto=1:{auto_trials_cap}|agent={int(planned_agent > 0)}:{next_total_rounds}"
    fp_key = kernel_fingerprint(prog_key or slang_src, gws, lws, name=name, dtype_sig=mode_sig)

    # Snapshot initial writable buffers + capture golden output from baseline
    if verifier is not None and verifier.active:
        verifier.snapshot_initial()
        t_golden = dispatch_fn(base_spv, 32, gws)
        verifier.capture_golden()
    else:
        t_golden = dispatch_fn(base_spv, 32, gws)

    # Never burn LLM budget/latency on tiny kernels (< 0.5ms total step GPU time)
    if allow_agent_here and (t_golden * max(1, calls)) < 500.0:
        allow_agent_here = False
        planned_agent = 0

    # Scale timing repeats so heavy conv kernels tune fast
    bench_reps = 1 if (t_golden > 20000.0) else (2 if t_golden > 3000.0 else 3)
    in_set = set(ins)
    has_inplace_out = any(s in in_set for s in outs)

    def _eval_candidate(
        spv: bytes,
        sg: int,
        cand_gws: Tuple[int, int, int],
        fp16_accum: bool = False,
    ) -> Tuple[bool, bool, float, float, str]:
        if verifier is not None and verifier.active:
            verifier.restore_initial()
        t0_us = dispatch_fn(spv, sg, cand_gws)
        if t0_us <= 0:
            return False, False, -1.0, float("inf"), "vk_dispatch failed"
        vr_ok, vr_err, vr_msg = True, 0.0, ""
        if verifier is not None and verifier.active:
            if fp16_accum:
                vr = verifier.verify_current(atol=1e-2, rtol=1e-2, max_l2_rel=0.015, min_cos=0.9998)
            else:
                vr = verifier.verify_current(atol=1e-3, rtol=1e-3, max_l2_rel=0.005, min_cos=0.99995)
            vr_ok, vr_err, vr_msg = vr.verified, vr.max_abs_err, vr.error
        if not vr_ok:
            return True, False, t0_us, vr_err, vr_msg
        # Measure clean warm median GPU time (always take warm samples when fast, even if baseline was slow!)
        eff_reps = 3 if (t0_us < 15000.0) else bench_reps
        samples = []
        for _ in range(eff_reps):
            if has_inplace_out and verifier is not None and verifier.active:
                verifier.restore_initial()
            ti = dispatch_fn(spv, sg, cand_gws)
            if ti > 0:
                samples.append(ti)
        med_us = float(statistics.median(samples)) if samples else t0_us
        return True, True, med_us, vr_err, ""

    tui = VibeJitTUI(
        name,
        max(2, auto_trials_cap) + planned_agent,
        BUDGET_USD,
        enabled=tui_on,
        hot_rank=hot_rank,
        hot_total=hot_total,
        share_pct=share_pct,
    )
    tui.total_cost_usd = load_budget().get("spent_usd", 0.0)

    try:
        # Stage 1: Verified Parametric LoopNest Schedule Auto-Tuner (NO LLM!)
        # If an auto-tuned winner is ALREADY cached for this (prog_key, gws) and we're running
        # an agent pass, seed directly from the cached auto winner instead of re-sweeping!
        seeded_best = None
        if allow_agent_here:
            prev_best = cache.get_best_for_prog(prog_key, gws)
            if prev_best is not None:
                pk, pe = prev_best
                pspv = cache.load_spv(pk)
                if pspv:
                    pg = pe.get("best_gws") or list(gws)
                    pl = pe.get("best_lws") or list(lws)
                    seeded_best = ScheduleTrial(
                        idx=0,
                        stage=str(pe.get("winner", "cached")),
                        opts=list(pe.get("best_opts") or []),
                        subgroup_size=int(pe.get("subgroup_size", 32)),
                        gws=(int(pg[0]), int(pg[1]), int(pg[2])),
                        lws=(int(pl[0]), int(pl[1]), int(pl[2])),
                        ok=True,
                        verified=True,
                        time_us=float(pe.get("best_us", t_golden)),
                        max_abs_err=float(pe.get("max_abs_err", 0.0)),
                        rationale="seeded from cached verified winner",
                        spv=pspv,
                        slang_src=str(pe.get("best_src", slang_src)),
                    )

        if seeded_best is not None:
            # Re-measure seeded winner live on current buffers to get an apples-to-apples baseline
            s_fp16 = ("GL_KHR_cooperative_matrix" in (seeded_best.slang_src or "") or "xmx_" in str(seeded_best.stage))
            ok_s, ver_s, t_s, err_s, msg_s = _eval_candidate(seeded_best.spv, seeded_best.subgroup_size, seeded_best.gws, fp16_accum=s_fp16)
            if ok_s and ver_s:
                seeded_best.time_us = t_s
                seeded_best.max_abs_err = err_s
                best_auto = seeded_best
                auto_trials = [seeded_best]
                tui.total_steps = 1 + planned_agent
                tui.update(seeded_best.stage, True, t_s, verified=True, note="seeded")
            else:
                seeded_best = None

        if seeded_best is None:
            base_applied = ()
            if prg_uop is not None and getattr(prg_uop, "src", None):
                ki = getattr(prg_uop.src[0], "arg", None)
                base_applied = tuple(getattr(ki, "applied_opts", ()) or ())
            best_auto, auto_trials = run_parametric_autotune(
                preopt_ast=preopt_ast,
                renderer=renderer,
                base_spv=base_spv,
                base_src=slang_src,
                base_gws=gws,
                base_lws=lws,
                eval_candidate=_eval_candidate,
                on_trial=lambda tr: tui.update(
                    tr.stage,
                    tr.ok,
                    tr.time_us,
                    verified=tr.verified,
                    note="*BEST*" if (tr.ok and tr.verified and tui.best_us is not None and tr.time_us is not None and tr.time_us <= tui.best_us) else (tr.error[:24] if not tr.verified else ""),
                ),
                max_trials=auto_trials_cap,
                base_applied_opts=base_applied,
            )

        base_us = auto_trials[0].time_us if (auto_trials and auto_trials[0].time_us) else max(t_golden, 1.0)
        best_spv = best_auto.spv
        best_sg = best_auto.subgroup_size
        best_gws = best_auto.gws
        best_lws = best_auto.lws
        best_src = best_auto.slang_src or slang_src
        best_us = best_auto.time_us or base_us
        best_err = best_auto.max_abs_err
        best_opts = list(best_auto.opts)
        winner = best_auto.stage

        # Stage 2: Incremental Verified Reasoning GPU Agent (continues from prior wins + feedback!)
        # Skip LLM when our universal hardware CoopMat compiler (`xmx_*`) ALREADY won — save LLM budget
        # for non-CoopMat bottlenecks (GroupNorm, LayerNorm, Softmax, RoPE, MaxPool, Attention bwd, megakernels)!
        if winner.startswith("xmx_") or "GL_KHR_cooperative_matrix" in (best_src or ""):
            planned_agent = 0
        agent_records: List[Dict[str, Any]] = []
        feedback_log: List[str] = list(prev_feedback_hist[-4:])
        has_glslc = bool(shutil.which("glslc"))
        hw = get_hardware_profile()
        clean_ref_src, clean_ref_grid = ("", None)
        if planned_agent > 0 and preopt_ast is not None and renderer is not None:
            clean_ref_src, clean_ref_grid = render_clean_reference(preopt_ast, renderer)
        if planned_agent > 0 and best_src:
            for r_step in range(1, planned_agent + 1):
                r = prev_rounds_done + r_step
                t0 = time.time()
                ir_now = extract_kernel_loopnest_from_uop(
                    name=name,
                    ast_or_prg=prg_uop if prg_uop is not None else preopt_ast,
                    slang_src=best_src,
                    grid=best_gws,
                    local_size=best_lws,
                    subgroup_size=best_sg,
                    opts=best_opts,
                    outs=outs,
                    ins=ins,
                    flops=flops,
                    bytes_moved=bytes_moved,
                    ast_key=prog_key,
                )
                try:
                    cand_src, cand_lang, cand_sg, cand_grid, hyp, meta, ext_mode = propose_kernel_rewrite(
                        ir=ir_now,
                        slang_src=best_src,
                        base_us=base_us,
                        best_us=best_us,
                        round_idx=r,
                        total_rounds=next_total_rounds,
                        prev_feedback="\n".join(feedback_log[-4:]),
                        has_glslc=has_glslc,
                        clean_ref_src=clean_ref_src,
                        clean_ref_grid=clean_ref_grid,
                    )
                except Exception as e:
                    tui.update(f"agent-r{r}", False, None, note=str(e)[:28])
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": str(e)[:160]})
                    break

                cost = float(meta["cost_usd"])
                tot = float(meta["total_spent_usd"])
                if not cand_src:
                    feedback_log.append(f"R{r}: PARSE FAIL — output had no valid ```glsl``` or ```slang``` compute shader block.")
                    tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="parse fail")
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": "no shader block", "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2)})
                    continue

                ok_c, cand_spv, err_c, _cms = compile_shader_to_spv(cand_src, lang=cand_lang)
                if not ok_c:
                    # Fast 3-second non-reasoning syntax/type repair pass before wasting a reasoning round!
                    try:
                        fixed_src, rep_meta = repair_shader_compile_error(cand_src, cand_lang, err_c)
                        cost += float(rep_meta.get("cost_usd", 0.0))
                        tot = float(rep_meta.get("total_spent_usd", tot))
                        if fixed_src:
                            ok_c2, cand_spv2, err_c2, _cms2 = compile_shader_to_spv(fixed_src, lang=cand_lang)
                            if ok_c2:
                                cand_src, ok_c, cand_spv, err_c = fixed_src, ok_c2, cand_spv2, err_c2
                            else:
                                err_c = err_c2
                    except Exception:
                        pass
                if not ok_c:
                    feedback_log.append(f"R{r} ({cand_lang}): COMPILE ERROR ({hyp[:80]}):\n{err_c[:450]}")
                    tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note=f"{cand_lang} err")
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": err_c[:240], "hypothesis": f"[{cand_lang}] {hyp}", "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2)})
                    continue

                eff_cand_gws = cand_grid if cand_grid is not None else best_gws
                eff_cand_lws = _parse_wg_from_shader(cand_src, best_lws)
                if eff_cand_lws[0] * eff_cand_lws[1] * eff_cand_lws[2] > hw.max_wg_invocations:
                    feedback_log.append(f"R{r}: INVALID workgroup {eff_cand_lws} (>{hw.max_wg_invocations} threads).")
                    tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="wg>limit")
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": "wg>limit", "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2)})
                    continue

                uses_fp16 = ("GL_KHR_cooperative_matrix" in cand_src or "float16_t" in cand_src)
                ok_r, ver_r, cand_us, merr_r, emsg_r = _eval_candidate(cand_spv, cand_sg, eff_cand_gws, fp16_accum=uses_fp16)
                is_best = ok_r and ver_r and cand_us < best_us
                if not ok_r:
                    feedback_log.append(f"R{r} ({cand_lang}, grid={eff_cand_gws}, wg={eff_cand_lws}, sg={cand_sg}): DISPATCH FAILED: {emsg_r}")
                elif not ver_r:
                    feedback_log.append(
                        f"R{r} ({cand_lang}, grid={eff_cand_gws}, wg={eff_cand_lws}, sg={cand_sg}, hyp={hyp[:80]}): "
                        f"VERIFICATION FAILED ({emsg_r})! Check exact indexing/strides/bounds/barriers."
                    )
                elif is_best:
                    feedback_log.append(
                        f"R{r} ({cand_lang}, grid={eff_cand_gws}, wg={eff_cand_lws}, sg={cand_sg}): "
                        f"NEW BEST {best_us:.1f}us -> {cand_us:.1f}us ({base_us/cand_us:.2f}x vs base, err={merr_r:.1e})! Push even further!"
                    )
                else:
                    feedback_log.append(
                        f"R{r} ({cand_lang}, grid={eff_cand_gws}, wg={eff_cand_lws}, sg={cand_sg}, hyp={hyp[:80]}): "
                        f"VERIFIED but slower ({cand_us:.1f}us vs best {best_us:.1f}us). Try a bigger structural win!"
                    )

                agent_records.append({
                    "round": r,
                    "ok": ok_r,
                    "verified": ver_r,
                    "time_us": round(cand_us, 3) if ok_r else None,
                    "max_abs_err": merr_r if ok_r else None,
                    "error": emsg_r[:180],
                    "hypothesis": f"[{cand_lang}:{ext_mode} g={eff_cand_gws} wg={eff_cand_lws}] {hyp}",
                    "cost_usd": cost,
                    "elapsed_s": round(time.time() - t0, 2),
                })
                tui.update(
                    f"agent-r{r}",
                    ok_r,
                    cand_us if ok_r else None,
                    verified=ver_r,
                    run_cost_usd=cost,
                    total_cost_usd=tot,
                    note="*BEST*" if is_best else (emsg_r[:24] if not ver_r else hyp[:24]),
                )
                if is_best:
                    best_us, best_sg, best_spv, best_gws, best_lws, best_src, best_err, winner = (
                        cand_us, cand_sg, cand_spv, eff_cand_gws, eff_cand_lws, cand_src, merr_r, f"agent-r{r}"
                    )
    finally:
        # ALWAYS restore golden outputs so live training tensors remain pristine!
        if verifier is not None and verifier.active:
            verifier.restore_golden()

    speedup = round(base_us / max(best_us, 1e-6), 3)
    tui.finish(winner, speedup, cache_hit=False, max_abs_err=best_err)

    final_ir = extract_kernel_loopnest_from_uop(
        name=name,
        ast_or_prg=prg_uop if prg_uop is not None else preopt_ast,
        slang_src=best_src,
        grid=best_gws,
        local_size=best_lws,
        subgroup_size=best_sg,
        opts=best_opts,
        outs=outs,
        ins=ins,
        flops=flops,
        bytes_moved=bytes_moved,
        ast_key=prog_key,
    )
    entry = {
        "ok": True,
        "verified": True,
        "name": name,
        "key": fp_key,
        "prog_key": prog_key,
        "base_us": round(base_us, 3),
        "best_us": round(best_us, 3),
        "speedup": speedup,
        "max_abs_err": best_err,
        "subgroup_size": best_sg,
        "orig_gws": list(gws),
        "best_gws": list(best_gws),
        "best_lws": list(best_lws),
        "best_opts": best_opts,
        "winner": winner,
        "share_pct": round(share_pct, 2),
        "calls": calls,
        "best_src": best_src,
        "run_cost_usd": round(tui.run_cost_usd, 8),
        "agent_rounds_done": next_total_rounds if planned_agent > 0 else prev_rounds_done,
        "agent_feedback": feedback_log[-6:],
    }
    cache.put(fp_key, entry, spv_bytes=best_spv)
    # Also attach updated feedback history onto prev_best if it stayed the fastest so future runs remember!
    if planned_agent > 0 and prev_best is not None and prev_best[0] != fp_key:
        pk, pe = prev_best
        pe = dict(pe)
        pe["agent_rounds_done"] = next_total_rounds
        pe["agent_feedback"] = feedback_log[-6:]
        cache.put(pk, pe)
    _export_viewer_json(final_ir, entry, auto_trials, best_auto, agent_records)
    return best_spv, best_sg, best_gws, best_src


def optimize_slang_kernel(
    name: str,
    slang_src: str,
    base_spv: bytes,
    gws: Tuple[int, int, int],
    bench_spv: Callable[[bytes, int], float],
    flops: float = 0.0,
    bytes_moved: float = 0.0,
) -> Tuple[bytes, int, str]:
    """Backwards-compatible standalone entry point."""
    spv, sg, _gws, src = optimize_hot_kernel(
        name=name,
        prog_key="",
        slang_src=slang_src,
        base_spv=base_spv,
        gws=gws,
        lws=(1, 1, 1),
        dispatch_fn=lambda s, subg, _g: bench_spv(s, subg),
        flops=flops,
        bytes_moved=bytes_moved,
    )
    return spv, sg, src
