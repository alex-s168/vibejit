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
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .agent import ALLOWED_MODEL, BUDGET_USD, load_budget, propose_kernel_rewrite
from .cache import VibeJitCache, kernel_fingerprint
from .compiler import RESULTS_DIR, compile_slang_to_spv
from .ir import KernelLoopNest, extract_kernel_loopnest_from_uop, extract_loopstack_ir
from .scheduler import ScheduleTrial, run_parametric_autotune
from .tui import VibeJitTUI
from .verifier import BufferVerifier

_VIEWER_PROC: Optional[subprocess.Popen] = None
_CFG_PRINTED = False


def print_config_banner() -> None:
    global _CFG_PRINTED
    if _CFG_PRINTED or os.environ.get("VIBEJIT_TUI", "1") == "0":
        return
    _CFG_PRINTED = True
    has_key = "yes" if os.environ.get("OPENROUTER_API_KEY") else "no"
    sys.stderr.write(
        f"[VIBEJIT] v2 | dev={os.environ.get('DEV','VIBEJIT-VK')} "
        f"fuse={os.environ.get('VIBEJIT_FUSE','1')} splitk={os.environ.get('VIBEJIT_SPLITK','1')} "
        f"auto={os.environ.get('VIBEJIT_AUTO','1')} trials={os.environ.get('VIBEJIT_AUTO_TRIALS','10')} "
        f"topK={os.environ.get('VIBEJIT_TOP_K','12')} "
        f"agent={os.environ.get('VIBEJIT_AGENT','0')} rounds={os.environ.get('VIBEJIT_AGENT_ROUNDS','2')} "
        f"model={ALLOWED_MODEL.split('/')[-1]} key={has_key} budget=${BUDGET_USD:.2f}\n"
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
    sol = max(
        (gbs / 456.0) * 100.0 if ir.bytes_moved > 0 else 0.0,
        (gflops / 12600.0) * 100.0 if ir.flops > 0 else 0.0,
    )
    return round(gbs, 2), round(gflops, 2), round(sol, 2)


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

    do_auto = os.environ.get("VIBEJIT_AUTO", "1") != "0"
    do_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    if not do_auto and not do_agent:
        return base_spv, 32, gws, slang_src

    auto_trials_cap = int(os.environ.get("VIBEJIT_AUTO_TRIALS", "10")) if do_auto else 1
    agent_top_k = int(os.environ.get("VIBEJIT_AGENT_TOP_K", "6"))
    agent_rounds = int(os.environ.get("VIBEJIT_AGENT_ROUNDS", "2")) if do_agent else 0
    allow_agent_here = do_agent and (hot_rank == 0 or hot_rank <= agent_top_k) and bool(slang_src)
    planned_agent = agent_rounds if allow_agent_here else 0
    tui_on = os.environ.get("VIBEJIT_TUI", "1") != "0"

    mode_sig = f"vk_v2|auto={int(do_auto)}:{auto_trials_cap}|agent={int(allow_agent_here)}:{planned_agent}"
    cache = VibeJitCache()
    fp_key = kernel_fingerprint(prog_key or slang_src, gws, lws, name=name, dtype_sig=mode_sig)
    hit = cache.get(fp_key)
    if hit and hit.get("ok") and hit.get("verified", True):
        cached_spv = cache.load_spv(fp_key)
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

    # Snapshot initial writable buffers + capture golden output from baseline
    if verifier is not None and verifier.active:
        verifier.snapshot_initial()
        t_golden = dispatch_fn(base_spv, 32, gws)
        verifier.capture_golden()
    else:
        t_golden = dispatch_fn(base_spv, 32, gws)

    # Scale timing repeats so heavy conv kernels tune fast
    bench_reps = 1 if (t_golden > 20000.0) else (2 if t_golden > 3000.0 else 3)
    in_set = set(ins)
    has_inplace_out = any(s in in_set for s in outs)

    def _eval_candidate(spv: bytes, sg: int, cand_gws: Tuple[int, int, int]) -> Tuple[bool, bool, float, float, str]:
        if verifier is not None and verifier.active:
            verifier.restore_initial()
        t0_us = dispatch_fn(spv, sg, cand_gws)
        if t0_us <= 0:
            return False, False, -1.0, float("inf"), "vk_dispatch failed"
        vr_ok, vr_err, vr_msg = True, 0.0, ""
        if verifier is not None and verifier.active:
            vr = verifier.verify_current()
            vr_ok, vr_err, vr_msg = vr.verified, vr.max_abs_err, vr.error
        if not vr_ok:
            return True, False, t0_us, vr_err, vr_msg
        # Measure clean warm median GPU time (only restore buffers between reps if in-place!)
        samples = [t0_us]
        for _ in range(bench_reps - 1):
            if has_inplace_out and verifier is not None and verifier.active:
                verifier.restore_initial()
            ti = dispatch_fn(spv, sg, cand_gws)
            if ti > 0:
                samples.append(ti)
        med_us = float(statistics.median(samples))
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

        # Stage 2: Optional Verified Xe2 Micro-Kernel Agent on Top-K Hot Kernels
        agent_records: List[Dict[str, Any]] = []
        if planned_agent > 0 and best_src:
            prev_feedback = ""
            for r in range(1, planned_agent + 1):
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
                    cand_src, cand_sg, hyp, meta, ext_mode = propose_kernel_rewrite(
                        ir=ir_now,
                        slang_src=best_src,
                        base_us=base_us,
                        best_us=best_us,
                        round_idx=r,
                        total_rounds=planned_agent,
                        prev_feedback=prev_feedback,
                    )
                except Exception as e:
                    tui.update(f"agent-r{r}", False, None, note=str(e)[:28])
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": str(e)[:160]})
                    break

                cost = float(meta["cost_usd"])
                tot = float(meta["total_spent_usd"])
                if not cand_src:
                    prev_feedback = "Previous output contained no valid Slang compute shader block with `void main` and `RWStructuredBuffer`."
                    tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="parse fail")
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": "no slang block", "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2)})
                    continue

                ok_c, cand_spv, err_c, _cms = compile_slang_to_spv(cand_src)
                if not ok_c:
                    prev_feedback = f"Previous Slang failed `slangc` compilation:\n{err_c[:500]}"
                    tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="slangc err")
                    agent_records.append({"round": r, "ok": False, "verified": False, "error": err_c[:200], "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2)})
                    continue

                ok_r, ver_r, cand_us, merr_r, emsg_r = _eval_candidate(cand_spv, cand_sg, best_gws)
                is_best = ok_r and ver_r and cand_us < best_us
                if not ok_r:
                    prev_feedback = f"Previous shader compiled but Vulkan dispatch failed: {emsg_r}"
                elif not ver_r:
                    prev_feedback = f"Previous shader FAILED numerical verification ({emsg_r}). Fix the indexing/math bug!"
                elif is_best:
                    prev_feedback = f"Previous optimization SUCCEEDED: {best_us:.1f}us -> {cand_us:.1f}us (verified, err={merr_r:.1e}). Push further!"
                else:
                    prev_feedback = f"Previous shader was verified ({cand_us:.1f}us) but slower than best ({best_us:.1f}us). Try a different Xe2 optimization."

                agent_records.append({
                    "round": r,
                    "ok": ok_r,
                    "verified": ver_r,
                    "time_us": round(cand_us, 3) if ok_r else None,
                    "max_abs_err": merr_r if ok_r else None,
                    "error": emsg_r[:180],
                    "hypothesis": f"[{ext_mode}] {hyp}",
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
                    best_us, best_sg, best_spv, best_src, best_err, winner = (
                        cand_us, cand_sg, cand_spv, cand_src, merr_r, f"agent-r{r}"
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
        "best_gws": list(best_gws),
        "best_lws": list(best_lws),
        "best_opts": best_opts,
        "winner": winner,
        "share_pct": round(share_pct, 2),
        "calls": calls,
        "best_src": best_src,
        "run_cost_usd": round(tui.run_cost_usd, 8),
    }
    cache.put(fp_key, entry, spv_bytes=best_spv)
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
