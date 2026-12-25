"""
LoopNest Evaluation, Automated Exploration, and Expert-Guided Agent Loop.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from codegen import candidate_schedules, compile_kernel_to_glsl
from ir import LoopNestSchedule, validate_schedule
from llama3_kernels import KernelTestCase
from openrouter_agent import load_budget, propose_optimization
from roofline import PerfMetrics, compute_metrics
from vulkan_backend import compile_glsl_to_spv, run_spv

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "shaders"
RESULTS_DIR = ROOT / "results"


def _verify_outputs(tc: KernelTestCase, gpu_outs: List[Optional[np.ndarray]], ref_outs: List[np.ndarray]) -> Tuple[bool, float, float, str]:
    max_abs = 0.0
    max_rel = 0.0
    for idx, (out_i, ref) in enumerate(zip(tc.output_indices, ref_outs)):
        got = gpu_outs[out_i]
        if got is None:
            return False, 1e9, 1e9, f"missing output buffer {out_i}"
        expected_len = ref.size
        if got.size < expected_len:
            return False, 1e9, 1e9, f"output {out_i} too short ({got.size} < {expected_len})"
        got_v = got[:expected_len].reshape(ref.shape)
        if not np.all(np.isfinite(got_v)):
            return False, 1e9, 1e9, f"non-finite values in output {out_i}"
        diff = np.abs(got_v - ref)
        a_err = float(np.max(diff))
        denom = np.maximum(np.abs(ref), 1e-6)
        r_err = float(np.max(diff / denom))
        max_abs = max(max_abs, a_err)
        max_rel = max(max_rel, r_err)
        ok = np.allclose(got_v, ref, atol=tc.kernel.atol, rtol=tc.kernel.rtol)
        if not ok:
            return False, max_abs, max_rel, f"mismatch out[{idx}]: max_abs={a_err:.3e} > atol={tc.kernel.atol:.1e} (max_rel={r_err:.3e})"
    return True, max_abs, max_rel, "ok"


def evaluate_schedule(
    tc: KernelTestCase,
    sched: LoopNestSchedule,
    ref_outs: Optional[List[np.ndarray]] = None,
    warmup: int = 5,
    iters: int = 20,
    tag: str = "eval",
) -> Dict[str, Any]:
    k = tc.kernel
    legal, reason = validate_schedule(k, sched)
    if not legal:
        return {"ok": False, "verified": False, "error": f"illegal schedule: {reason}"}

    try:
        glsl, grid, push_hex = compile_kernel_to_glsl(k, sched)
    except Exception as e:
        return {"ok": False, "verified": False, "error": f"codegen error: {e}"}

    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    spv_path = SHADERS_DIR / f"{k.name}_{tag}.spv"
    comp_path = SHADERS_DIR / f"{k.name}_{tag}.comp"
    ok_c, err_c, compile_ms = compile_glsl_to_spv(glsl, spv_path, comp_path)
    if not ok_c:
        return {"ok": False, "verified": False, "compile_ms": compile_ms, "error": f"glslc error: {err_c}", "glsl": glsl}

    if ref_outs is None:
        ref_outs = tc.ref_fn(tc.inputs)

    buffers: List[Tuple[int, Optional[np.ndarray], bool]] = []
    out_set = set(tc.output_indices)
    in_idx = 0
    for b_i, b_sz in enumerate(tc.buffer_sizes):
        if b_i in out_set:
            buffers.append((b_sz, None, True))
        else:
            buffers.append((b_sz, tc.inputs[in_idx], False))
            in_idx += 1

    ok_r, stats, gpu_outs = run_spv(
        spv_path,
        grid=grid,
        buffers=buffers,
        subgroup_size=sched.subgroup_size,
        push_hex=push_hex,
        warmup=warmup,
        iters=iters,
    )
    if not ok_r:
        return {"ok": False, "verified": False, "error": f"vk error: {stats.get('error', '')}", "glsl": glsl}

    verified, max_abs, max_rel, v_msg = _verify_outputs(tc, gpu_outs, ref_outs)
    metrics = compute_metrics(
        k.flops, k.bytes_moved,
        median_ms=float(stats["median_ms"]),
        min_ms=float(stats["min_ms"]),
        p95_ms=float(stats["p95_ms"]),
        used_xmx=sched.use_coop_mat,
    )
    return {
        "ok": True,
        "verified": verified,
        "compile_ms": compile_ms,
        "cache_hit": err_c == "cache_hit",
        "error": "" if verified else v_msg,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "metrics": metrics,
        "time_us": metrics.time_ms * 1000.0,
        "gb_s": metrics.gb_s,
        "gflops": metrics.gflops,
        "sol_pct": metrics.sol_pct,
        "grid": list(grid),
        "glsl": glsl,
        "schedule": sched.to_dict(),
    }


def _result_file(kernel_name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / f"{kernel_name}.json"


def save_kernel_result(kernel_name: str, data: Dict[str, Any]) -> None:
    _result_file(kernel_name).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_kernel_result(kernel_name: str) -> Optional[Dict[str, Any]]:
    p = _result_file(kernel_name)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def explore_kernel(tc: KernelTestCase, warmup: int = 5, iters: int = 20) -> Dict[str, Any]:
    k = tc.kernel
    ref_outs = tc.ref_fn(tc.inputs)
    print(f"\n=== Explore: {k.name} ({k.description}) ===")
    print(k.to_loopstack_text())

    # Evaluate baseline first
    base_res = evaluate_schedule(tc, k.default_schedule, ref_outs=ref_outs, warmup=warmup, iters=iters, tag="base")
    if not base_res["ok"] or not base_res["verified"]:
        print(f"  [BASE FAIL] {base_res.get('error')}")
    else:
        print(f"  [BASE] {base_res['metrics'].summary()} | err={base_res['max_abs_err']:.2e}")

    best_res = base_res if (base_res.get("ok") and base_res.get("verified")) else None
    best_sched = k.default_schedule if best_res else None
    trials: List[Dict[str, Any]] = []

    cands = candidate_schedules(k)
    for i, sched in enumerate(cands):
        res = evaluate_schedule(tc, sched, ref_outs=ref_outs, warmup=warmup, iters=iters, tag=f"auto_{i}")
        rec = {
            "stage": "auto",
            "idx": i,
            "ok": res["ok"],
            "verified": res["verified"],
            "time_us": res.get("time_us"),
            "gb_s": res.get("gb_s"),
            "gflops": res.get("gflops"),
            "sol_pct": res.get("sol_pct"),
            "error": res.get("error", ""),
            "rationale": sched.rationale,
        }
        trials.append(rec)
        if res["ok"] and res["verified"]:
            improved = best_res is None or res["time_us"] < best_res["time_us"]
            mark = " *BEST*" if improved else ""
            print(f"  [{i:2d}] {res['metrics'].summary()} | {sched.rationale}{mark}")
            if improved:
                best_res = res
                best_sched = sched
        else:
            print(f"  [{i:2d}] FAIL | {sched.rationale} | {res.get('error','')[:100]}")

    summary = {
        "kernel": k.name,
        "category": k.category,
        "params": k.params,
        "flops": k.flops,
        "bytes_moved": k.bytes_moved,
        "baseline": {
            "time_us": base_res.get("time_us"),
            "gb_s": base_res.get("gb_s"),
            "gflops": base_res.get("gflops"),
            "sol_pct": base_res.get("sol_pct"),
            "verified": base_res.get("verified", False),
        },
        "best_auto": {
            "time_us": best_res.get("time_us") if best_res else None,
            "gb_s": best_res.get("gb_s") if best_res else None,
            "gflops": best_res.get("gflops") if best_res else None,
            "sol_pct": best_res.get("sol_pct") if best_res else None,
            "max_abs_err": best_res.get("max_abs_err") if best_res else None,
            "grid": best_res.get("grid") if best_res else None,
            "schedule": best_sched.to_dict() if best_sched else None,
            "glsl": best_res.get("glsl") if best_res else None,
        },
        "best": {
            "stage": "auto",
            "time_us": best_res.get("time_us") if best_res else None,
            "gb_s": best_res.get("gb_s") if best_res else None,
            "gflops": best_res.get("gflops") if best_res else None,
            "sol_pct": best_res.get("sol_pct") if best_res else None,
            "max_abs_err": best_res.get("max_abs_err") if best_res else None,
            "grid": best_res.get("grid") if best_res else None,
            "schedule": best_sched.to_dict() if best_sched else None,
            "glsl": best_res.get("glsl") if best_res else None,
        },
        "trials": trials,
    }
    if best_res and base_res.get("time_us"):
        sp = base_res["time_us"] / best_res["time_us"]
        print(f"  => Best auto: {best_res['time_us']:.2f} us ({best_res['sol_pct']:.1f}% SOL), {sp:.2f}x vs baseline")
    save_kernel_result(k.name, summary)
    return summary


def run_agent_optimization(tc: KernelTestCase, rounds: int = 3, warmup: int = 5, iters: int = 25) -> Dict[str, Any]:
    k = tc.kernel
    data = load_kernel_result(k.name)
    if not data or not data.get("best", {}).get("schedule"):
        data = explore_kernel(tc, warmup=warmup, iters=iters)

    ref_outs = tc.ref_fn(tc.inputs)
    best_sched = LoopNestSchedule.from_dict(data["best"]["schedule"])
    best_eval = evaluate_schedule(tc, best_sched, ref_outs=ref_outs, warmup=warmup, iters=iters, tag="agent_seed")
    if not best_eval["ok"] or not best_eval["verified"]:
        print(f"  [WARN] Could not re-evaluate seed for {k.name}: {best_eval.get('error')}")
        return data

    best_metrics: PerfMetrics = best_eval["metrics"]
    best_glsl: str = best_eval["glsl"]
    best_grid: Tuple[int, int, int] = tuple(best_eval["grid"])  # type: ignore

    print(f"\n=== Agent Optimize (dsv4.1-flash-1214): {k.name} | seed {best_metrics.time_ms*1000:.2f} us ({best_metrics.sol_pct:.1f}% SOL) ===")
    history: List[Dict[str, Any]] = data.setdefault("agent_history", [])

    for r in range(1, rounds + 1):
        t0 = time.time()
        try:
            prop_sched, meta = propose_optimization(k, best_sched, best_metrics, best_glsl, best_grid, history, r)
        except Exception as e:
            print(f"  [r{r}] API/Budget error: {e}")
            break

        if prop_sched is None:
            print(f"  [r{r}] Parse fail ({meta.get('error','')[:100]}) | spent=${meta.get('total_spent_usd',0):.5f}")
            history.append({"round": r, "verified": False, "error": meta.get("error", ""), "cost_usd": meta.get("cost_usd", 0.0)})
            continue

        res = evaluate_schedule(tc, prop_sched, ref_outs=ref_outs, warmup=warmup, iters=iters, tag=f"agent_r{r}")
        dt = time.time() - t0
        hyp = meta.get("hypothesis", "")
        cost = meta.get("cost_usd", 0.0)
        tot = meta.get("total_spent_usd", 0.0)

        rec = {
            "round": r,
            "ok": res["ok"],
            "verified": res["verified"],
            "time_us": res.get("time_us"),
            "gb_s": res.get("gb_s"),
            "gflops": res.get("gflops"),
            "sol_pct": res.get("sol_pct"),
            "error": res.get("error", ""),
            "hypothesis": hyp,
            "cost_usd": cost,
            "elapsed_s": round(dt, 2),
        }
        history.append(rec)

        if res["ok"] and res["verified"]:
            old_us = best_metrics.time_ms * 1000.0
            new_us = res["time_us"]
            improved = new_us < old_us
            gain = old_us / new_us if new_us > 0 else 1.0
            mark = f" *NEW BEST ({gain:.2f}x)*" if improved else ""
            cms = res.get("compile_ms", 0.0)
            print(f"  [r{r}] {res['metrics'].summary()} | c={cms:.1f}ms iter={dt:.1f}s | ${cost:.5f} (tot ${tot:.5f}) | {hyp[:55]}{mark}")
            if improved:
                best_sched = prop_sched
                best_metrics = res["metrics"]
                best_glsl = res["glsl"]
                best_grid = tuple(res["grid"])  # type: ignore
                data["best"] = {
                    "stage": f"agent-r{r}",
                    "time_us": new_us,
                    "gb_s": res["gb_s"],
                    "gflops": res["gflops"],
                    "sol_pct": res["sol_pct"],
                    "max_abs_err": res["max_abs_err"],
                    "grid": list(best_grid),
                    "schedule": best_sched.to_dict(),
                    "glsl": best_glsl,
                    "hypothesis": hyp,
                }
        else:
            print(f"  [r{r}] FAIL | ${cost:.5f} (tot ${tot:.5f}) | {res.get('error','')[:110]}")

        save_kernel_result(k.name, data)

    return data
