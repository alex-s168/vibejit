"""
Unified Auto + DeepSeek V4.1 Flash 1214 Optimizer for vibejit.
  - Operates on LoopStackIR + Slang compute source + SPIR-V 1.6
  - Uses real hardware GPU timestamps & VK_EXT_subgroup_size_control (SIMD16/32)
  - Streams live progress/sparkline/cost to stderr TUI
  - Exports structured LoopStack IR + Slang codegen + metrics JSON for loopnest-viewer
  - Auto-launches `loopnest-viewer` from PATH when VIBEJIT_VIEWER=1
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .agent import ALLOWED_MODEL, BUDGET_USD, call_agent, extract_json, extract_slang_or_patch, load_budget, load_guides
from .cache import VibeJitCache, kernel_fingerprint
from .compiler import RESULTS_DIR, compile_slang_to_spv
from .ir import LoopStackIR, extract_loopstack_ir
from .tui import VibeJitTUI

_VIEWER_PROC: Optional[subprocess.Popen] = None
_CFG_PRINTED = False


def print_config_banner() -> None:
    global _CFG_PRINTED
    if _CFG_PRINTED or os.environ.get("VIBEJIT_TUI", "1") == "0":
        return
    _CFG_PRINTED = True
    has_key = "yes" if os.environ.get("OPENROUTER_API_KEY") else "no"
    sys.stderr.write(
        f"[VIBEJIT] cfg | dev={os.environ.get('DEV','?')} auto={os.environ.get('VIBEJIT_AUTO','1')} "
        f"agent={os.environ.get('VIBEJIT_AGENT','0')} rounds={os.environ.get('VIBEJIT_AGENT_ROUNDS','1')} "
        f"viewer={os.environ.get('VIBEJIT_VIEWER','0')} model={ALLOWED_MODEL.split('/')[-1]} "
        f"key={has_key} budget=${BUDGET_USD:.2f}\n"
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
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            )
            sys.stderr.write(f"[VIBEJIT] viewer -> {RESULTS_DIR}\n")
            sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[VIBEJIT] warn: viewer launch failed: {e}\n")


def _export_viewer_json(ir: LoopStackIR, entry: Dict[str, Any]) -> None:
    def _perf(t_us: Optional[float]) -> Tuple[float, float, float]:
        if not t_us or t_us <= 0:
            return 0.0, 0.0, 0.0
        sec = t_us * 1e-6
        gbs = (ir.bytes_moved / sec) / 1e9 if ir.bytes_moved > 0 else 0.0
        gflops = (ir.flops / sec) / 1e9 if ir.flops > 0 else 0.0
        sol = max((gbs / 456.0) * 100.0 if ir.bytes_moved > 0 else 0.0, (gflops / 12600.0) * 100.0 if ir.flops > 0 else 0.0)
        return round(gbs, 2), round(gflops, 2), round(sol, 2)

    b_gbs, b_gf, b_sol = _perf(entry.get("best_us"))
    out = {
        "kernel": ir.name,
        "category": "vibejit-vk",
        "flops": ir.flops,
        "bytes_moved": ir.bytes_moved,
        "params": {"grid": ir.grid, "wg": ir.schedule.workgroup_size, "sg": ir.schedule.subgroup_size},
        "baseline": {"time_us": entry.get("base_us"), "verified": True},
        "best_auto": {"time_us": entry.get("best_us"), "schedule": ir.to_dict()},
        "best": {
            "stage": entry.get("winner", "base"),
            "time_us": entry.get("best_us"),
            "gb_s": b_gbs,
            "gflops": b_gf,
            "sol_pct": b_sol,
            "glsl": entry.get("best_src", ""),
            "schedule": ir.to_dict(),
        },
        "trials": [
            {
                "stage": "auto", "idx": i, "ok": t.get("ok", False), "verified": t.get("ok", False),
                "time_us": t.get("time_us"), "gb_s": _perf(t.get("time_us"))[0],
                "gflops": _perf(t.get("time_us"))[1], "sol_pct": _perf(t.get("time_us"))[2],
                "error": t.get("error", ""), "rationale": t.get("stage", ""),
            }
            for i, t in enumerate(entry.get("trials", []))
            if not str(t.get("stage", "")).startswith("agent-")
        ],
        "agent_history": [
            {
                "round": i + 1, "ok": t.get("ok", False), "verified": t.get("ok", False),
                "time_us": t.get("time_us"), "gb_s": _perf(t.get("time_us"))[0],
                "gflops": _perf(t.get("time_us"))[1], "sol_pct": _perf(t.get("time_us"))[2],
                "error": t.get("error", ""), "hypothesis": t.get("hypothesis", ""),
                "cost_usd": t.get("cost_usd", 0.0), "elapsed_s": t.get("elapsed_s", 0.0),
            }
            for i, t in enumerate(entry.get("trials", []))
            if str(t.get("stage", "")).startswith("agent-")
        ],
    }
    try:
        (RESULTS_DIR / f"{ir.name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except OSError:
        pass


def optimize_slang_kernel(
    name: str,
    slang_src: str,
    base_spv: bytes,
    gws: Tuple[int, int, int],
    bench_spv: Callable[[bytes, int], float],
    flops: float = 0.0,
    bytes_moved: float = 0.0,
) -> Tuple[bytes, int, str]:
    """
    Single unified optimizer for every DEV=VIBEJIT-VK kernel:
      1. SHA-256 cache lookup (keyed by AST/src + grid + mode)
      2. Real Xe2 subgroup_size sweep (SIMD32 vs SIMD16)
      3. Optional DeepSeek V4.1 Flash 1214 LoopStack IR + Slang patch-mode loop
    Returns (best_spv, best_subgroup_size, best_slang_src).
    """
    print_config_banner()
    maybe_launch_viewer()

    do_auto = os.environ.get("VIBEJIT_AUTO", "1") != "0"
    do_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    if not do_auto and not do_agent:
        return base_spv, 32, slang_src

    rounds = int(os.environ.get("VIBEJIT_AGENT_ROUNDS", "1")) if do_agent else 0
    min_us = float(os.environ.get("VIBEJIT_MIN_US", "15.0"))
    tui_on = os.environ.get("VIBEJIT_TUI", "1") != "0"
    mode_sig = f"vk_slang|auto={int(do_auto)}|agent={int(do_agent)}|rounds={rounds}"

    cache = VibeJitCache()
    key = kernel_fingerprint(slang_src, gws, (32,), name=name, dtype_sig=mode_sig)
    hit = cache.get(key)
    if hit and hit.get("ok"):
        spv_file = cache.cache_dir / f"{key}.spv"
        if spv_file.exists():
            if tui_on:
                t = VibeJitTUI(name, 1, BUDGET_USD, enabled=True)
                t.best_us = hit.get("best_us")
                t.total_cost_usd = load_budget().get("spent_usd", 0.0)
                t.finish(hit.get("winner", "cache"), hit.get("speedup", 1.0), cache_hit=True)
            return spv_file.read_bytes(), int(hit.get("subgroup_size", 32)), hit.get("best_src", slang_src)

    base_us = bench_spv(base_spv, 32)
    run_agent = do_agent and base_us >= min_us and bool(slang_src)
    planned_agent = rounds if run_agent else 0

    tui = VibeJitTUI(name, (2 if do_auto else 1) + planned_agent, BUDGET_USD, enabled=tui_on)
    tui.total_cost_usd = load_budget().get("spent_usd", 0.0)
    tui.update("sg32", base_us > 0, base_us if base_us > 0 else None)

    best_spv, best_sg, best_src, best_us, winner = base_spv, 32, slang_src, base_us, "sg32"
    trials: List[Dict[str, Any]] = [{"stage": "sg32", "ok": base_us > 0, "time_us": round(base_us, 3)}]

    if do_auto:
        sg16_us = bench_spv(base_spv, 16)
        ok16 = sg16_us > 0
        is_best = ok16 and sg16_us < best_us
        trials.append({"stage": "sg16", "ok": ok16, "time_us": round(sg16_us, 3) if ok16 else None})
        tui.update("sg16", ok16, sg16_us if ok16 else None, note="*BEST*" if is_best else "")
        if is_best:
            best_us, best_sg, winner = sg16_us, 16, "sg16"

    if run_agent and planned_agent > 0:
        sys_prompt = (
            "You are an expert Intel Xe2 Slang/Vulkan kernel engineer optimizing `vibejit` compute kernels "
            "(compiled with `slangc -target spirv -profile spirv_1_6 -O3` on Intel Arc B580 / Mesa ANV 26.3.2).\n"
            "Output:\n"
            "1. ```json```: {\"hypothesis\": \"1-line Xe2 reason\", \"subgroup_size\": 16 or 32}\n"
            "2. Incremental SEARCH/REPLACE patch blocks OR a full ```slang``` shader.\n"
            "Preserve exact `[[vk::binding(i, 0)]]` bindings, entry `main`, and mathematical output.\n"
            f"\n---\n{load_guides()}\n"
        )
        for r in range(1, planned_agent + 1):
            t0 = time.time()
            ir_now = extract_loopstack_ir(name, best_src, gws, best_sg, flops=flops, bytes_moved=bytes_moved)
            user_msg = (
                f"Kernel `{name}` | Round {r}/{planned_agent} | Best: {best_us:.2f} us (base {base_us:.2f} us)\n\n"
                f"LoopStack IR:\n```\n{ir_now.to_text()}\n```\n\n"
                f"Slang source:\n```slang\n{best_src}\n```\nPropose a faster, numerically identical optimization!"
            )
            try:
                text, meta = call_agent([{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}])
            except Exception as e:
                tui.update(f"agent-r{r}", False, None, note=str(e)[:28])
                trials.append({"stage": f"agent-r{r}", "ok": False, "error": str(e)[:120]})
                break

            obj = extract_json(text) or {}
            hyp = str(obj.get("hypothesis", ""))
            cand_sg = int(obj.get("subgroup_size") or best_sg)
            if cand_sg not in (16, 32):
                cand_sg = best_sg
            cost = float(meta["cost_usd"])
            tot = float(meta["total_spent_usd"])

            cand_src, _mode = extract_slang_or_patch(best_src, text)
            if not cand_src:
                tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="no slang")
                trials.append({"stage": f"agent-r{r}", "ok": False, "error": "no slang block", "cost_usd": cost})
                continue

            ok_c, cand_spv, err_c, _cms = compile_slang_to_spv(cand_src)
            if not ok_c:
                tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot, note="slangc fail")
                trials.append({"stage": f"agent-r{r}", "ok": False, "error": err_c[:140], "cost_usd": cost, "hypothesis": hyp})
                continue

            cand_us = bench_spv(cand_spv, cand_sg)
            ok_r = cand_us > 0
            is_best = ok_r and cand_us < best_us
            trials.append({
                "stage": f"agent-r{r}", "ok": ok_r, "time_us": round(cand_us, 3) if ok_r else None,
                "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(time.time() - t0, 2),
            })
            tui.update(f"agent-r{r}", ok_r, cand_us if ok_r else None, run_cost_usd=cost, total_cost_usd=tot, note="*BEST*" if is_best else hyp[:28])
            if is_best:
                best_us, best_sg, best_spv, best_src, winner = cand_us, cand_sg, cand_spv, cand_src, f"agent-r{r}"

    speedup = round(base_us / max(best_us, 1e-6), 3)
    tui.finish(winner, speedup, cache_hit=False)
    final_ir = extract_loopstack_ir(name, best_src, gws, best_sg, flops=flops, bytes_moved=bytes_moved)

    try:
        (cache.cache_dir / f"{key}.spv").write_bytes(best_spv)
    except OSError:
        pass
    entry = {
        "ok": True, "name": name, "key": key,
        "base_us": round(base_us, 3), "best_us": round(best_us, 3),
        "speedup": speedup, "subgroup_size": best_sg, "winner": winner,
        "best_src": best_src, "run_cost_usd": round(tui.run_cost_usd, 8), "trials": trials,
    }
    cache.put(key, entry)
    _export_viewer_json(final_ir, entry)
    return best_spv, best_sg, best_src
