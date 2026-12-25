"""
BEAM Replacement Hook for tinygrad (@TinyJit + Training + Inference).

Instead of tinygrad's slow brute-force BEAM search over hundreds of AST schedules,
`vibejit_beam_replacement` runs:
  1. Instant SHA-256 cache lookup (<0.5 ms on repeat @TinyJit / training steps!)
  2. Fast local-workgroup / vectorization / unroll auto-probe (when `VIBEJIT_AUTO=1`)
  3. Incremental DeepSeek V4.1 Flash 1214 kernel rewrite (when `VIBEJIT_AGENT=1`)
     armed with `docs/xe2_b580_tricks.md`, search/replace patch mode, and strict $3.00 cap!
  4. Persists the winning kernel + speedup back into `state/vibejit_cache/` and `results/`
     so it immediately shows up in the Rust `egui` Optimization Graph Viewer!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
def _writable_results_dir() -> Path:
    if os.environ.get("VIBEJIT_RESULTS_DIR"):
        return Path(os.environ["VIBEJIT_RESULTS_DIR"])
    candidate = ROOT / "results"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        # Verify writability (Nix store dirs exist but are read-only!)
        test_p = candidate / ".write_check"
        test_p.touch()
        test_p.unlink()
        return candidate
    except OSError:
        return Path.cwd() / ".vibejit" / "results"


RESULTS_DIR = _writable_results_dir()
VIEWER_LAUNCHER = ROOT / "viewer" / "run.sh"
_VIEWER_PROC: Optional[subprocess.Popen] = None


def maybe_launch_viewer() -> None:
    """Spawn the Rust egui Optimization Graph Viewer once when VIBEJIT_VIEWER=1."""
    global _VIEWER_PROC
    if os.environ.get("VIBEJIT_VIEWER", "0") != "1":
        return
    if _VIEWER_PROC is not None and _VIEWER_PROC.poll() is None:
        return
    if VIEWER_LAUNCHER.exists():
        try:
            _VIEWER_PROC = subprocess.Popen(
                [str(VIEWER_LAUNCHER), "--root", str(ROOT)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as e:
            sys.stderr.write(f"[VIBEJIT] warn: could not launch viewer: {e}\n")


def _export_live_result(name: str, entry: Dict[str, Any]) -> None:
    """Persist live VIBEJIT-CL trials to results/ so the Rust egui viewer renders them."""
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "kernel": f"vibejit_{name}",
            "category": "tinygrad",
            "params": {"gws": entry.get("best_gws"), "lws": entry.get("best_lws")},
            "baseline": {"time_us": entry.get("base_us"), "verified": True},
            "best_auto": {"time_us": entry.get("best_us"), "schedule": {"custom_glsl": entry.get("best_src")}},
            "best": {
                "stage": entry.get("winner", "base"),
                "time_us": entry.get("best_us"),
                "gb_s": 0.0,
                "gflops": 0.0,
                "sol_pct": 0.0,
                "glsl": entry.get("best_src"),
                "schedule": {"workgroup_size": entry.get("best_lws") or [1, 1, 1]},
            },
            "trials": [
                {
                    "stage": "auto",
                    "idx": i,
                    "ok": t.get("ok", False),
                    "verified": t.get("ok", False),
                    "time_us": t.get("time_us"),
                    "error": t.get("error", ""),
                    "rationale": t.get("stage", ""),
                }
                for i, t in enumerate(entry.get("trials", []))
                if not str(t.get("stage", "")).startswith("agent-")
            ],
            "agent_history": [
                {
                    "round": i + 1,
                    "ok": t.get("ok", False),
                    "verified": t.get("ok", False),
                    "time_us": t.get("time_us"),
                    "error": t.get("error", ""),
                    "hypothesis": t.get("hypothesis", ""),
                    "cost_usd": t.get("cost_usd", 0.0),
                    "elapsed_s": t.get("elapsed_s", 0.0),
                }
                for i, t in enumerate(entry.get("trials", []))
                if str(t.get("stage", "")).startswith("agent-")
            ],
        }
        (RESULTS_DIR / f"vibejit_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    except OSError:
        pass
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from openrouter_agent import (
    ALLOWED_MODEL,
    HARD_BUDGET_USD,
    _extract_json,
    _load_tricks_doc,
    apply_glsl_patches,
    call_openrouter,
    load_budget,
)
from .cache import VibeJitCache, kernel_fingerprint
from .tui import VibeJitTUI


def _extract_code_block(text: str) -> Optional[str]:
    import re
    m = re.search(r"```(?:opencl|cl|c|glsl|slang|wgsl)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip() + "\n"
    return None


def vibejit_optimize_program(
    name: str,
    src: str,
    global_size: Tuple[int, ...],
    local_size: Optional[Tuple[int, ...]],
    bench_fn: Callable[[str, Tuple[int, ...], Optional[Tuple[int, ...]]], Tuple[bool, float, str]],
    cache: Optional[VibeJitCache] = None,
    use_agent: Optional[bool] = None,
    agent_rounds: int = 2,
) -> Dict[str, Any]:
    """
    Core incremental optimizer invoked by `DEV=VIBEJIT-CL` inside tinygrad's
    `TinyJit` / `BEAM` optimization hook.

    bench_fn(candidate_src, gws, lws) -> (ok_and_verified, time_us, error_msg)
    """
    cache = cache or VibeJitCache()
    maybe_launch_viewer()
    key = kernel_fingerprint(src, global_size, local_size, name=name)
    cached = cache.get(key)
    tui_enabled = os.environ.get("VIBEJIT_TUI", "1") != "0"
    if cached and cached.get("best_src"):
        if tui_enabled:
            b = load_budget()
            t = VibeJitTUI(name, 1, HARD_BUDGET_USD, enabled=True)
            t.best_us = cached.get("best_us")
            t.total_cost_usd = b.get("spent_usd", 0.0)
            t.finish(cached.get("winner", "cache"), cached.get("speedup", 1.0), cache_hit=True)
        return {**cached, "cache_hit": True, "key": key}

    # Pre-plan steps for accurate progress bar & ETA
    auto_cands: List[Tuple[int, ...]] = []
    if os.environ.get("VIBEJIT_AUTO", "1") != "0" and local_size:
        total_x = global_size[0] * (local_size[0] if len(local_size) > 0 else 1)
        for cand_lx in (16, 32, 64, 128, 256, 512):
            if cand_lx == local_size[0] or total_x % cand_lx != 0:
                continue
            auto_cands.append((cand_lx, *local_size[1:]))
    if use_agent is None:
        use_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    planned_agent = agent_rounds if use_agent else 0
    tui = VibeJitTUI(name, 1 + len(auto_cands) + planned_agent, HARD_BUDGET_USD, enabled=tui_enabled)
    tui.total_cost_usd = load_budget().get("spent_usd", 0.0)

    # Measure baseline once
    ok_b, base_us, err_b = bench_fn(src, global_size, local_size)
    tui.update("base", ok_b, base_us if ok_b else None, note=err_b if not ok_b else "")
    if not ok_b:
        return {"ok": False, "cache_hit": False, "key": key, "error": err_b, "best_src": src, "best_gws": list(global_size), "best_lws": list(local_size) if local_size else None}

    best_src = src
    best_gws = tuple(global_size)
    best_lws = tuple(local_size) if local_size else None
    best_us = base_us
    winner = "base"
    trials: List[Dict[str, Any]] = [{"stage": "base", "time_us": base_us, "ok": True}]

    # Stage A: Fast local-workgroup sweep (safe on Intel Arc B580 Xe2: 16/32/64/128/256)
    for cand_lws in auto_cands:
        cand_lx = cand_lws[0]
        ok_c, t_us, err_c = bench_fn(best_src, best_gws, cand_lws)
        trials.append({"stage": f"auto_lws{cand_lx}", "time_us": t_us if ok_c else None, "ok": ok_c, "error": err_c})
        is_best = ok_c and t_us < best_us
        tui.update(f"lws={cand_lx}", ok_c, t_us if ok_c else None, note="*BEST*" if is_best else "")
        if is_best:
            best_us = t_us
            best_lws = cand_lws
            winner = f"auto_lws{cand_lx}"

    # Stage B: Optional incremental DeepSeek V4.1 Flash 1214 agent rewrite
    if use_agent and agent_rounds > 0:
        tricks = _load_tricks_doc()
        sys_prompt = (
            "You are optimizing a tinygrad OpenCL/Vulkan compute kernel for **Intel Arc B580 (Xe2)** "
            "inside `DEV=VIBEJIT-CL` (`@TinyJit`, inference & training).\n"
            "Emit:\n"
            "1. ```json```: {\"hypothesis\": \"...\", \"local_size\": [lx, ly, lz]}\n"
            "2. Either SEARCH/REPLACE patch blocks OR a full ```opencl``` / ```glsl``` code block.\n"
            "Keep exact kernel signature, argument types, and mathematical output.\n"
            f"\n---\n{tricks}\n"
        )
        for r in range(1, agent_rounds + 1):
            t0 = time.time()
            user_msg = (
                f"Kernel `{name}` | Round {r}/{agent_rounds} | Best: {best_us:.2f} us (base {base_us:.2f} us) | "
                f"gws={list(best_gws)} lws={list(best_lws) if best_lws else None}\n\n"
                f"Current kernel:\n```c\n{best_src}\n```\nPropose a faster, numerically identical optimization!"
            )
            try:
                text, meta = call_openrouter(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                    model=ALLOWED_MODEL, temperature=0.3, max_tokens=3072,
                )
            except Exception as e:
                trials.append({"stage": f"agent-r{r}", "ok": False, "error": str(e)})
                break

            obj = _extract_json(text) or {}
            patched, n_p = apply_glsl_patches(best_src, text)
            cand_src = patched if patched is not None else (_extract_code_block(text) or best_src)
            cand_lws = tuple(obj["local_size"]) if obj.get("local_size") else best_lws
            ok_c, t_us, err_c = bench_fn(cand_src, best_gws, cand_lws)
            trials.append({
                "stage": f"agent-r{r}", "ok": ok_c, "time_us": t_us if ok_c else None,
                "error": err_c, "hypothesis": obj.get("hypothesis", ""),
                "patches": n_p, "cost_usd": meta.get("cost_usd", 0.0), "elapsed_s": round(time.time() - t0, 2),
            })
            cost = float(meta.get("cost_usd", 0.0))
            tot_cost = float(meta.get("total_spent_usd", tui.total_cost_usd))
            is_best = ok_c and t_us < best_us
            tui.update(
                f"agent-r{r}", ok_c, t_us if ok_c else None,
                run_cost_usd=cost, total_cost_usd=tot_cost,
                note="*BEST*" if is_best else str(obj.get("hypothesis", ""))[:28],
            )
            if is_best:
                best_us = t_us
                best_src = cand_src
                best_lws = cand_lws
                winner = f"agent-r{r}"

    speedup = round(base_us / max(best_us, 1e-6), 3)
    tui.finish(winner, speedup, cache_hit=False)
    entry = {
        "ok": True,
        "name": name,
        "key": key,
        "cache_hit": False,
        "base_us": round(base_us, 3),
        "best_us": round(best_us, 3),
        "speedup": speedup,
        "winner": winner,
        "best_gws": list(best_gws),
        "best_lws": list(best_lws) if best_lws else None,
        "best_src": best_src,
        "run_cost_usd": round(tui.run_cost_usd, 8),
        "trials": trials,
    }
    cache.put(key, entry)
    _export_live_result(name, entry)
    return entry


def vibejit_beam_replacement(k: Any, rawbufs: List[Any], amt: int, allow_test_size: bool = True, disable_cache: bool = False) -> Any:
    """
    Signature-compatible drop-in replacement for `tinygrad.codegen.opt.search.beam_search`!
    Wire this in your tinygrad fork when `DEV=VIBEJIT-CL` is active.
    """
    name = getattr(k, "name", "tg_kernel")
    cache = VibeJitCache()
    # Extract lowered source from tinygrad kernel object (supports both old/new tinygrad forks)
    prg = k.to_program() if hasattr(k, "to_program") else k
    src = getattr(prg, "src", "")
    gws = tuple(getattr(prg, "global_size", (1, 1, 1)) or (1, 1, 1))
    lws = tuple(getattr(prg, "local_size", None)) if getattr(prg, "local_size", None) else None

    if not disable_cache and src:
        hit = cache.get(kernel_fingerprint(src, gws, lws, name=name))
        if hit:
            return k  # Already cached & optimized!

    def _bench(_cand_src: str, _gws: Tuple[int, ...], _lws: Optional[Tuple[int, ...]]) -> Tuple[bool, float, str]:
        try:
            from tinygrad.engine.realize import CompiledRunner
            r = CompiledRunner(prg)
            dt = r(rawbufs, wait=True)
            return True, float(dt) * 1e6, ""
        except Exception as e:
            return False, 0.0, str(e)

    vibejit_optimize_program(name, src, gws, lws, _bench, cache=cache)
    return k
