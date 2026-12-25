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
import shutil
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
_CFG_PRINTED = False


def _print_config_banner() -> None:
    """Print a single startup configuration line to stderr once per process."""
    global _CFG_PRINTED
    if _CFG_PRINTED or os.environ.get("VIBEJIT_TUI", "1") == "0":
        return
    _CFG_PRINTED = True
    short_m = ALLOWED_MODEL.split("/")[-1]
    has_key = "yes" if (os.environ.get("OPENROUTER_API_KEY") or (ROOT / ".env").exists()) else "no"
    auto = os.environ.get("VIBEJIT_AUTO", "1")
    agent = os.environ.get("VIBEJIT_AGENT", "0")
    viewer = os.environ.get("VIBEJIT_VIEWER", "0")
    max_c = os.environ.get("VIBEJIT_MAX_CANDS", "auto")
    sys.stderr.write(
        f"[VIBEJIT] cfg | dev={os.environ.get('DEV','?')} auto={auto} agent={agent} viewer={viewer} "
        f"cands={max_c} model={short_m} key={has_key} budget=${HARD_BUDGET_USD:.2f} results={RESULTS_DIR}\n"
    )
    sys.stderr.flush()


def maybe_launch_viewer() -> None:
    """Spawn the Rust egui Optimization Graph Viewer once when VIBEJIT_VIEWER=1."""
    global _VIEWER_PROC
    if os.environ.get("VIBEJIT_VIEWER", "0") != "1":
        return
    if _VIEWER_PROC is not None and _VIEWER_PROC.poll() is None:
        return
    launcher: Optional[Path] = None
    if os.environ.get("VIBEJIT_VIEWER_BIN"):
        launcher = Path(os.environ["VIBEJIT_VIEWER_BIN"])
    elif (which_v := shutil.which("loopnest-viewer")):
        launcher = Path(which_v)
    elif (ROOT / "viewer" / "target" / "release" / "loopnest-viewer").exists() and VIEWER_LAUNCHER.exists():
        launcher = VIEWER_LAUNCHER

    if launcher and launcher.exists():
        try:
            view_root = RESULTS_DIR.parent if RESULTS_DIR.name == "results" else ROOT
            _VIEWER_PROC = subprocess.Popen(
                [str(launcher), "--root", str(view_root)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            sys.stderr.write(f"[VIBEJIT] viewer launched ({launcher}) -> watching {RESULTS_DIR}\n")
            sys.stderr.flush()
        except Exception as e:
            sys.stderr.write(f"[VIBEJIT] warn: could not launch viewer: {e}\n")
    else:
        sys.stderr.write("[VIBEJIT] warn: VIBEJIT_VIEWER=1 set, but viewer binary not found (set VIBEJIT_VIEWER_BIN)\n")
        sys.stderr.flush()


def _export_live_result(name: str, entry: Dict[str, Any]) -> None:
    """Persist live VIBEJIT-CL trials to results/ so the Rust egui viewer renders them."""
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        flops = float(entry.get("flops") or 0.0)
        bytes_moved = float(entry.get("bytes_moved") or 0.0)

        def _calc_perf(time_us: Optional[float]) -> Tuple[float, float, float]:
            if not time_us or time_us <= 0.0:
                return 0.0, 0.0, 0.0
            sec = time_us * 1e-6
            gbs = (bytes_moved / sec) / 1e9 if bytes_moved > 0 else 0.0
            gflops = (flops / sec) / 1e9 if flops > 0 else 0.0
            # Intel Arc B580 (Xe2): 456 GB/s peak GDDR6, ~12.6 TFLOPS FP32 vector peak
            sol_mem = (gbs / 456.0) * 100.0 if bytes_moved > 0 else 0.0
            sol_cmp = (gflops / 12600.0) * 100.0 if flops > 0 else 0.0
            return round(gbs, 2), round(gflops, 2), round(max(sol_mem, sol_cmp), 2)

        b_gbs, b_gf, b_sol = _calc_perf(entry.get("best_us"))
        out = {
            "kernel": f"vibejit_{name}",
            "category": "tinygrad",
            "flops": flops,
            "bytes_moved": bytes_moved,
            "params": {"gws": entry.get("best_gws"), "lws": entry.get("best_lws")},
            "baseline": {"time_us": entry.get("base_us"), "verified": True},
            "best_auto": {"time_us": entry.get("best_us"), "schedule": {"custom_glsl": entry.get("best_src")}},
            "best": {
                "stage": entry.get("winner", "base"),
                "time_us": entry.get("best_us"),
                "gb_s": b_gbs,
                "gflops": b_gf,
                "sol_pct": b_sol,
                "glsl": entry.get("best_src"),
                "schedule": {
                    "workgroup_size": entry.get("best_lws") or [1, 1, 1],
                    "subgroup_size": entry.get("subgroup_size", 32),
                    "loopstack_ir": entry.get("loopstack_ir", ""),
                },
            },
            "trials": [
                {
                    "stage": "auto",
                    "idx": i,
                    "ok": t.get("ok", False),
                    "verified": t.get("ok", False),
                    "time_us": t.get("time_us"),
                    "gb_s": _calc_perf(t.get("time_us"))[0],
                    "gflops": _calc_perf(t.get("time_us"))[1],
                    "sol_pct": _calc_perf(t.get("time_us"))[2],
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
                    "gb_s": _calc_perf(t.get("time_us"))[0],
                    "gflops": _calc_perf(t.get("time_us"))[1],
                    "sol_pct": _calc_perf(t.get("time_us"))[2],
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
    k_flops = 0.0
    k_bytes = 0.0
    _print_config_banner()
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
        "flops": k_flops,
        "bytes_moved": k_bytes,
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


def vibejit_beam_replacement(k: Any, rawbufs: List[Any], amt: int, allow_test_size: bool = True, disable_cache: bool = False, var_vals: Optional[Dict[str, int]] = None) -> Any:
    """
    Signature-compatible drop-in replacement for `tinygrad.codegen.opt.search.beam_search`!
    Uses modern tinygrad's `_try_compile`, `_time_program`, and `get_kernel_actions` directly
    on the Intel Arc B580 with SHA-256 caching + live stderr TUI + Rust egui viewer export.
    """
    var_vals = var_vals or {}
    cache = VibeJitCache()
    ast_arg = getattr(getattr(k, "ast", None), "arg", None)
    ast_key = str(getattr(getattr(k, "ast", None), "key", "")) or str(id(k))
    raw_name = getattr(ast_arg, "name", None) or getattr(k, "name", None) or ""
    if not raw_name or raw_name == "test":
        import hashlib
        name = "k_" + hashlib.sha256(ast_key.encode("utf-8")).hexdigest()[:6]
    else:
        name = str(raw_name)
    tui_enabled = os.environ.get("VIBEJIT_TUI", "1") != "0"

    try:
        from tinygrad.codegen.opt import search as tg_search
    except Exception:
        return k

    # Fast cache check keyed by AST + device + optimization mode (auto vs agent rounds)
    dev_sig = ""
    try:
        dev_sig = str(k.ren.target.device)
    except Exception:
        dev_sig = os.environ.get("DEV", "")
    mode_sig = f"dev={dev_sig}|auto={os.environ.get('VIBEJIT_AUTO','1')}|agent={os.environ.get('VIBEJIT_AGENT','0')}|rounds={os.environ.get('VIBEJIT_AGENT_ROUNDS','1')}"
    key = kernel_fingerprint(ast_key, (amt,), None, name=name, dtype_sig=mode_sig)
    _print_config_banner()
    maybe_launch_viewer()

    if not disable_cache:
        hit = cache.get(key)
        if hit and hit.get("ok"):
            if tui_enabled:
                b = load_budget()
                t = VibeJitTUI(name, 1, HARD_BUDGET_USD, enabled=True)
                t.best_us = hit.get("best_us")
                t.total_cost_usd = b.get("spent_usd", 0.0)
                t.finish(hit.get("winner", "cache"), hit.get("speedup", 1.0), cache_hit=True)
            # Instant replay via saved opt objects/indices (zero full search!)
            try:
                ret = k.copy()
                for opt_idx in hit.get("opt_indices", []):
                    acts = list(tg_search.get_kernel_actions(ret, include_0=False).values())
                    if 0 <= opt_idx < len(acts):
                        ret = acts[opt_idx]
                return ret
            except Exception:
                return k

    try:
        rawbufs_alloc = tg_search._ensure_buffer_alloc(rawbufs)
        _, base_comp = tg_search._try_compile((0, k))
    except Exception as e:
        if tui_enabled:
            t = VibeJitTUI(name, 1, HARD_BUDGET_USD, enabled=True)
            t.update("base", False, None, note=str(e)[:36])
        return k

    if base_comp is None:
        return k

    base_prg, _ = base_comp
    # Extract FLOPs & memory bytes from tinygrad's ProgramSpec estimates for real GB/s, GFLOP/s, SOL%
    k_flops = 0.0
    k_bytes = 0.0
    try:
        from tinygrad.uop.ops import sym_infer
        est = base_prg.src[0].arg.estimates
        if est is not None:
            k_flops = float(sym_infer(est.ops, var_vals))
            k_bytes = float(sym_infer(est.mem, var_vals))
    except Exception:
        pass
    try:
        base_tms = tg_search._time_program(base_prg, var_vals, rawbufs_alloc, allow_test_size=allow_test_size, cnt=3)
        base_us = min(base_tms) * 1e6
    except Exception as e:
        if tui_enabled:
            t = VibeJitTUI(name, 1, HARD_BUDGET_USD, enabled=True)
            t.update("base", False, None, note=str(e)[:36])
        return k

    if not (base_us < float("inf")):
        return k

    use_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
    min_agent_us = float(os.environ.get("VIBEJIT_MIN_US", "15.0"))
    run_agent_here = use_agent and base_us >= min_agent_us
    agent_rounds = int(os.environ.get("VIBEJIT_AGENT_ROUNDS", "1")) if run_agent_here else 0

    # Gather LoopNest/tinygrad optimization actions (LOCAL, UPCAST, UNROLL, GROUP, TC...)
    try:
        actions = list(tg_search.get_kernel_actions(k, include_0=False).items())
    except Exception:
        actions = []
    # In agent mode, keep the blind sweep tiny (default 3) so the LLM drives optimization fast!
    default_cands = 3 if run_agent_here else max(6, amt * 3)
    if os.environ.get("VIBEJIT_AUTO", "1") == "0":
        default_cands = 0
    max_cands = max(0, min(len(actions), int(os.environ.get("VIBEJIT_MAX_CANDS", str(default_cands)))))
    actions = actions[:max_cands]

    tui = VibeJitTUI(name, 1 + len(actions) + agent_rounds, HARD_BUDGET_USD, enabled=tui_enabled)
    tui.total_cost_usd = load_budget().get("spent_usd", 0.0)
    tui.update("base", True, base_us)

    best_sched = k
    best_us = base_us
    best_opt_chain: List[int] = []
    winner = "base"
    trials: List[Dict[str, Any]] = [{"stage": "base", "time_us": round(base_us, 3), "ok": True}]

    for idx, (act_id, cand_sched) in enumerate(actions):
        try:
            _, comp = tg_search._try_compile((idx + 1, cand_sched))
            if comp is None:
                trials.append({"stage": f"opt{act_id}", "ok": False, "error": "compile failed"})
                tui.update(f"opt{act_id}", False, None, note="compile fail")
                continue
            cand_prg, _ = comp
            tms = tg_search._time_program(
                cand_prg, var_vals, rawbufs_alloc,
                early_stop=(best_us / 1e6) * 1.8,
                allow_test_size=allow_test_size, cnt=2,
            )
            t_us = min(tms) * 1e6
            ok = t_us < float("inf")
        except Exception as e:
            t_us = float("inf")
            ok = False
            trials.append({"stage": f"opt{act_id}", "ok": False, "error": str(e)[:100]})
            tui.update(f"opt{act_id}", False, None, note=str(e)[:28])
            continue

        is_best = ok and t_us < best_us
        trials.append({"stage": f"opt{act_id}", "ok": ok, "time_us": round(t_us, 3) if ok else None})
        tui.update(f"opt{act_id}", ok, t_us if ok else None, note="*BEST*" if is_best else "")
        if is_best:
            best_us = t_us
            best_sched = cand_sched
            best_opt_chain = [idx]
            winner = f"opt{act_id}"

    # Stage B: Expert-guided DeepSeek V4.1 Flash 1214 multi-step LoopNest schedule search!
    if run_agent_here and agent_rounds > 0:
        tricks = _load_tricks_doc()
        sys_prompt = (
            "You are an expert GPU compiler engineer guiding **tinygrad** `Scheduler` optimizations "
            "(`LOCAL`, `UPCAST`, `UNROLL`, `GROUP`, `TC`) for Intel Arc B580 (Xe2).\n"
            "Given the current best kernel timing and the list of legal next actions, pick **up to 3 promising action indices** "
            "to try next as JSON:\n"
            "```json\n{\"hypothesis\": \"1-line Xe2 reason\", \"pick_indices\": [0, 4, 7]}\n```\n"
            f"\n---\n{tricks}\n"
        )
        for r in range(1, agent_rounds + 1):
            t0 = time.time()
            try:
                next_acts = list(tg_search.get_kernel_actions(best_sched, include_0=False).items())
            except Exception:
                break
            if not next_acts:
                break
            act_summary = "\n".join(
                f"  [{i}] act_id={aid} | {str(getattr(sc, 'applied_opts', [])[-1:] or '')[:80]}"
                for i, (aid, sc) in enumerate(next_acts[:48])
            )
            user_msg = (
                f"Kernel `{name}` | Round {r}/{agent_rounds} | Best: {best_us:.2f} us (base {base_us:.2f} us, "
                f"{base_us/max(best_us,1e-6):.2f}x) | applied={len(getattr(best_sched, 'applied_opts', []))}\n"
                f"Legal next actions:\n{act_summary}\n"
                "Pick up to 3 indices most likely to beat the current best on Intel Arc B580 (Xe2)!"
            )
            try:
                text, meta = call_openrouter(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                    model=ALLOWED_MODEL, temperature=0.3, max_tokens=512,
                )
            except Exception as e:
                tui.update(f"agent-r{r}", False, None, note=str(e)[:28])
                trials.append({"stage": f"agent-r{r}", "ok": False, "error": str(e)[:120]})
                break

            obj = _extract_json(text) or {}
            picks = [int(x) for x in (obj.get("pick_indices") or []) if isinstance(x, (int, float)) and 0 <= int(x) < len(next_acts)][:3]
            hyp = str(obj.get("hypothesis", ""))
            cost = float(meta.get("cost_usd", 0.0))
            tot_cost = float(meta.get("total_spent_usd", tui.total_cost_usd))

            round_best_us = best_us
            round_best_sched = best_sched
            round_best_idx: Optional[int] = None
            for p_idx in picks:
                aid, cand_sc = next_acts[p_idx]
                try:
                    _, comp = tg_search._try_compile((1000 + r * 10 + p_idx, cand_sc))
                    if comp is None:
                        continue
                    c_prg, _ = comp
                    tms = tg_search._time_program(
                        c_prg, var_vals, rawbufs_alloc,
                        early_stop=(round_best_us / 1e6) * 1.8,
                        allow_test_size=allow_test_size, cnt=2,
                    )
                    t_us = min(tms) * 1e6
                    if t_us < round_best_us:
                        round_best_us = t_us
                        round_best_sched = cand_sc
                        round_best_idx = p_idx
                except Exception:
                    continue

            improved = round_best_idx is not None and round_best_us < best_us
            trials.append({
                "stage": f"agent-r{r}",
                "ok": True,
                "time_us": round(round_best_us, 3),
                "hypothesis": hyp,
                "cost_usd": cost,
                "elapsed_s": round(time.time() - t0, 2),
            })
            tui.update(
                f"agent-r{r}", True, round_best_us,
                run_cost_usd=cost, total_cost_usd=tot_cost,
                note="*BEST*" if improved else hyp[:28],
            )
            if improved and round_best_idx is not None:
                best_us = round_best_us
                best_sched = round_best_sched
                best_opt_chain.append(round_best_idx)
                winner = f"agent-r{r}"

    speedup = round(base_us / max(best_us, 1e-6), 3)
    tui.finish(winner, speedup, cache_hit=False)

    # Extract real rendered OpenCL/GPU source from the winning program for the viewer's Codegen tab
    best_src = ""
    try:
        win_prg = base_prg
        if winner != "base":
            _, win_comp = tg_search._try_compile((9999, best_sched))
            if win_comp is not None:
                win_prg, _ = win_comp
        # tinygrad ProgramSpec stores rendered source on src[2].arg or src[0].arg.src
        for candidate in (
            getattr(getattr(win_prg, "src", [None])[0], "arg", None),
            win_prg,
        ):
            s_txt = getattr(candidate, "src", None)
            if isinstance(s_txt, str) and len(s_txt) > 10:
                best_src = s_txt
                break
        if not best_src and hasattr(win_prg, "src") and isinstance(win_prg.src, tuple):
            for node in win_prg.src:
                a = getattr(node, "arg", None)
                if isinstance(a, str) and ("__kernel" in a or "void " in a or "main(" in a):
                    best_src = a
                    break
    except Exception:
        best_src = ""

    entry = {
        "ok": True,
        "name": name,
        "key": key,
        "cache_hit": False,
        "flops": k_flops,
        "bytes_moved": k_bytes,
        "base_us": round(base_us, 3),
        "best_us": round(best_us, 3),
        "speedup": speedup,
        "winner": winner,
        "opt_indices": best_opt_chain,
        "best_gws": [],
        "best_lws": None,
        "best_src": best_src,
        "run_cost_usd": round(tui.run_cost_usd, 8),
        "trials": trials,
    }
    cache.put(key, entry)
    _export_live_result(name, entry)
    return best_sched
