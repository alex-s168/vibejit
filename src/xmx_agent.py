"""
Expert-Guided DeepSeek V4.1 Flash 1214 Optimizer for Intel Xe2 XMX DPAS GEMM (1024x4096x4096).
Automatically injects docs/xe2_b580_tricks.md into the system prompt (prompt-cached!).
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from openrouter_agent import (
    ALLOWED_MODEL,
    _extract_glsl,
    _extract_json,
    _load_tricks_doc,
    apply_glsl_patches,
    call_openrouter,
)
from vulkan_backend import compile_glsl_to_spv, run_spv
from xmx_gemm import build_xmx_slm_glsl

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "shaders"
RESULTS_DIR = ROOT / "results"

M, N, K = 1024, 4096, 4096
PEAK_XMX_TFLOPS = 109.4  # BMG G21 @ 2670 MHz (116.7 @ 2850 MHz)


def eval_xmx_glsl(glsl: str, grid: list, A: np.ndarray, B: np.ndarray, ref: np.ndarray, tag: str, sg: int = 16) -> Dict[str, Any]:
    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    spv = SHADERS_DIR / f"{tag}.spv"
    ok_c, err_c, cms = compile_glsl_to_spv(glsl, spv)
    if not ok_c:
        return {"ok": False, "verified": False, "compile_ms": cms, "error": f"glslc: {err_c[:300]}"}
    push_hex = struct.pack("<III", M, N, K).hex()
    buffers = [(A.nbytes, A, False), (B.nbytes, B, False), (ref.nbytes, None, True)]
    ok_r, stats, outs = run_spv(spv, grid=tuple(grid), buffers=buffers, subgroup_size=sg, push_hex=push_hex, warmup=4, iters=15, timeout=30)
    if not ok_r:
        return {"ok": False, "verified": False, "compile_ms": cms, "error": f"vk: {stats.get('error','')[:300]}"}
    got = outs[2][: ref.size].reshape(M, N)
    max_abs = float(np.max(np.abs(got - ref)))
    verified = bool(np.all(np.isfinite(got)) and max_abs < 5e-2)
    med_us = float(stats["median_ms"]) * 1000.0
    min_us = float(stats["min_ms"]) * 1000.0
    flops = 2.0 * M * N * K
    tflops = (flops / (med_us * 1e-6)) / 1e12
    return {
        "ok": True,
        "verified": verified,
        "compile_ms": round(cms, 1),
        "median_us": round(med_us, 2),
        "min_us": round(min_us, 2),
        "tflops": round(tflops, 2),
        "sol_xmx_pct": round((tflops / PEAK_XMX_TFLOPS) * 100.0, 1),
        "max_abs_err": max_abs,
        "grid": grid,
        "error": "" if verified else f"mismatch max_abs={max_abs:.3e}",
    }


def main(rounds: int = 5) -> None:
    rng = np.random.default_rng(42)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    ref = (A.astype(np.float32) @ B.astype(np.float32)).astype(np.float32)

    prev_path = RESULTS_DIR / "xmx_agent.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        best_glsl = prev["best_glsl"]
        best_grid = list(prev["best_grid"])
        history: List[Dict[str, Any]] = list(prev.get("history", []))
        print("  (Resuming from previous XMX best!)")
    else:
        best_glsl, best_grid_t, _, _ = build_xmx_slm_glsl(M, N, K, sg_m=4, sg_n=2, rm=4, rn=2, bk=32)
        best_grid = list(best_grid_t)
        history = []

    seed_r = eval_xmx_glsl(best_glsl, best_grid, A, B, ref, "xmx_agent_seed", sg=16)
    best_tflops = seed_r["tflops"]
    best_sol = seed_r["sol_xmx_pct"]
    print(f"=== XMX DPAS Agent Optimize (1024x4096x4096, patch-mode) | seed {best_tflops:.2f} TFLOPS ({seed_r['median_us']:.2f} us, {best_sol:.1f}% XMX) ===")

    tricks = _load_tricks_doc()
    xmx_guide_p = ROOT / "docs" / "xe2_xmx_dpas_guide.md"
    xmx_guide = xmx_guide_p.read_text(encoding="utf-8").strip() if xmx_guide_p.exists() else ""
    sys_prompt = (
        "You are a world-class Intel Xe2 XMX (DPAS) Vulkan/GLSL kernel engineer.\n"
        f"Goal: push `1024x4096x4096` (fp16 A,B -> fp32 C) past {best_tflops:.2f} TFLOPS toward 60-95+ TFLOPS on Intel Arc B580 (BMG-G21, Mesa ANV 26.3.2).\n\n"
        "Output format (FAST incremental edits preferred!):\n"
        "1. A ```json``` block: {\"hypothesis\": \"...\", \"dispatch\": [gx, gy, gz], \"subgroup_size\": 16}\n"
        "2. EITHER one or more incremental SEARCH/REPLACE patch blocks (preferred — much faster!):\n"
        "<<<<<<< SEARCH\nexact existing lines\n=======\nnew lines\n>>>>>>> REPLACE\n"
        "OR a full `#version 460` shader inside a ```glsl``` block if rewriting structurally.\n"
        "Keep exact bindings (0: A, 1: B, 2: C), push constant `{ uint M; uint N; uint K; }`, and `local_size_x = 16`.\n"
        f"\n---\n{xmx_guide}\n\n---\n{tricks}\n"
    )
    for r in range(1, rounds + 1):
        t0 = time.time()
        hist_txt = "\n".join(
            f"  r{h['round']}: {'OK ' + str(h['tflops']) + ' TFLOPS' if h['verified'] else 'FAIL ' + h['error'][:90]} | {h['hypothesis'][:70]}"
            for h in history
        ) or "  (none yet)"
        user_msg = (
            f"Round {r}/{rounds} — Current best: **{best_tflops:.2f} TFLOPS** ({seed_r['sol_xmx_pct'] if r==1 else best_sol:.1f}% of 109.4 TFLOPS XMX), grid={best_grid}.\n"
            f"History:\n{hist_txt}\n\n"
            f"Current best GLSL:\n```glsl\n{best_glsl}\n```\n\n"
            "Propose a significantly faster XMX DPAS kernel for Intel Arc B580 (BMG-G21, Mesa ANV 26.3.2)!"
        )
        try:
            text, meta = call_openrouter(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                model=ALLOWED_MODEL, temperature=0.35, max_tokens=4096,
            )
        except Exception as e:
            print(f"  [r{r}] API error: {e}")
            break

        obj = _extract_json(text) or {}
        patched_glsl, n_patches = apply_glsl_patches(best_glsl, text)
        if patched_glsl is not None:
            glsl = patched_glsl
            edit_mode = f"patch({n_patches})"
        else:
            glsl = _extract_glsl(text)
            edit_mode = "full"
        grid = obj.get("dispatch") or best_grid
        sg = int(obj.get("subgroup_size") or 16)
        hyp = str(obj.get("hypothesis", ""))
        cost = meta["cost_usd"]
        tot = meta["total_spent_usd"]

        if not glsl:
            print(f"  [r{r}] Parse fail (no patch/glsl) | ${cost:.5f} (tot ${tot:.5f})")
            history.append({"round": r, "verified": False, "error": "no patch/glsl", "hypothesis": hyp, "cost_usd": cost})
            continue

        ev = eval_xmx_glsl(glsl, grid, A, B, ref, f"xmx_agent_p{r}", sg=sg)
        dt = time.time() - t0
        rec = {"round": len(history) + 1, "mode": edit_mode, "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(dt, 2), **ev}
        history.append(rec)
        if ev["ok"] and ev["verified"]:
            gain = ev["tflops"] / best_tflops
            mark = f" *NEW BEST ({gain:.2f}x)*" if ev["tflops"] > best_tflops else ""
            print(f"  [r{r}] {edit_mode:8s} | {ev['median_us']:8.2f} us | {ev['tflops']:6.2f} TFLOPS ({ev['sol_xmx_pct']:5.1f}% XMX) | c={ev['compile_ms']:.1f}ms iter={dt:.1f}s | ${cost:.5f} (tot ${tot:.5f}) | {hyp[:42]}{mark}")
            if ev["tflops"] > best_tflops:
                best_tflops = ev["tflops"]
                best_sol = ev["sol_xmx_pct"]
                best_glsl = glsl
                best_grid = grid
        else:
            print(f"  [r{r}] FAIL | c={ev['compile_ms']:.1f}ms | ${cost:.5f} (tot ${tot:.5f}) | {ev['error'][:100]}")

    best_sol = round((best_tflops / PEAK_XMX_TFLOPS) * 100.0, 1)
    print(f"\n  => XMX AGENT BEST (1024x4096x4096): {best_tflops:.2f} TFLOPS ({best_sol:.1f}% of 109.4 TFLOPS XMX peak)")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "xmx_agent.json").write_text(json.dumps({
        "seed": seed_r, "best_tflops": best_tflops, "best_sol_pct": best_sol,
        "best_grid": best_grid, "best_glsl": best_glsl, "history": history,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(rounds=5)
