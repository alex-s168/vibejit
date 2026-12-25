"""
Strict OpenRouter Agent Client for Expert-Guided LoopStack IR Optimization.

Hard constraints enforced in code:
  - ONLY model allowed: deepseek/deepseek-v4.1-flash-1214
  - Hard spend cap: $3.00 USD persisted in state/budget.json
  - Reads OPENROUTER_API_KEY from environment or project .env (never logged!)
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ir import LoopNestSchedule, LoopStackKernel
from roofline import PerfMetrics, XE2_SPECS

ALLOWED_MODEL = "deepseek/deepseek-v4.1-flash-1214"
HARD_BUDGET_USD = float(os.environ.get("VIBEJIT_BUDGET_USD", "1.00"))
PRICE_PROMPT_PER_TOK = 0.000000053       # $0.053 / 1M prompt tokens
PRICE_COMPLETION_PER_TOK = 0.000000318   # $0.318 / 1M completion tokens
PRICE_CACHE_READ_PER_TOK = 0.000000002   # $0.002 / 1M cache read tokens

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
TRICKS_DOC = ROOT / "docs" / "xe2_b580_tricks.md"


def _writable_budget_file() -> Path:
    if os.environ.get("VIBEJIT_STATE_DIR"):
        return Path(os.environ["VIBEJIT_STATE_DIR"]) / "budget.json"
    candidate = ROOT / "state" / "budget.json"
    try:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate
    except OSError:
        return Path.cwd() / ".vibejit" / "budget.json"


BUDGET_FILE = _writable_budget_file()


def _load_tricks_doc() -> str:
    if TRICKS_DOC.exists():
        return TRICKS_DOC.read_text(encoding="utf-8").strip()
    return ""


def _load_env_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env")


def load_budget() -> Dict[str, Any]:
    if BUDGET_FILE.exists():
        try:
            return json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "model": ALLOWED_MODEL,
        "budget_limit_usd": HARD_BUDGET_USD,
        "spent_usd": 0.0,
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
    }


def _save_budget(state: Dict[str, Any]) -> None:
    BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    BUDGET_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _extract_glsl(text: str) -> Optional[str]:
    m = re.search(r"```(?:glsl|comp)\s*(#version.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip() + "\n"
    return None


def apply_glsl_patches(base_glsl: str, text: str) -> Tuple[Optional[str], int]:
    """
    Apply incremental SEARCH/REPLACE patch blocks from LLM output to `base_glsl`.
    Format:
      <<<<<<< SEARCH
      old lines
      =======
      new lines
      >>>>>>> REPLACE
    Returns (patched_glsl_or_None, num_patches_applied).
    """
    pattern = re.compile(
        r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
        flags=re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return None, 0
    out = base_glsl
    applied = 0
    for m in matches:
        old_s, new_s = m.group(1), m.group(2)
        if old_s in out:
            out = out.replace(old_s, new_s, 1)
            applied += 1
    if applied == 0:
        return None, 0
    return out, applied


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    # Try fenced ```json ... ``` first
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Fallback: find outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass
    return None


def call_openrouter(
    messages: List[Dict[str, str]],
    model: str = ALLOWED_MODEL,
    temperature: float = 0.25,
    max_tokens: int = 4096,
) -> Tuple[str, Dict[str, Any]]:
    if model != ALLOWED_MODEL:
        raise ValueError(f"Model locked to {ALLOWED_MODEL}; refusing to call {model!r}")

    budget = load_budget()
    if budget["spent_usd"] >= HARD_BUDGET_USD:
        raise RuntimeError(f"Budget cap reached: ${budget['spent_usd']:.6f} >= ${HARD_BUDGET_USD:.2f}")

    api_key = _load_env_key()
    payload = {
        "model": ALLOWED_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": {"enabled": False},
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost/loopnest-xe2",
            "X-Title": "loopnest-xe2",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body}") from e

    usage = raw.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    uncached_pt = max(0, pt - cached)
    cost = float(usage.get("cost", 0.0)) or (
        uncached_pt * PRICE_PROMPT_PER_TOK
        + cached * PRICE_CACHE_READ_PER_TOK
        + ct * PRICE_COMPLETION_PER_TOK
    )

    budget["spent_usd"] = round(budget["spent_usd"] + cost, 8)
    budget["calls"] += 1
    budget["prompt_tokens"] += pt
    budget["completion_tokens"] += ct
    budget["cached_tokens"] += cached
    _save_budget(budget)

    msg = raw["choices"][0]["message"]
    content = msg.get("content") or ""
    if not content.strip() and msg.get("reasoning"):
        content = msg.get("reasoning") or ""
    return content, {
        "cost_usd": cost,
        "total_spent_usd": budget["spent_usd"],
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cached_tokens": cached,
    }


SYSTEM_PROMPT = """You are an expert GPU compiler & kernel engineer optimizing LoopStack IR / LoopNest schedules for a **Vulkan 1.3 compute backend on Intel Arc B580 (Battlemage Xe2, BMG G21) running Mesa ANV 26.3.2**.

Hardware Profile (measured live via vk_runner --probe):
- Peak GDDR6 memory bandwidth: 456 GB/s (192-bit @ 19 Gbps)
- Practical FP32 vector peak: ~12.6 TFLOPS (20 Xe2 cores)
- XMX FP16/BF16 DPAS peak: ~116 TFLOPS (VK_KHR_cooperative_matrix scope=Subgroup: 8x16x16 fp16->fp32, 8x16x16 bf16->fp32, 8x16x32 i8->i32)
- Max compute SLM (shared memory): 49,152 bytes (48 KB)
- Max workgroup invocations: 1,024
- Supported subgroup sizes via VK_EXT_subgroup_size_control: **16 or 32** (SIMD16 often increases occupancy/hides latency on register-heavy kernels; SIMD32 maximizes reduction throughput!)
- Extensions enabled: GL_KHR_shader_subgroup_arithmetic, VK_EXT_subgroup_size_control, VK_KHR_shader_float16_int8, VK_KHR_cooperative_matrix

Your task:
Given a kernel's **LoopStack IR**, current **best LoopNest schedule**, measured **Intel Arc B580 GPU timing / bandwidth / GFLOPS / % SOL**, and the **exact GLSL currently running**, propose a **single concrete optimization** that will run measurably FASTER on Xe2 Mesa ANV while staying numerically exact (within atol/rtol).

You may respond with EITHER:
1. A **LoopNest schedule mutation** (fast, safe, clean), OR
2. A **custom GLSL 460 compute shader** (`custom_glsl` + `custom_dispatch: [gx, gy, gz]`) that implements an advanced LoopStack IR transformation such as:
   - vec4 coalesced loads/stores + unrolled reduction loops
   - Eliminating redundant global memory reads (e.g., caching `x` or `x+res` in registers or SLM in RMSNorm / Residual+RMSNorm!)
   - Multi-row / tiled FlashAttention with `subgroupAdd` and online softmax
   - Register-blocked + SLM double-buffered or vec4-loaded GEMM with bank-conflict padding
   - Loop-unrolled GEMV processing multiple columns/rows per subgroup with vec4 loads!
   - Subgroup-level `subgroupMax` / `subgroupAdd` without extra barriers when `gl_NumSubgroups == 1`!

CRITICAL RULES for `custom_glsl`:
- Must keep the **exact same descriptor bindings, buffer element types (float/vec4/uint), and push_constant struct layout** as the current GLSL!
- Must be valid `#version 460` Vulkan 1.3 GLSL that compiles with `glslc --target-env=vulkan1.3`.
- Must compute the exact same mathematical output (within atol/rtol).
- Do NOT use `GL_KHR_cooperative_matrix` unless the input/output types match the bindings (our buffers are FP32 storage buffers; you can convert fp32->fp16 inside SLM if desired, or keep FP32 with better tiling/vec4/register blocking).

Respond with:
1. A valid JSON object inside a ```json``` code block (NO `custom_glsl` field inside JSON):
```json
{
  "hypothesis": "1-sentence Xe2-specific reason this beats the current best",
  "loopstack_ir_note": "short description of the IR/schedule rewrite",
  "schedule": {
    "workgroup_size": [256, 1, 1],
    "subgroup_size": 32,
    "tile_m": 16,
    "tile_n": 16,
    "tile_k": 16,
    "reg_tile_m": 1,
    "reg_tile_n": 1,
    "vec_width": 4,
    "use_slm": false,
    "slm_pad": 0,
    "unroll": 4,
    "subgroup_reduce": true,
    "items_per_thread": 1,
    "custom_dispatch": [gx, gy, gz]
  }
}
```
2. Optionally, if proposing a custom shader, place the FULL GLSL 460 source directly in a separate ```glsl``` code block right after the JSON block (NO JSON escaping needed!). Keep bindings, buffer element types, and push_constant layout IDENTICAL to the current shader.
"""


def propose_optimization(
    kernel: LoopStackKernel,
    best_sched: LoopNestSchedule,
    best_metrics: PerfMetrics,
    current_glsl: str,
    current_grid: Tuple[int, int, int],
    history: List[Dict[str, Any]],
    round_idx: int,
) -> Tuple[Optional[LoopNestSchedule], Dict[str, Any]]:
    hist_lines = []
    for h in history[-6:]:
        status = "OK" if h.get("verified") else f"FAIL({h.get('error', '')[:120]})"
        t_str = f"{h['time_us']:.2f} us ({h['sol_pct']:.1f}% SOL)" if h.get("time_us") else "-"
        hist_lines.append(f"  - r{h.get('round','?')}: {status} | {t_str} | {h.get('hypothesis','')[:100]}")
    hist_text = "\n".join(hist_lines) if hist_lines else "  (none yet)"

    user_msg = f"""Round {round_idx} optimization for Llama-3 kernel `{kernel.name}` ({kernel.category}):

LoopStack IR:
```
{kernel.to_loopstack_text(best_sched)}
```

Current Best Performance on Intel Arc B580 (Xe2, Mesa ANV 26.3.2):
- Median GPU time: {best_metrics.time_ms*1000:.2f} us (min {best_metrics.min_ms*1000:.2f} us, p95 {best_metrics.p95_ms*1000:.2f} us)
- Effective bandwidth: {best_metrics.gb_s:.1f} GB/s (peak {XE2_SPECS['mem_bw_gbs']:.0f} GB/s)
- Throughput: {best_metrics.gflops:.1f} GFLOP/s
- Arithmetic intensity: {best_metrics.arithmetic_intensity:.2f} FLOP/B -> **{best_metrics.bound}-bound**
- Speed-of-Light: **{best_metrics.sol_pct:.1f}%**
- Current dispatch grid: {list(current_grid)}
- Verification tolerance: atol={kernel.atol}, rtol={kernel.rtol}

Recent attempts:
{hist_text}

Current best GLSL shader:
```glsl
{current_glsl}
```

Analyze the bottleneck (memory bandwidth vs latency vs occupancy vs redundant loads vs barrier overhead vs SLM bank conflicts vs instruction-level parallelism) and propose a faster candidate!"""

    tricks = _load_tricks_doc()
    sys_prompt = SYSTEM_PROMPT + (f"\n\n---\n{tricks}\n" if tricks else "")
    text, meta = call_openrouter(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        model=ALLOWED_MODEL,
        temperature=0.3,
        max_tokens=4096,
    )
    obj = _extract_json(text)
    if not obj or "schedule" not in obj:
        return None, {**meta, "error": f"Could not parse JSON proposal: {text[:240]}"}

    sched_dict = dict(obj["schedule"])
    glsl_block = _extract_glsl(text)
    if glsl_block:
        sched_dict["custom_glsl"] = glsl_block
    hyp = str(obj.get("hypothesis", ""))
    ir_note = str(obj.get("loopstack_ir_note", ""))
    sched_dict["rationale"] = f"agent-r{round_idx}: {hyp}" + (f" [{ir_note}]" if ir_note else "")
    try:
        sched = LoopNestSchedule.from_dict(sched_dict)
    except Exception as e:
        return None, {**meta, "error": f"Invalid schedule fields: {e}"}
    return sched, {**meta, "hypothesis": hyp, "loopstack_ir_note": ir_note}
