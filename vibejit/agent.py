"""
OpenRouter Agent Client for vibejit (DeepSeek V4.1 Flash 1214).

Two clean, strictly scoped modes:
  1. `propose_fusion_plan(fusion_graph)`:
       Runs BEFORE `split_kernels` on the deduplicated whole-step LoopNest `FusionGraph`.
       Emits structured JSON directives (`fuse_inline`, `promote_slm`, `keep_global`, `rationale`).
  2. `propose_kernel_rewrite(...)`:
       Runs ONLY on the Top-K hottest unique fused kernels AFTER parametric schedule auto-tuning.
       Fixes the previous 100% failure rate (`no slang block`) via:
         - Whitespace-tolerant line-based SEARCH/REPLACE matching
         - Multi-fence / raw-shader extraction (slang/hlsl/glsl/c/bare)
         - Explicit compiler-error & verification-error feedback across rounds
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .compiler import ROOT, STATE_DIR
from .ir import FusionGraph, KernelLoopNest

ALLOWED_MODEL = os.environ.get("VIBEJIT_MODEL", "deepseek/deepseek-v4.1-flash-1214")
BUDGET_USD = float(os.environ.get("VIBEJIT_BUDGET_USD", "1.00"))
PRICE_IN = 0.000000053
PRICE_OUT = 0.000000318
PRICE_CACHE = 0.000000002

BUDGET_FILE = STATE_DIR / "budget.json"
ENV_FILE = ROOT / ".env"


def _api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    for env_path in (Path.cwd() / ".env", ENV_FILE):
        if env_path.exists():
            for ln in env_path.read_text(encoding="utf-8").splitlines():
                if ln.strip().startswith("OPENROUTER_API_KEY="):
                    return ln.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENROUTER_API_KEY not set")


def load_budget() -> Dict[str, Any]:
    if BUDGET_FILE.exists():
        try:
            return json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "model": ALLOWED_MODEL,
        "budget_limit_usd": BUDGET_USD,
        "spent_usd": 0.0,
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
    }


def _save_budget(state: Dict[str, Any]) -> None:
    try:
        BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
        BUDGET_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def load_guides() -> str:
    parts: List[str] = []
    for rel in ("docs/xe2_b580_tricks.md", "docs/xe2_xmx_dpas_guide.md"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8").strip())
    return "\n\n---\n".join(parts)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # Fallback: try balanced-brace scan from first '{'
    s = text.find("{")
    if s != -1:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[s : i + 1])
                    except Exception:
                        break
    return None


def _fuzzy_replace(base_src: str, search: str, replace: str) -> Tuple[str, bool]:
    """Exact match first, then whitespace-trimmed line-block match."""
    if search in base_src:
        return base_src.replace(search, replace, 1), True

    base_lines = base_src.splitlines()
    s_lines = [ln.strip() for ln in search.splitlines() if ln.strip()]
    if not s_lines:
        return base_src, False

    for i in range(len(base_lines) - len(s_lines) + 1):
        # Match skipping blank lines in base if needed
        bi = i
        matched = True
        for sl in s_lines:
            while bi < len(base_lines) and not base_lines[bi].strip():
                bi += 1
            if bi >= len(base_lines) or base_lines[bi].strip() != sl:
                matched = False
                break
            bi += 1
        if matched:
            new_lines = base_lines[:i] + replace.splitlines() + base_lines[bi:]
            return "\n".join(new_lines) + "\n", True
    return base_src, False


def extract_slang_or_patch(base_src: str, text: str) -> Tuple[Optional[str], str]:
    """
    Robustly extract Slang code from LLM output:
      1. SEARCH/REPLACE patch blocks (exact or trimmed-line fuzzy match)
      2. Any fenced code block containing a compute entry (`void main` or `[shader("compute")]`)
      3. Bare unfenced Slang shader if it contains `[[vk::binding` and `void main`
    """
    # 1. SEARCH/REPLACE blocks (tolerant of marker counts & optional labels)
    pat = re.compile(
        r"<{4,}\s*SEARCH[^\n]*\n(.*?)\n={4,}[^\n]*\n(.*?)\n>{4,}\s*REPLACE",
        flags=re.DOTALL,
    )
    matches = list(pat.finditer(text))
    if matches:
        out = base_src
        applied = 0
        for m in matches:
            out, ok = _fuzzy_replace(out, m.group(1), m.group(2))
            if ok:
                applied += 1
        if applied > 0:
            return out, f"patch({applied})"

    # 2. Fenced code blocks (pick the last valid compute shader block!)
    best_block: Optional[str] = None
    for m in re.finditer(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL):
        body = m.group(1).strip()
        if ("void main" in body or '[shader("compute")]' in body) and "RWStructuredBuffer" in body:
            best_block = body + "\n"
    if best_block is not None:
        return best_block, "full"

    # 3. Bare shader fallback (model forgot backticks)
    if "[[vk::binding" in text and "void main" in text:
        idx = text.find("static const float INFINITY")
        if idx == -1:
            idx = text.find("[[vk::binding")
        end = text.rfind("}")
        if idx != -1 and end > idx:
            return text[idx : end + 1].strip() + "\n", "bare"

    return None, "none"


def call_agent(
    messages: List[Dict[str, str]],
    temperature: float = 0.25,
    max_tokens: int = 3072,
) -> Tuple[str, Dict[str, Any]]:
    budget = load_budget()
    if budget["spent_usd"] >= BUDGET_USD:
        raise RuntimeError(f"Budget cap reached: ${budget['spent_usd']:.4f} >= ${BUDGET_USD:.2f}")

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
            "Authorization": f"Bearer {_api_key()}",
            "Content-Type": "application/json",
            "X-Title": "vibejit",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}") from e

    usage = raw.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    cost = float(usage.get("cost", 0.0)) or (
        max(0, pt - cached) * PRICE_IN + cached * PRICE_CACHE + ct * PRICE_OUT
    )

    budget["spent_usd"] = round(budget["spent_usd"] + cost, 8)
    budget["budget_limit_usd"] = BUDGET_USD
    budget["calls"] += 1
    budget["prompt_tokens"] += pt
    budget["completion_tokens"] += ct
    budget["cached_tokens"] += cached
    _save_budget(budget)

    msg = raw["choices"][0]["message"]
    content = msg.get("content") or msg.get("reasoning") or ""
    return content, {"cost_usd": cost, "total_spent_usd": budget["spent_usd"]}


def propose_fusion_plan(fg: FusionGraph) -> Dict[str, Any]:
    """
    Mode 1: Pre-split LoopNest IR Fusion Planner.
    Takes the deduplicated whole-step `FusionGraph` BEFORE `split_kernels` and returns
    validated JSON directives (`fuse_inline`, `promote_slm`, `keep_global`, `rationale`).
    """
    valid_sigs = {t.template_sig for t in fg.templates}
    sys_prompt = (
        "You are an expert ML compiler engineer optimizing a whole-graph LoopNest IR "
        "(tinygrad rangeify `Ops.STAGE` graph) BEFORE kernel splitting for Intel Arc B580 "
        "(Xe2, 20 cores, 456 GB/s GDDR6, 18 MB L2, 48 KB SLM per workgroup).\n"
        "You are given the deduplicated template summary of pre-split `Ops.STAGE` boundaries.\n"
        "Return ONLY a ```json``` block with:\n"
        "{\n"
        '  "rationale": "1-2 sentence fusion strategy",\n'
        '  "fuse_inline": ["sig1", ...],   // CAN_INLINE templates to aggressively inline-fuse\n'
        '  "promote_slm": ["sig2", ...],   // CAN_SLM templates to promote GLOBAL->LOCAL SLM\n'
        '  "keep_global": ["sig3", ...]    // high-fanout heavy stages to keep materialized in L2/VRAM\n'
        "}\n"
        "Rules: Only use exact `sig=` strings from the graph. Keep high-fanout matmul/conv outputs "
        "materialized if cons >= 3 to avoid redundant O(N^3) recompute. Aggressively inline elementwise/epilogue "
        "stages and promote small-SLM softmax/layernorm stages."
    )
    user_msg = fg.to_compact_text(max_templates=32)
    text, meta = call_agent(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        temperature=0.15,
        max_tokens=1024,
    )
    obj = extract_json(text) or {}
    return {
        "graph_hash": fg.graph_hash,
        "rationale": str(obj.get("rationale", ""))[:300],
        "fuse_inline": [s for s in (obj.get("fuse_inline") or []) if isinstance(s, str) and s in valid_sigs],
        "promote_slm": [s for s in (obj.get("promote_slm") or []) if isinstance(s, str) and s in valid_sigs],
        "keep_global": [s for s in (obj.get("keep_global") or []) if isinstance(s, str) and s in valid_sigs],
        "cost_usd": meta["cost_usd"],
    }


def propose_kernel_rewrite(
    ir: KernelLoopNest,
    slang_src: str,
    base_us: float,
    best_us: float,
    round_idx: int,
    total_rounds: int,
    prev_feedback: str = "",
) -> Tuple[Optional[str], int, str, Dict[str, Any], str]:
    """
    Mode 2: Top-K Hot Kernel Xe2 Slang Rewrite Agent.
    Returns `(cand_src_or_none, cand_sg, hypothesis, meta, extract_mode)`.
    """
    sys_prompt = (
        "You are an expert Intel Xe2 Slang/Vulkan compute kernel engineer optimizing a HOT bottleneck "
        "kernel in `vibejit` (compiled with `slangc -target spirv -profile spirv_1_6 -O3` on Intel Arc B580 / Mesa ANV).\n"
        "You MUST respond with:\n"
        "1. A ```json``` block: {\"hypothesis\": \"1-line Xe2 optimization\", \"subgroup_size\": 16 or 32}\n"
        "2. The COMPLETE optimized Slang compute shader inside a ```slang``` code fence (preferred, reliable!) "
        "OR exact `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks.\n"
        "STRICT RULES:\n"
        "- Preserve EXACT `[[vk::binding(i, 0)]] RWStructuredBuffer<...> name;` declarations & indices.\n"
        "- Preserve `[shader(\"compute\")]`, `void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)`, "
        "and `[numthreads(...)]` matching the dispatch grid (do NOT change `[numthreads(...)]` unless the shader "
        "still covers the exact same global output elements!).\n"
        "- Use real Xe2 optimizations: `WaveActiveSum`/`WaveActiveMax`, `groupshared` SLM tiling (+1/+4 bank padding), "
        "register blocking, loop unrolling (`[unroll]`), hoisting invariant index math, eliminating redundant loads.\n"
        "- Output MUST be numerically identical within 1e-3 (it is verified on real GPU buffers!).\n"
        f"\n---\n{load_guides()}\n"
    )
    fb_block = f"\nPrevious round feedback:\n{prev_feedback}\n" if prev_feedback else ""
    user_msg = (
        f"Hot Kernel `{ir.name}` | Round {round_idx}/{total_rounds} | "
        f"Best so far: {best_us:.2f} us (baseline: {base_us:.2f} us)\n\n"
        f"LoopNest IR:\n```\n{ir.to_text(time_us=best_us)}\n```\n"
        f"{fb_block}\n"
        f"Current best Slang source:\n```slang\n{slang_src}\n```\n"
        "Emit ```json``` + a faster, numerically verified ```slang``` shader."
    )
    text, meta = call_agent(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        temperature=0.25,
        max_tokens=3072,
    )
    obj = extract_json(text) or {}
    hyp = str(obj.get("hypothesis", ""))[:200]
    cand_sg = int(obj.get("subgroup_size") or ir.schedule.subgroup_size)
    if cand_sg not in (16, 32):
        cand_sg = ir.schedule.subgroup_size
    cand_src, mode = extract_slang_or_patch(slang_src, text)
    return cand_src, cand_sg, hyp, meta, mode
