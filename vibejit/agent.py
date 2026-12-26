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

from .cache import _atomic_write_text, _locked_file
from .compiler import ROOT, STATE_DIR
from .hw import get_hardware_profile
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


_BUDGET_LOCK_PATH = BUDGET_FILE.parent / ".budget.lock"


def _default_budget() -> Dict[str, Any]:
    return {
        "model": ALLOWED_MODEL,
        "budget_limit_usd": BUDGET_USD,
        "spent_usd": 0.0,
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
    }


def load_budget() -> Dict[str, Any]:
    try:
        with _locked_file(_BUDGET_LOCK_PATH, exclusive=False):
            if BUDGET_FILE.exists():
                return json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return _default_budget()


def _record_budget_delta(cost: float, pt: int, ct: int, cached: int) -> Dict[str, Any]:
    """Atomic locked read-modify-write of `budget.json` across concurrent processes."""
    with _locked_file(_BUDGET_LOCK_PATH, exclusive=True):
        state = _default_budget()
        if BUDGET_FILE.exists():
            try:
                loaded = json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except Exception:
                pass
        state["spent_usd"] = round(float(state.get("spent_usd", 0.0)) + cost, 8)
        state["budget_limit_usd"] = BUDGET_USD
        state["calls"] = int(state.get("calls", 0)) + 1
        state["prompt_tokens"] = int(state.get("prompt_tokens", 0)) + pt
        state["completion_tokens"] = int(state.get("completion_tokens", 0)) + ct
        state["cached_tokens"] = int(state.get("cached_tokens", 0)) + cached
        try:
            _atomic_write_text(BUDGET_FILE, json.dumps(state, indent=2))
        except OSError:
            pass
        return state


def load_guides() -> str:
    """Load ONLY the active hardware template selected by live Vulkan probing / `VIBEJIT_HW_TEMPLATE`."""
    return get_hardware_profile().load_template_text()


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


def extract_shader_or_patch(base_src: str, text: str) -> Tuple[Optional[str], str, str]:
    """
    Robustly extract Slang OR Vulkan 460 GLSL compute shader from LLM output.
    Returns `(shader_src_or_none, lang: 'slang'|'glsl', extract_mode)`.
    """
    # 1. SEARCH/REPLACE blocks (only valid for Slang patching when base_src is Slang)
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
            lang = "glsl" if out.lstrip().startswith("#version ") else "slang"
            return out, lang, f"patch({applied})"

    # 2. Fenced code blocks (pick the last valid compute shader block — supports BOTH GLSL & Slang!)
    best_block: Optional[Tuple[str, str]] = None
    for m in re.finditer(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, flags=re.DOTALL):
        tag = (m.group(1) or "").strip().lower()
        body = m.group(2).strip()
        if "#version " in body and "void main" in body and "binding" in body:
            best_block = (body + "\n", "glsl")
        elif ("void main" in body or '[shader("compute")]' in body) and ("RWStructuredBuffer" in body or "StructuredBuffer" in body):
            best_block = (body + "\n", "slang")
        elif tag in ("glsl", "comp") and "void main" in body:
            best_block = (body + "\n", "glsl")
    if best_block is not None:
        return best_block[0], best_block[1], "full"

    # 3. Bare shader fallback (closing `}` MUST come after `void main`!)
    if "#version " in text and "void main" in text:
        idx = text.find("#version ")
        m_idx = text.find("void main", idx)
        end = text.rfind("}")
        if idx != -1 and m_idx != -1 and end > m_idx:
            return text[idx : end + 1].strip() + "\n", "glsl", "bare"
    if "[[vk::binding" in text and "void main" in text:
        idx = text.find("static const float INFINITY")
        if idx == -1:
            idx = text.find("[[vk::binding")
        m_idx = text.find("void main", idx)
        end = text.rfind("}")
        if idx != -1 and m_idx != -1 and end > m_idx:
            return text[idx : end + 1].strip() + "\n", "slang", "bare"

    # 4. Unclosed/truncated fenced shader fallback (so fast repair pass can finish the last lines!)
    m_trunc = re.search(r"```(glsl|comp|slang)?\s*\n((?:#version |.*\[\[vk::binding).*)", text, flags=re.DOTALL)
    if m_trunc:
        body = m_trunc.group(2).strip()
        if "void main" in body or "layout(" in body or "[[vk::binding" in body:
            lang = "glsl" if ("#version " in body or (m_trunc.group(1) or "").lower() in ("glsl", "comp")) else "slang"
            return body + "\n", lang, "truncated"

    return None, "slang", "none"


def extract_slang_or_patch(base_src: str, text: str) -> Tuple[Optional[str], str]:
    src, _lang, mode = extract_shader_or_patch(base_src, text)
    return src, mode


def call_agent(
    messages: List[Dict[str, str]],
    temperature: float = 0.25,
    max_tokens: int = 4096,
    reasoning: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    budget = load_budget()
    if budget["spent_usd"] >= BUDGET_USD:
        raise RuntimeError(f"Budget cap reached: ${budget['spent_usd']:.4f} >= ${BUDGET_USD:.2f}")

    eff_max_tokens = max(max_tokens, 32768) if reasoning else max_tokens
    payload = {
        "model": ALLOWED_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": eff_max_tokens,
        "reasoning": {"enabled": True, "effort": "minimal"} if reasoning else {"enabled": False},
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
        with urllib.request.urlopen(req, timeout=180) as resp:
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

    budget = _record_budget_delta(cost, pt, ct, cached)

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
    hw = get_hardware_profile()
    sys_prompt = (
        "You are an expert ML compiler engineer optimizing a whole-graph LoopNest IR "
        f"(tinygrad rangeify `Ops.STAGE` graph) BEFORE kernel splitting for Vulkan 1.3 GPU: {hw.summary_line()}.\n"
        "You are given the deduplicated template summary of pre-split `Ops.STAGE` boundaries.\n"
        "Return ONLY a ```json``` block with:\n"
        "{\n"
        '  "rationale": "1-2 sentence fusion strategy",\n'
        '  "fuse_inline": ["sig1", ...],   // CAN_INLINE templates to aggressively inline-fuse\n'
        '  "promote_slm": ["sig2", ...],   // CAN_SLM templates to promote GLOBAL->LOCAL SLM\n'
        '  "keep_global": ["sig3", ...]    // high-fanout heavy stages to keep materialized in VRAM/L2\n'
        "}\n"
        "Rules: Only use exact `sig=` strings from the graph. Keep high-fanout matmul/conv outputs "
        "materialized if cons >= 3 to avoid redundant O(N^3) recompute. Aggressively inline elementwise/epilogue stages."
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
    has_glslc: bool = True,
    clean_ref_src: str = "",
    clean_ref_grid: Optional[Tuple[int, int, int]] = None,
) -> Tuple[Optional[str], str, int, Optional[Tuple[int, int, int]], str, Dict[str, Any], str]:
    """
    Mode 2: Top-K Hot Kernel GPU Micro-Kernel Rewrite Agent (GPU-agnostic + pluggable hardware template!).
    Receives BOTH the clean un-mangled `NOOPT` mathematical specification (15-30 lines) AND the
    current best tuned kernel, and may emit Slang OR Vulkan 460 GLSL with custom `grid` & workgroup size.
    """
    hw = get_hardware_profile()
    sg_list = "/".join(str(s) for s in hw.subgroup_candidates)
    coop_note = (
        f"This device supports `GL_KHR_cooperative_matrix` ({hw.coop_m}x{hw.coop_n}x{hw.coop_k} fp16->fp32, subgroup_size={hw.coop_subgroup_size})!\n"
        f"Exact working GLSL boilerplate:\n"
        f"  #version 460\n  #pragma use_vulkan_memory_model\n"
        f"  #extension GL_KHR_cooperative_matrix : enable\n  #extension GL_KHR_memory_scope_semantics : enable\n"
        f"  #extension GL_KHR_shader_subgroup_basic : enable\n  #extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n  #extension GL_EXT_shader_16bit_storage : enable\n"
        f"  coopmat<float16_t, gl_ScopeSubgroup, {hw.coop_m}, {hw.coop_k}, gl_MatrixUseA> ma;\n"
        f"  coopmat<float16_t, gl_ScopeSubgroup, {hw.coop_k}, {hw.coop_n}, gl_MatrixUseB> mb;\n"
        f"  coopmat<float, gl_ScopeSubgroup, {hw.coop_m}, {hw.coop_n}, gl_MatrixUseAccumulator> acc;\n"
        f"  (Stage fp32 inputs to `shared float16_t` RowMajor with `clamp(x, -65504.0, 65504.0)`, accumulate in fp32, verified at `atol=1e-2, rtol=1e-2`; set `subgroup_size: {hw.coop_subgroup_size}`!)\n"
        if (hw.has_coop_matrix and hw.has_fp16 and hw.coop_m > 0)
        else ""
    )
    glsl_note = (
        "You may output EITHER:\n"
        "- A Vulkan 460 ```glsl``` shader (`#version 460`, compiled via `glslc -fshader-stage=compute --target-env=vulkan1.3 -O`) — "
        "RECOMMENDED for clean SLM-tiled GEMM/Conv/Attention/Reduction rewrites (`layout(set=0, binding=0, std430) buffer Buf_0 { float d[]; } B0;`, "
        "`shared float tile[...]`, `#extension GL_KHR_shader_subgroup_arithmetic : enable` for `subgroupAdd`), OR\n"
        "- A ```slang``` shader (`slangc -target spirv -profile spirv_1_6 -O3`).\n"
        f"{coop_note}"
        "CRITICAL GLSL SYNTAX RULES (never make these mistakes!):\n"
        "  1. ALWAYS give every SSBO buffer block a UNIQUE instance name: `layout(set=0, binding=0, std430) buffer Buf_0 { float d[]; } B0;` (access `B0.d[idx]`). NEVER omit the instance name `B0;`!\n"
        "  2. NEVER use GLSL reserved keywords (`out`, `in`, `input`, `output`, `sample`, `filter`, `common`, `active`) as variable names! Use `out_val`, `acc`, `res`.\n"
        "  3. `shared` arrays MUST be declared at GLOBAL scope (outside `void main()`), NEVER inside `main()`!\n"
        "  4. Use `&&` / `||` for `bool` operations — NEVER `&` / `|` on `bool`!\n"
        "  5. Add `#extension GL_KHR_shader_subgroup_arithmetic : enable` if using `subgroupAdd`/`subgroupMax`.\n"
        "  6. Write COMPACT `for` loops (do NOT unroll 100 scalar lines — keep shaders concise, < 160 lines!).\n"
        "  7. Keep your internal reasoning CONCISE (< 3000 tokens) — derive the exact algebra/tiling cleanly and emit the full ```json``` + shader immediately without over-deliberating.\n"
        "  8. In GLSL, NEVER implicitly convert `uint` <-> `int` (always write `int(u)` or `uint(i)`, and match `0u`/`1u` literals to `uint`!).\n"
        "  9. Total threads per workgroup `lx * ly * lz` MUST be `<= " + str(hw.max_wg_invocations) + "` and shared memory `<= " + str(hw.max_shared_bytes) + "` bytes.\n"
        if has_glslc
        else "Output a complete ```slang``` compute shader.\n"
    )
    tpl_text = load_guides()
    tpl_section = f"\n---\nHardware Template (`{hw.template_name}`):\n{tpl_text}\n" if tpl_text else ""

    sys_prompt = (
        f"You are an expert Vulkan 1.3 GPU compute kernel engineer optimizing a hot ML kernel on:\n"
        f"  Live Device: {hw.summary_line()}\n\n"
        "Respond with:\n"
        "1. A ```json``` block:\n"
        "   {\n"
        '     "hypothesis": "1-line bottleneck + algorithmic fix",\n'
        f'     "subgroup_size": {sg_list},\n'
        '     "grid": [gx, gy, gz]   // REQUIRED if you change workgroup tiling or parallelization!\n'
        "   }\n"
        "2. The COMPLETE optimized compute shader inside a ```glsl``` or ```slang``` fence.\n\n"
        f"{glsl_note}\n"
        "HIGHEST-IMPACT OPTIMIZATIONS:\n"
        "- Read the CLEAN MATHEMATICAL REFERENCE SHADER first to see the exact tensor formula, strides, and bounds without unrolled clutter!\n"
        "- Look for ALGEBRAIC SIMPLIFICATIONS of tinygrad's bitmask/modular padded-conv tricks (e.g., `(R*31+oh)>>5` and `&31` is just a 5x5 transposed conv over `kh=0..4, kw=0..4` with `dy_h = oh - kh` — transforming a tiny batched matmul into ONE coalesced `GL_KHR_cooperative_matrix` Implicit-GEMM with 30% fewer FLOPs!).\n"
        "- When a kernel has few workgroups (< 64 WGs) doing long reductions (`K=1024`, `R=169`), parallelize the reduction across threads using `subgroupAdd` / SLM tree reduction AND split outputs across more workgroups for full GPU occupancy!\n"
        "- Eliminate register spills (`float buf[72]` / `buf[100]`): keep per-thread live accumulators <= 16-32 floats.\n"
        "- Fix non-coalesced warp loads: map `gl_LocalInvocationID.x` (`gtid.x`) to the contiguous stride-1 dimension; "
        "if reducing along stride-1, use `subgroupAdd` + `shared` tree reduction!\n"
        "- Use `shared` (SLM) tile reuse for Conv/GEMM/Attention with bank-conflict padding (+1/+4 floats) and 4x4 or 4x2 register blocking.\n"
        "- Preserve EXACT `set=0, binding=0..N-1` buffer order and element types, entry `main`, and numerical accuracy (`atol=1e-3, rtol=1e-3`).\n"
        f"{tpl_section}"
    )
    fb_block = f"\nPrevious rounds feedback (FIX ERRORS / BUILD ON WINS):\n{prev_feedback}\n" if prev_feedback else ""
    ref_block = ""
    if clean_ref_src and len(clean_ref_src) < 6000:
        ref_block = (
            f"\nCLEAN MATHEMATICAL REFERENCE (un-tiled NOOPT spec, exact ground-truth formula, grid={clean_ref_grid}):\n"
            f"```slang\n{clean_ref_src}\n```\n"
        )
    # Trim huge 300+ line unrolled current shader if we already provided the clean mathematical reference!
    src_lang = "glsl" if slang_src.lstrip().startswith("#version ") else "slang"
    shown_curr = slang_src
    if ref_block and len(slang_src.splitlines()) > 120:
        shown_curr = "\n".join(slang_src.splitlines()[:80]) + f"\n// ... ({len(slang_src.splitlines())} lines total — see CLEAN MATHEMATICAL REFERENCE above for exact formula)\n"

    user_msg = (
        f"Hot Kernel `{ir.name}` | Round {round_idx}/{total_rounds} | "
        f"Current Best: {best_us:.1f} us (baseline: {base_us:.1f} us)\n\n"
        f"LoopNest IR & Diagnosis:\n```\n{ir.to_text(time_us=best_us)}\n```\n"
        f"{ref_block}"
        f"{fb_block}\n"
        f"Current best shader (grid={ir.grid}, wg={ir.schedule.workgroup_size}, sg={ir.schedule.subgroup_size}):\n"
        f"```{src_lang}\n{shown_curr}\n```\n"
        "Derive the exact index formula from the CLEAN MATHEMATICAL REFERENCE and emit ```json``` + a MUCH FASTER, compact, verified ```glsl``` or ```slang``` shader!"
    )
    base_msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
    text, meta = call_agent(
        base_msgs,
        temperature=0.25,
        max_tokens=32768,
        reasoning=True,
    )
    cand_src, lang, mode = extract_shader_or_patch(slang_src, text)

    # Automatic retry on parse fail (up to 2 fast non-reasoning retries):
    # If reasoning ran out of tokens or forgot the code fence, feed its own reasoning tail back
    # so we harvest the derived algorithm directly into a complete ```json``` + ```glsl``` shader!
    total_cost = float(meta["cost_usd"])
    total_spent = float(meta["total_spent_usd"])
    for retry_idx in range(2):
        if cand_src is not None:
            break
        tail = text[-6000:].strip() if text else ""
        if tail:
            retry_msgs = base_msgs + [
                {"role": "assistant", "content": tail},
                {
                    "role": "user",
                    "content": (
                        "Your previous output ended before emitting a complete fenced compute shader. "
                        "Using the exact derivation above, IMMEDIATELY output ONLY:\n"
                        "1. The ```json``` block (`hypothesis`, `subgroup_size`, `grid`)\n"
                        "2. The COMPLETE, compilable ```glsl``` (or ```slang```) compute shader.\n"
                        "No prose or explanation."
                    ),
                },
            ]
        else:
            retry_msgs = base_msgs + [
                {
                    "role": "user",
                    "content": (
                        "Retry: output ONLY a ```json``` block (`hypothesis`, `subgroup_size`, `grid`) "
                        "followed by the COMPLETE ```glsl``` (or ```slang```) compute shader."
                    ),
                },
            ]
        try:
            r_text, r_meta = call_agent(
                retry_msgs,
                temperature=0.15,
                max_tokens=8192,
                reasoning=False,
            )
            total_cost += float(r_meta["cost_usd"])
            total_spent = float(r_meta["total_spent_usd"])
            r_src, r_lang, r_mode = extract_shader_or_patch(slang_src, r_text)
            if r_src is not None:
                text, cand_src, lang, mode = r_text, r_src, r_lang, f"{r_mode}+retry{retry_idx+1}"
                break
            if r_text:
                text = r_text
        except Exception:
            break

    meta = {"cost_usd": round(total_cost, 8), "total_spent_usd": total_spent}
    obj = extract_json(text) or {}
    hyp = str(obj.get("hypothesis", ""))[:220]
    cand_sg = int(obj.get("subgroup_size") or ir.schedule.subgroup_size)
    if cand_sg not in hw.subgroup_candidates:
        cand_sg = ir.schedule.subgroup_size
    cand_grid: Optional[Tuple[int, int, int]] = None
    raw_grid = obj.get("grid")
    if isinstance(raw_grid, (list, tuple)) and len(raw_grid) >= 1:
        try:
            gx = max(1, int(raw_grid[0]))
            gy = max(1, int(raw_grid[1])) if len(raw_grid) > 1 else 1
            gz = max(1, int(raw_grid[2])) if len(raw_grid) > 2 else 1
            if gx <= 65535 and gy <= 65535 and gz <= 65535 and (gx * gy * gz) <= 4_000_000:
                cand_grid = (gx, gy, gz)
        except Exception:
            cand_grid = None
    return cand_src, lang, cand_sg, cand_grid, hyp, meta, mode


def repair_shader_compile_error(
    broken_src: str,
    lang: str,
    compile_err: str,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Fast non-reasoning (3s, ~$0.0003) surgical compile-error repair for an agent-generated shader.
    Fixes GLSL/Slang syntax/type errors (e.g. uint<->int casts, reserved keywords, missing braces)
    without burning another full reasoning round!
    """
    sys_prompt = (
        f"You are a fast {lang.upper()} syntax/type repair tool. "
        "Fix ONLY the compiler error(s) in the provided shader while preserving its EXACT algorithm, bindings, grid, and workgroup size. "
        f"Return ONLY the complete fixed shader inside a ```{lang}``` fence."
    )
    user_msg = (
        f"Compiler error:\n```\n{compile_err[:1200]}\n```\n\n"
        f"Shader to fix:\n```{lang}\n{broken_src}\n```"
    )
    text, meta = call_agent(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
        temperature=0.1,
        max_tokens=8192,
        reasoning=False,
    )
    fixed_src, _flang, _mode = extract_shader_or_patch(broken_src, text)
    return fixed_src, meta


def propose_megakernel_fusion(
    region: Any,
    mega_src: str,
    unfused_us: float,
    mega_us: float,
    prev_feedback: Optional[List[str]] = None,
) -> Tuple[Optional[str], str, int, Optional[Tuple[int, int, int]], str, Dict[str, Any]]:
    """
    Mode 3: LLM Cross-Stage Fusion INSIDE a Persistent Megakernel.
    Given a verified multi-stage persistent megakernel shader + list of region-internal intermediate
    buffers (dead after the region!), asks the LLM to eliminate `grid_barrier()` and global memory
    round-trips by fusing consecutive stages directly in `shared`/`groupshared` memory or registers.
    """
    hw = get_hardware_profile()
    sg_list = "/".join(str(s) for s in hw.subgroup_candidates)
    tpl_text = load_guides()
    tpl_section = f"\n---\nHardware Template (`{hw.template_name}`):\n{tpl_text}\n" if tpl_text else ""

    internal_list = sorted(region.internal_buf_indices)
    out_list = sorted(set(region.output_buf_indices) - set(region.internal_buf_indices))
    if not out_list:
        out_list = sorted(region.output_buf_indices)

    buf_summary = ", ".join(
        f"mbuf_{i}:{dt}" + ("(DEAD_INTERNAL)" if i in region.internal_buf_indices else ("(LIVE_OUT)" if i in out_list else "(IN)"))
        for i, dt in enumerate(region.unified_buf_dtypes)
    )
    stage_lines = []
    s_idx = 0
    for w_i, w in enumerate(region.waves):
        for sk in w:
            stage_lines.append(
                f"  stage_{s_idx} (wave {w_i}): name={sk.name} gws={sk.gws} lws={sk.lws} est={sk.est_us:.1f}us"
            )
            s_idx += 1
    stages_desc = "\n".join(stage_lines)
    fb_section = ""
    if prev_feedback:
        fb_section = "\nPrevious attempt feedback (FIX THESE EXACT ISSUES!):\n" + "\n".join(
            f"- {fb}" for fb in prev_feedback[-3:]
        ) + "\n"

    sys_prompt = (
        f"You are an expert GPU megakernel compiler engineer optimizing a multi-stage Vulkan 1.3 "
        f"compute pipeline on:\n  Live Device: {hw.summary_line()}\n\n"
        "The baseline shader runs multiple sequential stages separated by `grid_barrier(...)` on a tiny "
        f"{hw.max_persistent_wgs}-workgroup persistent grid and round-trips dead intermediate tensors through VRAM.\n"
        "Your goal: **TRUE BARRIER-FREE CROSS-STAGE FUSION** — keep dead region-internal intermediate buffers "
        f"`{[f'mbuf_{i}' for i in internal_list]}` in registers or `shared`/`groupshared` SLM (<= {hw.max_shared_bytes} B) "
        "so you ELIMINATE `grid_barrier(...)`, ELIMINATE `mega_sync`/`mega_pc`, and launch a FULL-OCCUPANCY "
        "non-persistent grid `[gx, gy, gz]` (e.g. 1 workgroup per LayerNorm/GroupNorm/Softmax row/group, or 1 thread per element)!\n\n"
        "Respond with:\n"
        "1. ```json```: {\"hypothesis\": \"...\", \"subgroup_size\": " + sg_list + ", \"grid\": [gx, gy, gz]}\n"
        "2. Complete optimized ```glsl``` (Vulkan 460) or ```slang``` shader.\n\n"
        "STRICT RULES (MANDATORY):\n"
        f"- Buffers 0..{len(region.unified_buf_dtypes) - 1}: {buf_summary}\n"
        "- Declare ALL `0..N-1` storage buffers at their EXACT binding indices (even dead internal ones, e.g. unused declarations) "
        "with matching element types (`float` / `int` / `uint`).\n"
        "- **BEST PATH (RECOMMENDED)**: Remove ALL `grid_barrier`, `mega_sync`, and `mega_pc` completely! "
        "Then do NOT declare `mega_sync` or push constants, and set `grid` to a full-occupancy 1D/2D/3D grid (`gx,gy,gz <= 65535`).\n"
        f"- **IF you keep `grid_barrier`**: you MUST keep `mega_sync` at binding {len(region.unified_buf_dtypes)}, keep `mega_pc`, "
        f"AND `gx * gy * gz <= {hw.max_persistent_wgs}` (or GPU WILL DEADLOCK!).\n"
        "- You do NOT need to write dead internal buffers " + str([f"mbuf_{i}" for i in internal_list]) + " to VRAM — "
        "only live outputs " + str([f"mbuf_{i}" for i in out_list]) + " are verified (`l2_rel <= 0.005, cos >= 0.99995`)!\n"
        "- GLSL tips: `#version 460`, `layout(local_size_x=..., local_size_y=1, local_size_z=1) in;`, "
        "`layout(set=0, binding=i, std430) buffer Buf_i { float d[]; } mbuf_i;`, NEVER name variables `out`/`in`/`sample`.\n"
        f"{tpl_section}"
    )
    user_msg = (
        f"Megakernel `{region.region_id}` | stages={s_idx} | waves={len(region.waves)} | "
        f"unfused={unfused_us:.1f}us (BEAT THIS!) | naive_persistent={mega_us:.1f}us\n"
        f"Stages:\n{stages_desc}\n"
        f"Dead internal buffers (SAFE to eliminate into regs/SLM!): {[f'mbuf_{i}' for i in internal_list]}\n"
        f"Live output buffers (MUST match golden!): {[f'mbuf_{i}' for i in out_list]}\n"
        f"{fb_section}\n"
        f"Baseline multi-stage Slang source:\n```slang\n{mega_src[:24000]}\n```\n"
        "Fuse these stages into ONE barrier-free high-occupancy kernel eliminating the dead VRAM buffers! "
        "Return ```json``` + complete ```glsl``` or ```slang``` shader."
    )
    base_msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
    text, meta = call_agent(
        base_msgs,
        temperature=0.25,
        max_tokens=32768,
        reasoning=True,
    )
    cand_src, lang, _mode = extract_shader_or_patch(mega_src, text)
    total_cost = float(meta["cost_usd"])
    total_spent = float(meta["total_spent_usd"])
    for _ in range(2):
        if cand_src is not None:
            break
        tail = text[-6000:].strip() if text else ""
        retry_msgs = base_msgs + ([{"role": "assistant", "content": tail}] if tail else []) + [{
            "role": "user",
            "content": (
                "Output ONLY the ```json``` block (`hypothesis`, `subgroup_size`, `grid`) "
                "and the COMPLETE ```glsl``` or ```slang``` megakernel shader implementing your derivation above."
            ),
        }]
        try:
            r_text, r_meta = call_agent(retry_msgs, temperature=0.15, max_tokens=8192, reasoning=False)
            total_cost += float(r_meta["cost_usd"])
            total_spent = float(r_meta["total_spent_usd"])
            r_src, r_lang, _ = extract_shader_or_patch(mega_src, r_text)
            if r_src is not None:
                text, cand_src, lang = r_text, r_src, r_lang
                break
        except Exception:
            break

    meta = {"cost_usd": round(total_cost, 8), "total_spent_usd": total_spent}
    obj = extract_json(text) or {}
    hyp = str(obj.get("hypothesis", ""))[:220]
    cand_sg = int(obj.get("subgroup_size") or hw.default_subgroup_size)
    if cand_sg not in hw.subgroup_candidates:
        cand_sg = hw.default_subgroup_size
    cand_grid: Optional[Tuple[int, int, int]] = None
    raw_grid = obj.get("grid")
    if isinstance(raw_grid, (list, tuple)) and len(raw_grid) >= 1:
        try:
            gx = max(1, int(raw_grid[0]))
            gy = max(1, int(raw_grid[1])) if len(raw_grid) > 1 else 1
            gz = max(1, int(raw_grid[2])) if len(raw_grid) > 2 else 1
            if gx <= 65535 and gy <= 65535 and gz <= 65535:
                cand_grid = (gx, gy, gz)
        except Exception:
            cand_grid = None
    return cand_src, lang, cand_sg, cand_grid, hyp, meta
