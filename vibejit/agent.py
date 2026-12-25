"""
Strict OpenRouter Agent Client for vibejit.
  - Locked model: deepseek/deepseek-v4.1-flash-1214
  - Reasoning disabled for fast, low-cost incremental iterations
  - Spend cap read from VIBEJIT_BUDGET_USD (default: $1.00)
  - Auto-loads docs/xe2_b580_tricks.md & docs/xe2_xmx_dpas_guide.md (prompt-cached)
  - Supports incremental SEARCH/REPLACE patches or full Slang code blocks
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

ALLOWED_MODEL = "deepseek/deepseek-v4.1-flash-1214"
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
    if ENV_FILE.exists():
        for ln in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("OPENROUTER_API_KEY="):
                return ln.split("=", 1)[1].strip()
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
    BUDGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    BUDGET_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_guides() -> str:
    parts: List[str] = []
    for rel in ("docs/xe2_b580_tricks.md", "docs/xe2_xmx_dpas_guide.md"):
        p = ROOT / rel
        if p.exists():
            parts.append(p.read_text(encoding="utf-8").strip())
    return "\n\n---\n".join(parts)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            return json.loads(text[s : e + 1])
        except Exception:
            pass
    return None


def extract_slang_or_patch(base_src: str, text: str) -> Tuple[Optional[str], str]:
    """Apply SEARCH/REPLACE patches if present, else extract raw ```slang``` block."""
    pat = re.compile(r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE", flags=re.DOTALL)
    matches = list(pat.finditer(text))
    if matches:
        out = base_src
        applied = 0
        for m in matches:
            if m.group(1) in out:
                out = out.replace(m.group(1), m.group(2), 1)
                applied += 1
        if applied > 0:
            return out, f"patch({applied})"

    m = re.search(r"```(?:slang|hlsl|glsl)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m and "void main" in m.group(1):
        return m.group(1).strip() + "\n", "full"
    return None, "none"


def call_agent(messages: List[Dict[str, str]], temperature: float = 0.3, max_tokens: int = 3072) -> Tuple[str, Dict[str, Any]]:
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
    cost = float(usage.get("cost", 0.0)) or (max(0, pt - cached) * PRICE_IN + cached * PRICE_CACHE + ct * PRICE_OUT)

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
