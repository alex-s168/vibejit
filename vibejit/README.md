# `DEV=VIBEJIT-CL` — Drop-in tinygrad BEAM & `@TinyJit` Hook

Replaces tinygrad's brute-force `BEAM` search with LoopNest-Xe2's **incremental, SHA-256 cached** auto-explore + **DeepSeek V4.1 Flash 1214** agent optimizer (works for **both inference and training**).

## 1. Environment Variables
```bash
export PYTHONPATH=/home/alex/.gemini/antigravity/scratch/loopnest-xe2:$PYTHONPATH
export OPENROUTER_API_KEY="sk-or-v1-..."   # read from env first (falls back to .env)
export DEV=VIBEJIT-CL
export VIBEJIT_AUTO=1      # fast local-workgroup/schedule sweep (default: 1)
export VIBEJIT_AGENT=1     # enable incremental DeepSeek V4.1 Flash 1214 rewrites (default: 0)
export VIBEJIT_VIEWER=1    # auto-open the Rust egui Optimization Graph Viewer (default: 0)
export VIBEJIT_TUI=1       # live stderr progress bar + sparkline + cost counter (default: 1)
```

## 2. Two-Line Hook in Your Latest `tinygrad` Fork
1. Copy or import `vibejit/device.py` so `DEV=VIBEJIT-CL` resolves to `VibeJitCLDevice` (inherits `CLDevice` / Mesa rusticl / Intel OpenCL).
2. In tinygrad's `beam_search()` entrypoint (`tinygrad/engine/search.py` or `codegen/opt/search.py`):
```python
from vibejit import is_vibejit_enabled, vibejit_beam_replacement
if is_vibejit_enabled():
    return vibejit_beam_replacement(k, rawbufs, amt, allow_test_size, disable_cache)
```

## 3. Why `@TinyJit` + Training Stays Fast
- Every unique lowered kernel (forward **and** backward autograd!) is hashed by `(name, src, gws, lws, dtypes)` into `state/vibejit_cache/`.
- Repeat `@TinyJit` calls and subsequent training epochs hit the cache in **< 0.5 ms**!
- Every agent rewrite receives `docs/xe2_b580_tricks.md` (prompt-cached, `$0.002/1M`), uses **incremental SEARCH/REPLACE patches**, and respects the strict **`$3.00` cap** in `state/budget.json`.
