# vibejit

**Pre-split LoopNest IR Fusion + Parametric Xe2 Schedule Auto-Tuner + Verified Vulkan 1.3/Slang Agent** for `tinygrad` (`DEV=VIBEJIT-VK`).

---

## Architecture (v2)

Instead of regex-scraping Slang and calling an LLM on 500+ frozen kernels one by one, `vibejit` operates **top-down** at the right compiler layers:

```text
1. Pre-split LoopNest IR Fusion (vibejit/fusion.py)
     Hooks tinygrad `rangeify.get_kernel_graph()` BEFORE `split_kernels()`:
       - Occupancy-aware Split-K (`vibejit_split_reduceop`) for starved reduce kernels
       - Deduplicated whole-step `FusionGraph` of `Ops.STAGE` boundaries & repeated motifs
       - Deterministic multi-buffer elementwise/epilogue fusion + safe SLM (AddrSpace.LOCAL) promotion
       - Optional LLM Agent Fusion Planner (structured JSON directives on LoopNest templates, cached)

2. Profile-First Pareto Triage (vibejit/profiler.py)
     - Step 0 runs fast default lowering with zero tuning stalls and records `calls * avg_us` per UNIQUE kernel
     - Ranks unique kernels by GPU time share (Amdahl's Law) -> selects ONLY Top-K hot kernels (~85-90% GPU time)
     - Never collides with tinygrad `BEAM` or `optimize_local_size` (`cache=False` calls ignored)

3. Verified Parametric LoopNest Schedule Auto-Tuner (vibejit/scheduler.py + vibejit/verifier.py)
     - Lowers real tinygrad `Opt(OptOps.LOCAL|UPCAST|UNROLL|GROUP|GROUPTOP)` + `subgroup_size` (16/32)
     - Zero-copy ReBAR `BufferVerifier` snapshots/restores live output buffers & verifies `max_abs_err` on EVERY trial

4. Optional Verified Xe2 Micro-Kernel Agent (vibejit/agent.py + vibejit/optimizer.py)
     - Runs ONLY on the Top-K hottest fused kernels AFTER parametric tuning
     - Receives real UOp-derived `KernelLoopNest` IR + Xe2 bottleneck diagnosis + compiler/verifier error feedback
     - Hot-swaps winning `(spv, subgroup_size, grid)` across all live `@TinyJit` instances & caches on disk

5. Batched Vulkan 1.3 Runtime (runtime/vk_lib.c)
     - In-process `libvibejit_vk.so` with 64 storage-buffer bindings, `VK_EXT_subgroup_size_control`,
       batched async command buffers (`vj_sync`), GPU timestamps, and zero-copy ReBAR readback
```

---

## Modules

```text
runtime/vk_lib.c        Batched Vulkan 1.3 compute runtime (64 bufs, SIMD16/32, GPU timestamps, ReBAR)
vibejit/ir.py           Real UOp-derived LoopNest IR (`FusionGraph`, `StageNode`, `KernelLoopNest`, `LoopNestSchedule`)
vibejit/fusion.py       Pre-split `rangeify` LoopNest fusion + occupancy-aware Split-K + agent fusion planner
vibejit/profiler.py     Profile-first Pareto triage (Step 0 profile -> Top-K hot unique kernels)
vibejit/verifier.py     Zero-copy ReBAR numerical verification harness (`BufferVerifier`)
vibejit/scheduler.py    Executable parametric LoopNest auto-tuner (`LOCAL`/`UPCAST`/`UNROLL`/`GROUP` + `sg16`/`32`)
vibejit/agent.py        DeepSeek V4.1 Flash 1214 client (JSON fusion planner + robust Slang rewrite agent)
vibejit/optimizer.py    Top-K verified orchestrator + `loopnest-viewer` JSON export
vibejit/device.py       Native `DEV=VIBEJIT-VK` tinygrad Device & `lower_and_compile`/`get_runtime` hooks
vibejit/compiler.py     SHA-256 cached Slang -> SPIR-V 1.6 compiler
vibejit/cache.py        Persistent disk cache for tuned kernels & fusion plans
vibejit/tui.py          Accurate hot-kernel stderr TUI
viewer/                 Rust egui optimization graph viewer
docs/                   Intel Arc B580 (Xe2 / BMG-G21) optimization playbooks
```

---

## Usage

In your script:

```python
from vibejit import register_vibejit_device
register_vibejit_device()
```

### Env vars

```bash
export DEV=VIBEJIT-VK                      # native Vulkan 1.3 + Slang tinygrad device
export VIBEJIT_FUSE=1                      # pre-split LoopNest Ops.STAGE fusion (default: 1)
export VIBEJIT_SPLITK=1                    # occupancy-aware Split-K for starved reductions (default: 1)
export VIBEJIT_MAX_FUSE_BUFS=12            # max input buffers for inline stage fusion (default: 12)
export VIBEJIT_SLM_FUSE=1                  # safe GLOBAL -> LOCAL (SLM <= 32KB) promotion (default: 1)
export VIBEJIT_AUTO=1                      # verified parametric LoopNest auto-tuning (default: 1)
export VIBEJIT_AUTO_TRIALS=10              # max schedule trials per hot kernel (default: 10)
export VIBEJIT_TOP_K=12                    # max unique hot kernels to tune (default: 12)
export VIBEJIT_COVER_PCT=85.0              # Pareto GPU-time coverage target % (default: 85)
export VIBEJIT_AGENT=0                     # enable DeepSeek V4.1 Flash fusion + top-K rewrites (default: 0)
export VIBEJIT_AGENT_FUSION=1              # pre-split LoopNest agent fusion plan when AGENT=1 (default: 1)
export VIBEJIT_AGENT_TOP_K=6               # max hottest kernels sent to Slang agent (default: 6)
export VIBEJIT_AGENT_ROUNDS=2              # max verified agent rounds per hot kernel (default: 2)
export VIBEJIT_BUDGET_USD=1.00             # OpenRouter spend cap (default: 1.00)
export VIBEJIT_TUI=1                       # single-line stderr TUI (default: 1)
export VIBEJIT_VIEWER=0                    # auto-launch loopnest-viewer (default: 0)
```
