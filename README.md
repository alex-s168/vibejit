# vibejit

**Pre-split LoopNest IR Fusion + Universal `VK_KHR_cooperative_matrix` Compiler + Automatic Megakernels + Verified Reasoning GPU Agent** for `tinygrad` (`DEV=VIBEJIT-VK`).

GPU-agnostic by design: dynamically probes live Vulkan 1.3 physical device limits, subgroup sizes, FP16 support, and cooperative matrix `(CM × CN × CK)` shapes at runtime via `vibejit/hw.py` and injects pluggable hardware templates (`docs/xe2_*.md`, `docs/templates/generic_vulkan.md`, or `VIBEJIT_HW_TEMPLATE=...`).

---

## Architecture (v2)

```text
1. Pre-split LoopNest IR Fusion (vibejit/fusion.py)
     Hooks tinygrad `rangeify.get_kernel_graph()` BEFORE `split_kernels()`:
       - Occupancy-aware Split-K (`vibejit_split_reduceop`) for starved reductions
       - Deduplicated whole-step `FusionGraph` of `Ops.STAGE` boundaries & repeated motifs
       - Deterministic multi-buffer inline fusion + optional cached LLM JSON fusion planner

2. Profile-First Pareto Triage (vibejit/profiler.py)
     - Step 0 warmup -> Step 1 steady-state GPU timestamps (`calls * avg_us` per UNIQUE kernel)
     - Ranks unique kernels by GPU time share -> tunes ONLY Top-K hot kernels (~95% GPU time)
     - Never collides with tinygrad `BEAM` or `optimize_local_size` (`cache=False` calls ignored)

3. Universal `VK_KHR_cooperative_matrix` Implicit-GEMM Compiler (vibejit/coopmat.py)
     - Matches Conv2d (fwd / bwd_input / bwd_weight), Linear / MLP GEMMs, and Batched Attention
     - Exhaustive finite-domain decoupling of tinygrad modular padded-Conv2d backward-input tricks
     - Automatic cache-line coalescing analysis + loop-invariant coordinate hoisting + RowMajor SLM
     - Subgroup-private 5 KB `sC` epilogue + fully unrolled SSA `coopmat` accumulators
     - Live-queried `(CM, CN, CK)` & subgroup size from Vulkan (FP32 ABI, FP16 SLM staging -> FP32 accum)

4. Verified Parametric LoopNest Auto-Tuner + Reasoning Agent Expert (scheduler.py + agent.py + verifier.py)
     - Real tinygrad `Opt(LOCAL|UPCAST|UNROLL|GROUP|GROUPTOP)` + `subgroup_size` sweep
     - Optional verified Reasoning Agent Expert (`VIBEJIT_AGENT=1`) with clean un-tiled `NOOPT` math spec,
       Vulkan 460 GLSL + Slang support, custom `grid`, and automatic 3s syntax-repair pass
     - Zero-copy ReBAR `BufferVerifier` verifies EVERY candidate on live GPU buffers before acceptance

5. Automatic Horizontal & Persistent Megakernels (vibejit/megakernel.py + device.py)
     - DAG hazard partitioner over steady-state `run_linear` call graphs
     - Horizontal Wave Megakernels (0 barriers, concurrent independent dispatches)
     - Persistent Megakernels (monotonic push-constant `epoch` + `globallycoherent` grid barrier)
     - Speed-gated & verified per region (`err=0.0e+00`) before activation

6. Batched Vulkan 1.3 Runtime (runtime/vk_lib.c)
     - In-process `libvibejit_vk.so` with 64 storage-buffer bindings, `VK_EXT_subgroup_size_control`,
       `VK_KHR_cooperative_matrix`, `VK_KHR_shader_float16_int8`, `VK_KHR_vulkan_memory_model`,
       batched async command buffers (`vj_sync`), GPU timestamps, and zero-copy ReBAR readback
```

---

## Modules

```text
runtime/vk_lib.c        Batched Vulkan 1.3 compute runtime + live hardware/coopmat capability probing
vibejit/hw.py           Live Vulkan `HWProfile` prober & pluggable hardware template selector
vibejit/ir.py           UOp-derived LoopNest IR (`FusionGraph`, `StageNode`, `KernelLoopNest`, `LoopNestSchedule`)
vibejit/fusion.py       Pre-split `rangeify` LoopNest fusion + occupancy-aware Split-K + agent fusion planner
vibejit/coopmat.py      Universal UOp contraction -> `GL_KHR_cooperative_matrix` Implicit-GEMM compiler
vibejit/megakernel.py   DAG hazard partitioner + Horizontal Wave & Persistent Megakernel Slang emitter
vibejit/profiler.py     Profile-first Pareto triage (Step 0 warmup -> Step 1 steady-state -> Top-K hot set)
vibejit/verifier.py     Zero-copy ReBAR numerical verification harness (`BufferVerifier`)
vibejit/scheduler.py    Executable parametric LoopNest auto-tuner (`LOCAL`/`UPCAST`/`UNROLL`/`GROUP` + `sg`)
vibejit/agent.py        Reasoning GPU agent (JSON fusion planner + GLSL/Slang rewrites + fast compile repair)
vibejit/optimizer.py    Top-K verified orchestrator + `loopnest-viewer` JSON export
vibejit/device.py       Native `DEV=VIBEJIT-VK` tinygrad Device & `lower_and_compile`/`get_runtime`/`run_linear` hooks
vibejit/compiler.py     SHA-256 cached Slang (`slangc`) + Vulkan 460 GLSL (`glslc`) -> SPIR-V compiler
vibejit/cache.py        Persistent disk cache for tuned kernels & fusion plans
vibejit/tui.py          Single-line hot-kernel stderr TUI
viewer/                 Rust egui optimization graph viewer
docs/                   Pluggable hardware optimization templates (`xe2`, `templates/generic_vulkan.md`)
```

---

## Usage

```python
from vibejit import register_vibejit_device
register_vibejit_device()
```

### Env vars

```bash
export DEV=VIBEJIT-VK                      # native Vulkan 1.3 tinygrad device
export VIBEJIT_HW_TEMPLATE=auto            # hardware template override (e.g. xe2, generic_vulkan)
export VIBEJIT_FUSE=1                      # pre-split LoopNest Ops.STAGE fusion (default: 1)
export VIBEJIT_SPLITK=1                    # occupancy-aware Split-K for starved reductions (default: 1)
export VIBEJIT_COOPMAT=1                   # automatic VK_KHR_cooperative_matrix lowering (default: 1)
export VIBEJIT_MEGAKERNEL=1                # automatic horizontal & persistent megakernels (default: 1)
export VIBEJIT_AUTO=1                      # verified parametric LoopNest auto-tuning (default: 1)
export VIBEJIT_AUTO_TRIALS=10              # max schedule trials per hot kernel (default: 10)
export VIBEJIT_TOP_K=28                    # max unique hot kernels to tune (default: 28)
export VIBEJIT_AGENT=0                     # enable verified reasoning LLM agent rewrites (default: 0)
export VIBEJIT_REASONING=1                 # enable reasoning when VIBEJIT_AGENT=1 (default: 1)
export VIBEJIT_REASONING_EFFORT=minimal    # reasoning effort: minimal | low | medium (default: minimal)
export VIBEJIT_AGENT_TOP_K=6               # max hottest kernels sent to agent (default: 6)
export VIBEJIT_AGENT_ROUNDS=2              # max verified agent rounds per hot kernel (default: 2)
export VIBEJIT_BUDGET_USD=1.00             # OpenRouter spend cap (default: 1.00)
export VIBEJIT_TUI=1                       # single-line stderr TUI (default: 1)
export VIBEJIT_VIEWER=0                    # auto-launch loopnest-viewer (default: 0)
```
