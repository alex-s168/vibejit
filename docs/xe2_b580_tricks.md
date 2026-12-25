# Intel Arc B580 (Battlemage Xe2 / BMG-G21) — Mesa ANV 26.3.2 Kernel Optimization Playbook

Compact, high-signal hardware tricks injected into every `loopnest-xe2` optimizer agent.

## 1. Exact Hardware Profile (Measured Live via `vk_runner --probe`)
- **GPU:** Intel(R) Arc(tm) B580 Graphics (`0x8086:0xe20b`, BMG-G21, Xe2)
- **Driver:** Mesa 26.3.2 (ANV, Vulkan 1.4.363) — includes the 26.1.7+ decode throughput jump
- **Compute units:** **20 Xe2-cores**, 160 XVEs (512-bit vector), 160 XMX DPAS engines
- **Clocks:** 2670 MHz base / ~2850 MHz boost
- **VRAM / Memory:** 12,216 MiB GDDR6, 192-bit @ 19 Gbps (**456 GB/s peak**, ~425 GB/s `clpeak`)
- **Cache hierarchy:** **18 MB shared L2**, **48 KB SLM per workgroup** (`maxComputeSharedMemorySize = 49152`)
- **Compute limits:** `maxComputeWorkGroupInvocations = 1024`, `timestampPeriod = 52.0833 ns`
- **Subgroup sizes:** `16` or `32` via `VK_EXT_subgroup_size_control` (`subgroup_rotate` supported)
- **Native XMX (`VK_KHR_cooperative_matrix`, scope = Subgroup = 3):**
  - `8×16×16`: `fp16 × fp16 + fp16 → fp16` and `fp16 × fp16 + fp32 → fp32`
  - `8×16×16`: `bf16 × bf16 + bf16 → bf16` and `bf16 × bf16 + fp32 → fp32`
  - `8×16×32`: `i8 × i8 + i32 → i32` and `u8 × u8 + u32 → u32`

## 2. Winning Xe2 / Mesa ANV Rules (Proven on This Machine)
1. **SIMD16 vs SIMD32 (`subgroup_size`):**
   - **XMX DPAS (`coopMatMulAdd`) MUST use `subgroup_size = 16`** (Mesa `brw` mandates SIMD16 DPAS for 512-bit GRF alignment).
   - **Memory-latency-bound persistent megakernels / register-heavy GEMMs:** `sg=16` often wins big (e.g., `megakernel 20×512`: `sg=16` hit **61.82 us** vs `99.53 us` for `sg=32` — **1.61× faster**; `gemm_prefill 64×64×16 reg=4×4`: `sg=16` beat `sg=32` by **1.18×**).
   - **Wide coalesced streaming reductions (`rmsnorm`, `softmax`, `vec4` GEMV):** `sg=32` minimizes cross-subgroup SLM reduction stages and barrier overhead.
2. **Vectorized Global & SLM Loads (`vec4` / `uvec4`):**
   - Always prefer **128-bit (`vec4` float / `uvec4` = 8×`fp16`)** coalesced loads and stores when strides are aligned.
   - Scalar `float16_t` SLM loads into `sA`/`sB` severely underutilize GDDR6 & XMX (`20.65 TFLOPS` vs **109.4 TFLOPS** peak!). Load `uvec4` / `uvec2` chunks into SLM, and store into SLM with **16-byte-aligned padding (`+8` halfs or `+4` floats)**.
3. **SLM Bank-Conflict Avoidance:**
   - Intel SLM uses **32-bit (4-byte) banks**. Pad row strides in `shared` arrays (`+1` or `+4` floats for FP32; `+8` halfs for FP16 so `coopMatLoad` stays 16B-aligned).
4. **Register Pressure & GRF Spills:**
   - Xe2 has 512-bit GRFs. Oversized register tiles (e.g., `coopmat<float> acc[4][4]` = 16 accumulator tiles per subgroup) trigger **scratch-space spills** and tank throughput (measured: `r=4×4` dropped from **8.53 → 1.42 TFLOPS**!).
   - Sweet spot for XMX DPAS on B580: **`acc[2][2]` or `acc[4][2]`** (`sg=4×2` or `sg=2×4`, `tile=128×64×32` or `64×128×32`, `bk=32..64`).
5. **Eliminate Redundant Global Reads & Barriers:**
   - **FlashAttention:** Do NOT barrier per key-row! Tile K/V into SLM, compute an entire score block per query row, update online softmax `(m, l, o_acc)` across the tile, then barrier once. (Measured: **38.11× speedup**, `2,492.87 → 65.42 us`!)
   - **RMSNorm / Residual+RMSNorm / Softmax:** If `row_bytes / wg_size` fits in registers, keep `x` (or `exp(x-max)`) in registers across the reduction instead of re-reading from global memory.
   - **GEMV Decode (`M=1`):** Stream multiple `vec4` columns per subgroup (2×–4×) so the activation `x[k]` is reused in registers across columns. (Measured: **378.9 GB/s = 83.1% of peak** — already faster than typical `llama.cpp` B580 decode!)
6. **Persistent Megakernels (Deadlock Safety):**
   - Vulkan ANV has NO implicit cooperative grid launch. Any `coherent` atomic spin-barrier **MUST** cap `num_workgroups <= 20` (1 persistent WG per Xe2 core). Use `VK_KHR_vulkan_memory_model` + `memoryBarrierBuffer()`.
7. **L2 Residency Awareness:**
   - The B580 has an **18 MB shared L2**. Tensors fitting in 18 MB (`swiglu`, `rmsnorm`, `softmax`, small `gemm`) show >456 GB/s effective BW during warm runs — focus optimization on instruction issue, coalescing, and barrier reduction rather than chasing DRAM prefetching.
8. **Precision & Correctness:**
   - Accumulate matrix products and reductions in **FP32**.
   - Never leave non-finite values (`NaN`/`Inf`) from unguarded `exp()` or `inversesqrt(0.0)`.
   - Respect exact descriptor bindings, buffer element types, and `push_constant` layout.

## 3. Target Speed Ceilings to Beat (Real-World B580 Benchmarks)
- **GDDR6 Bandwidth (`clpeak`):** ~425 GB/s (93% of 456 GB/s peak)
- **Decode GEMV (`llama.cpp` Vulkan / SYCL):** ~290–355 GB/s (our best so far: **378.9 GB/s!**)
- **FP32 Vector Peak (`vkpeak`):** 12.9–13.6 TFLOPS (our best so far: **3.69 TFLOPS**)
- **FP16 XMX Peak (`oneDNN` / `XeTLA`):** ~100–105 TFLOPS out of 109.4–116.7 TFLOPS (our first unoptimized prototype: **20.65 TFLOPS**)
