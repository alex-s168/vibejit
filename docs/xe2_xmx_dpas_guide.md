# Intel Xe2 XMX DPAS Optimization Guide (BMG-G21 / Mesa ANV 26.3.2)

Goal: push `1024×4096×4096` `fp16 × fp16 + fp32 → fp32` GEMM from **30.23 TFLOPS** toward **60–95+ TFLOPS** (peak: 109.4 TFLOPS @ 2670 MHz, 116.7 @ 2850 MHz).

## 1. The 5 Biggest Levers Beyond 30 TFLOPS
1. **128-bit Vectorized Global → SLM Transfers (`uvec4` = 8× `float16_t`):**
   - Declare a readonly `uvec4` alias buffer (or load `uvec4` directly from binding 0/1) and unpack into `shared float16_t` with `unpackFloat2x16` / `uvec4`.
   - Every thread issues 16-byte coalesced transactions; reduces load instruction count by **8×**.
2. **Workgroup Tile & `bk` Tuning (stay under 49,152 B SLM!):**
   - `tile_m=128, tile_n=128, bk=32`:
     - `sA`: `128 × (32+8) × 2 B = 10,240 B`
     - `sB`: `32 × (128+8) × 2 B = 8,704 B`
     - Total: **18,944 B** (39% of 48 KB → **2 WGs fit per Xe2 core**!).
   - `double-buffer` `sA[2]` + `sB[2]` at `128×64×32` = `2 × (10,240 + 4,608) = 29,696 B` (fits in 48 KB!).
   - `tile_m=128, tile_n=64, bk=64`:
     - `sA`: `128 × (64+8) × 2 B = 18,432 B`
     - `sB`: `64 × (64+8) × 2 B = 9,216 B`
     - Total: **27,648 B** (halves barrier frequency across K!).
3. **Register-Budgeted Subgroup Tile (NO GRF SPILLS):**
   - Mandatory `local_size_x = 16` (SIMD16 DPAS).
   - Safe accumulator counts per subgroup: **`acc[2][2]` (4 tiles)**, **`acc[4][2]` (8 tiles)**, **`acc[2][4]` (8 tiles)**.
   - Avoid `acc[4][4]` (16 tiles → instant GRF scratch spill!).
4. **Software Pipelining Across `kk` and `k0`:**
   - Issue `coopMatLoad` for `kk+16` while executing `coopMatMulAdd` on `kk`.
   - With double-buffered SLM, issue global `uvec4` loads into registers *before* `barrier()`, execute DPAS on current buffer, then store registers into next buffer.
5. **L2 Cache Swizzling (18 MB L2 on B580):**
   - Standard row-major `gl_WorkGroupID.{x,y}` sweeps entire rows of B repeatedly.
   - Grouping `pid_m` in strips of `GROUP_M = 4..8` keeps both A and B panels resident in the 18 MB L2!

## 2. Exact Mesa ANV `glslc` Rules
- Required header:
  ```glsl
  #version 460
  #pragma use_vulkan_memory_model
  #extension GL_KHR_cooperative_matrix : enable
  #extension GL_KHR_memory_scope_semantics : enable
  #extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
  #extension GL_EXT_shader_16bit_storage : enable
  ```
- Valid Xe2 shape: `coopmat<float16_t, gl_ScopeSubgroup, 8, 16, gl_MatrixUseA>`, `16x16` `MatrixUseB`, `8x16` `float` `MatrixUseAccumulator`.
- Keep SLM row stride padded by **`+8` halfs (16 B)** for conflict-free, aligned `coopMatLoad`.
