# Generic Vulkan 1.3 Compute GPU Optimization Template

Hardware-agnostic Vulkan 1.3 compute optimization rules when no vendor-specific template is matched.

1. **Coalesced Memory Access:**
   - Map `gl_LocalInvocationID.x` (`gtid.x`) to the contiguous stride-1 memory dimension so each subgroup issues full cache-line transactions.
   - Prefer `vec4` / 128-bit loads and stores when addresses and strides are 4-element aligned.
2. **Eliminate Register Spills:**
   - Avoid oversized private per-thread arrays (`float buf[64+]`). Keep per-thread live accumulators compact (`<= 16–32` floats) by distributing work across threads and workgroups.
3. **Shared Memory (SLM / LDS) Tiling:**
   - For GEMM, Conv2d, and Attention, cooperatively load input/weight/K/V tiles into `shared` / `groupshared` memory (staying within the device's `maxComputeSharedMemorySize`), pad row strides by `+1` or `+4` floats to avoid bank conflicts, synchronize once per tile, and compute register-blocked outer products from shared memory.
4. **Subgroup & Tree Reductions:**
   - Use `subgroupAdd` / `subgroupMax` (`GL_KHR_shader_subgroup_arithmetic`) or `WaveActiveSum` / `WaveActiveMax` before reducing across subgroups in `shared` memory.
5. **Occupancy & Workgroup Sizing:**
   - Choose total workgroup invocations as a clean multiple of the device subgroup size (typically 64, 128, or 256 threads) and dispatch enough workgroups to saturate all compute units.
6. **Correctness:**
   - Accumulate reductions and matrix products in FP32. Preserve exact descriptor set 0 bindings `0..N-1` and guard all out-of-bounds accesses.
