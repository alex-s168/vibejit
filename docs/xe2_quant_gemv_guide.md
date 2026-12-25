# Intel Xe2 Quantized GEMV Guide (Q4_0 / Q8_0 Llama-3 Decode)

Goal: maximize **tokens/sec** on Llama-3-8B decode (`M=1`) on Intel Arc B580 (12 GB GDDR6, **456 GB/s** peak).

## Why Quantization Wins Decode
- Decode is **100% GDDR6 bandwidth-bound**.
- Llama-3-8B weights per token:
  - FP32: ~32 GB → ~70 ms/tok (**~14 tok/s** ceiling — exceeds 12 GB VRAM!)
  - FP16: ~16 GB → ~35 ms/tok (**~28 tok/s** ceiling — exceeds 12 GB VRAM!)
  - **Q8_0 (8.5 bpw)**: ~8.5 GB → ~19 ms/tok (**~52 tok/s** ceiling — fits in VRAM!)
  - **Q4_0 (4.5 bpw)**: **~4.5 GB** → **~10–12 ms/tok (`80–100 tok/s` ceiling — fits comfortably in 12 GB VRAM!)**

## Q4_0 Block Format (GGML-compatible, 32 weights / block = 18 bytes)
- `float16_t d` (2 bytes scale) — or packed `uint` header + 16 packed bytes = 18 B (for 16B-aligned GPU loads, we also support `Q4_F32_ALIGNED`: `float scale` + `uvec4 qs` = 20 B or SOA separate `scales[]` + `qs[]`!).
- **SOA layout (fastest on Xe2 ANV!)**:
  - `scales[N, K/32]` as `float16_t` (or `float`)
  - `qs[N, K/8]` as `uint32_t` (8× 4-bit unsigned nibbles `[0..15]`, value = `(nibble - 8) * scale`)
  - Every `uint32_t` unpacks **8 weights** with zero bank misalignment and coalesced 128-bit `uvec4` loads (32 weights = 1 entire Q4_0 block per single `uvec4` load!).

## Winning Xe2 Kernel Pattern
- **1 subgroup (SIMD16 or SIMD32) per 2–4 output rows `n`**.
- Load **1 `uvec4` (32× 4-bit weights)** per lane in one 128-bit transaction!
- Unpack in registers (`bitfieldExtract` / mask+shift), subtract 8, multiply by `scale`, dot against cached `vec4` activations `x[k..k+31]`, reduce once with `subgroupAdd`.
- Target: **≥ 350–400 GB/s effective weight bandwidth** → **4×–8× faster than FP32 GEMV (`177 us → ~25–35 us` for `4096×4096`!)**
