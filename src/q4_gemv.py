"""
Llama-3 Q4_0 Block-Quantized Dequant-Fused GEMV on Intel Arc B580 (Xe2, Mesa ANV).

Weight layout (GPU-friendly SOA, 16-byte aligned for 128-bit uvec4 loads!):
  - Block size: 32 weights per block
  - qs:     [N, K/8] uint32 (each uint32 holds 8 x 4-bit nibbles, 1 uvec4 = 1 full 32-weight block!)
  - scales: [N, K/32] float32 (1 scale per 32-weight block)
  - Dequant: w = (float(nibble) - 8.0) * scale

Compares head-to-head against our best FP32 GEMV (177.19 us @ 378.9 GB/s) on 4096x4096!
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from vulkan_backend import compile_glsl_to_spv, run_spv

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "shaders"
RESULTS_DIR = ROOT / "results"


def pack_q4_soa(W_f32: np.ndarray, block_size: int = 32):
    """Quantize [N, K] row-major FP32 weights into Q4_0 SOA (uvec4-aligned qs + scales)."""
    N, K = W_f32.shape
    assert K % block_size == 0
    num_blocks = K // block_size
    Wb = W_f32.reshape(N, num_blocks, block_size)
    max_abs = np.max(np.abs(Wb), axis=-1)
    scales = (max_abs / 7.0).astype(np.float32)
    inv_s = np.where(scales > 1e-12, 1.0 / scales, 0.0)
    q = np.clip(np.round(Wb * inv_s[..., None]) + 8.0, 0, 15).astype(np.uint32)
    # Pack 8 x 4-bit nibbles per uint32 (little-endian nibbles)
    q8 = q.reshape(N, num_blocks, 4, 8)
    packed = np.zeros((N, num_blocks, 4), dtype=np.uint32)
    for b in range(8):
        packed |= (q8[..., b] << (b * 4))
    qs = packed.reshape(N, K // 8)
    # Dequantized reference weights
    w_deq = ((q.astype(np.float32) - 8.0) * scales[..., None]).reshape(N, K)
    return qs, scales, w_deq


def build_q4_gemv_glsl(N: int, K: int, wg_size: int = 256, sg_size: int = 32, rows_per_sg: int = 1) -> tuple:
    """
    Each subgroup processes `rows_per_sg` output rows cooperatively.
    Every lane loads a full `uvec4` (32 x 4-bit weights = 1 complete Q4_0 block!) in one 128-bit read!
    """
    sgs_per_wg = wg_size // sg_size
    rows_per_wg = sgs_per_wg * rows_per_sg
    gx = (N + rows_per_wg - 1) // rows_per_wg

    glsl = f"""#version 460
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_EXT_control_flow_attributes : enable
layout(local_size_x = {wg_size}, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform PC {{ uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ vec4 X[]; }};      // [K/4]
layout(std430, binding = 1) readonly buffer QSBuf {{ uvec4 QS[]; }};  // [N, K/32] (1 uvec4 = 32 x int4)
layout(std430, binding = 2) readonly buffer ScBuf {{ float SC[]; }};  // [N, K/32]
layout(std430, binding = 3) writeonly buffer YBuf {{ float Y[]; }};   // [N]

float dot_q4_block(uvec4 qv, uint x_vec4_base) {{
    float s = 0.0;
    // 4 uint32s -> 32 nibbles -> 8 vec4 activations
    uint words[4] = uint[4](qv.x, qv.y, qv.z, qv.w);
    [[unroll]] for (uint w = 0u; w < 4u; ++w) {{
        uint word = words[w];
        vec4 x0 = X[x_vec4_base + w * 2u];
        vec4 x1 = X[x_vec4_base + w * 2u + 1u];
        vec4 w0 = vec4(
            float((word >>  0u) & 0xFu) - 8.0,
            float((word >>  4u) & 0xFu) - 8.0,
            float((word >>  8u) & 0xFu) - 8.0,
            float((word >> 12u) & 0xFu) - 8.0
        );
        vec4 w1 = vec4(
            float((word >> 16u) & 0xFu) - 8.0,
            float((word >> 20u) & 0xFu) - 8.0,
            float((word >> 24u) & 0xFu) - 8.0,
            float((word >> 28u) & 0xFu) - 8.0
        );
        s += dot(w0, x0) + dot(w1, x1);
    }}
    return s;
}}

void main() {{
    uint nb = pc.K >> 5; // K / 32 blocks per row
    uint lane = gl_SubgroupInvocationID;
    uint row0 = (gl_WorkGroupID.x * {sgs_per_wg}u + gl_SubgroupID) * {rows_per_sg}u;

    float acc[{rows_per_sg}];
    for (uint r = 0u; r < {rows_per_sg}u; ++r) acc[r] = 0.0;

    for (uint b = lane; b < nb; b += {sg_size}u) {{
        uint xb = b * 8u;
        for (uint r = 0u; r < {rows_per_sg}u; ++r) {{
            uint row = row0 + r;
            if (row < pc.N) {{
                uint idx = row * nb + b;
                acc[r] = fma(SC[idx], dot_q4_block(QS[idx], xb), acc[r]);
            }}
        }}
    }}

    for (uint r = 0u; r < {rows_per_sg}u; ++r) {{
        float res = subgroupAdd(acc[r]);
        uint row = row0 + r;
        if (lane == 0u && row < pc.N) Y[row] = res;
    }}
}}
"""
    return glsl, (gx, 1, 1)


def main() -> None:
    N, K = 4096, 4096
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((K,), dtype=np.float32) * 0.2
    W = rng.standard_normal((N, K), dtype=np.float32) * 0.05
    qs, scales, w_deq = pack_q4_soa(W)
    ref = (w_deq @ x).astype(np.float32)

    q4_bytes = float(qs.nbytes + scales.nbytes + x.nbytes + ref.nbytes)
    print(f"=== Llama-3 Q4_0 Dequant-Fused GEMV ({N}x{K}) | {q4_bytes/1e6:.2f} MB (vs 67.1 MB FP32 = {67.1/(q4_bytes/1e6):.2f}x smaller!) ===")

    results: List[Dict[str, Any]] = []
    for wg, sg, rps in [(128, 16, 1), (128, 16, 2), (128, 32, 1), (128, 32, 2), (256, 16, 1), (256, 16, 2), (256, 32, 1), (256, 32, 2), (256, 32, 4), (512, 32, 2)]:
        glsl, grid = build_q4_gemv_glsl(N, K, wg_size=wg, sg_size=sg, rows_per_sg=rps)
        spv = SHADERS_DIR / f"q4_gemv_wg{wg}_sg{sg}_r{rps}.spv"
        ok_c, err_c, cms = compile_glsl_to_spv(glsl, spv)
        if not ok_c:
            print(f"  [FAIL] wg={wg} sg={sg} r={rps} | glslc: {err_c[:120]}")
            continue
        push = struct.pack("<II", N, K).hex()
        bufs = [(x.nbytes, x, False), (qs.nbytes, qs, False), (scales.nbytes, scales, False), (ref.nbytes, None, True)]
        ok_r, stats, outs = run_spv(spv, grid=grid, buffers=bufs, subgroup_size=sg, push_hex=push, warmup=5, iters=25)
        if not ok_r:
            print(f"  [FAIL] wg={wg} sg={sg} r={rps} | vk: {stats.get('error','')[:120]}")
            continue
        got = outs[3][: ref.size]
        max_abs = float(np.max(np.abs(got - ref)))
        verified = bool(np.all(np.isfinite(got)) and max_abs < 5e-3)
        med_us = float(stats["median_ms"]) * 1000.0
        gb_s = (q4_bytes / (med_us * 1e-6)) / 1e9
        sol_pct = gb_s / 456.0 * 100.0
        sp_vs_fp32 = 177.19 / med_us
        rec = {
            "wg": wg, "sg": sg, "rows_per_sg": rps,
            "median_us": round(med_us, 2), "min_us": round(float(stats["min_ms"]) * 1000.0, 2),
            "gb_s": round(gb_s, 1), "sol_pct": round(sol_pct, 1),
            "speedup_vs_fp32_best": round(sp_vs_fp32, 2),
            "compile_ms": round(cms, 1), "max_abs_err": max_abs, "verified": verified,
        }
        results.append(rec)
        print(f"  [{'PASS' if verified else 'FAIL'}] wg={wg:3d} sg={sg:2d} r={rps} | {med_us:6.2f} us (min {rec['min_us']:5.2f}) | {gb_s:6.1f} GB/s ({sol_pct:5.1f}% SOL) | {sp_vs_fp32:4.2f}x vs FP32! | c={cms:.1f}ms | err={max_abs:.2e}")

    valid = [r for r in results if r["verified"]]
    if valid:
        best = min(valid, key=lambda x: x["median_us"])
        print(f"\n  => BEST Q4_0 GEMV: {best['median_us']:.2f} us ({best['gb_s']:.1f} GB/s, {best['sol_pct']:.1f}% SOL, **{best['speedup_vs_fp32_best']:.2f}x faster than best FP32 GEMV!**)")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "q4_gemv.json").write_text(json.dumps({"best": best, "runs": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
