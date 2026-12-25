"""
Real Intel Xe2 XMX Hardware Matrix Multiplication (DPAS) via VK_KHR_cooperative_matrix!

Uses the exact native B580 (BMG G21, Mesa ANV 26.3.2) cooperative matrix shape:
  M=8, N=16, K=16 : fp16 x fp16 + fp32 -> fp32 (scope = Subgroup, REQUIRED SIMD16!)

Sweeps both direct global coopMatLoad and SLM-staged tiled XMX GEMM across
Llama-3 prefill shapes and compares TFLOPS against B580's 109.4-116.7 TFLOPS XMX peak!
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from vulkan_backend import compile_glsl_to_spv, run_spv

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "shaders"
RESULTS_DIR = ROOT / "results"


def build_xmx_direct_glsl(M: int, N: int, K: int, sg_m: int = 2, sg_n: int = 2, rm: int = 2, rn: int = 2) -> Tuple[str, tuple]:
    """
    Each subgroup (SIMD16) computes an (rm*8) x (rn*16) output tile using Xe2 XMX DPAS!
    Workgroup has (sg_m * sg_n) subgroups -> total tile = (sg_m*rm*8) x (sg_n*rn*16).
    """
    wg_x = sg_n * 16
    wg_y = sg_m
    tile_m = sg_m * rm * 8
    tile_n = sg_n * rn * 16
    gx = (N + tile_n - 1) // tile_n
    gy = (M + tile_m - 1) // tile_m

    glsl = f"""#version 460
#pragma use_vulkan_memory_model
#extension GL_KHR_cooperative_matrix : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable

layout(local_size_x = 16, local_size_y = {sg_n}, local_size_z = {sg_m}) in;

layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer ABuf {{ float16_t A[]; }};
layout(std430, binding = 1) readonly buffer BBuf {{ float16_t B[]; }};
layout(std430, binding = 2) writeonly buffer CBuf {{ float C[]; }};

void main() {{
    const uint CM = 8u;
    const uint CN = 16u;
    const uint CK = 16u;

    uint sg_n_id = gl_LocalInvocationID.y;
    uint sg_m_id = gl_LocalInvocationID.z;
    uint row0 = (gl_WorkGroupID.y * {sg_m}u + sg_m_id) * ({rm}u * CM);
    uint col0 = (gl_WorkGroupID.x * {sg_n}u + sg_n_id) * ({rn}u * CN);

    coopmat<float, gl_ScopeSubgroup, 8, 16, gl_MatrixUseAccumulator> acc[{rm}][{rn}];
    for (uint i = 0; i < {rm}; ++i)
        for (uint j = 0; j < {rn}; ++j)
            acc[i][j] = coopmat<float, gl_ScopeSubgroup, 8, 16, gl_MatrixUseAccumulator>(0.0);

    for (uint k0 = 0; k0 < pc.K; k0 += CK) {{
        coopmat<float16_t, gl_ScopeSubgroup, 8, 16, gl_MatrixUseA> a_frag[{rm}];
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b_frag[{rn}];

        for (uint i = 0; i < {rm}; ++i) {{
            uint a_idx = (row0 + i * CM) * pc.K + k0;
            coopMatLoad(a_frag[i], A, a_idx, pc.K, gl_CooperativeMatrixLayoutRowMajor);
        }}
        for (uint j = 0; j < {rn}; ++j) {{
            uint b_idx = k0 * pc.N + (col0 + j * CN);
            coopMatLoad(b_frag[j], B, b_idx, pc.N, gl_CooperativeMatrixLayoutRowMajor);
        }}
        for (uint i = 0; i < {rm}; ++i) {{
            for (uint j = 0; j < {rn}; ++j) {{
                acc[i][j] = coopMatMulAdd(a_frag[i], b_frag[j], acc[i][j]);
            }}
        }}
    }}

    for (uint i = 0; i < {rm}; ++i) {{
        for (uint j = 0; j < {rn}; ++j) {{
            uint c_idx = (row0 + i * CM) * pc.N + (col0 + j * CN);
            coopMatStore(acc[i][j], C, c_idx, pc.N, gl_CooperativeMatrixLayoutRowMajor);
        }}
    }}
}}
"""
    return glsl, (gx, gy, 1), tile_m, tile_n


def build_xmx_slm_glsl(M: int, N: int, K: int, sg_m: int = 2, sg_n: int = 4, rm: int = 2, rn: int = 2, bk: int = 32) -> tuple:
    """
    SLM-staged tiled Xe2 XMX DPAS GEMM: cooperatively loads A/B tiles into 48 KB SLM
    to maximize L2/SLM reuse across subgroups!
    """
    tile_m = sg_m * rm * 8
    tile_n = sg_n * rn * 16
    num_threads = 16 * sg_n * sg_m
    gx = (N + tile_n - 1) // tile_n
    gy = (M + tile_m - 1) // tile_m
    # Pad SLM stride by 8 halfs (16 bytes) for clean Xe2 16-byte coopMatLoad alignment
    pad = 8
    stride_a = bk + pad
    stride_b = tile_n + pad

    glsl = f"""#version 460
#pragma use_vulkan_memory_model
#extension GL_KHR_cooperative_matrix : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable

layout(local_size_x = 16, local_size_y = {sg_n}, local_size_z = {sg_m}) in;

layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer ABuf {{ float16_t A[]; }};
layout(std430, binding = 1) readonly buffer BBuf {{ float16_t B[]; }};
layout(std430, binding = 2) writeonly buffer CBuf {{ float C[]; }};

shared float16_t sA[{tile_m} * {stride_a}];
shared float16_t sB[{bk} * {stride_b}];

void main() {{
    const uint CM = 8u;
    const uint CN = 16u;
    const uint CK = 16u;

    uint lane = gl_LocalInvocationID.x;
    uint sg_n_id = gl_LocalInvocationID.y;
    uint sg_m_id = gl_LocalInvocationID.z;
    uint tid = (sg_m_id * {sg_n}u + sg_n_id) * 16u + lane;

    uint wg_row0 = gl_WorkGroupID.y * {tile_m}u;
    uint wg_col0 = gl_WorkGroupID.x * {tile_n}u;
    uint local_row0 = sg_m_id * ({rm}u * CM);
    uint local_col0 = sg_n_id * ({rn}u * CN);

    coopmat<float, gl_ScopeSubgroup, 8, 16, gl_MatrixUseAccumulator> acc[{rm}][{rn}];
    for (uint i = 0; i < {rm}; ++i)
        for (uint j = 0; j < {rn}; ++j)
            acc[i][j] = coopmat<float, gl_ScopeSubgroup, 8, 16, gl_MatrixUseAccumulator>(0.0);

    for (uint k0 = 0; k0 < pc.K; k0 += {bk}u) {{
        // Cooperative SLM load A[{tile_m} x {bk}]
        for (uint idx = tid; idx < {tile_m * bk}u; idx += {num_threads}u) {{
            uint r = idx / {bk}u;
            uint c = idx % {bk}u;
            sA[r * {stride_a}u + c] = A[(wg_row0 + r) * pc.K + (k0 + c)];
        }}
        // Cooperative SLM load B[{bk} x {tile_n}]
        for (uint idx = tid; idx < {bk * tile_n}u; idx += {num_threads}u) {{
            uint r = idx / {tile_n}u;
            uint c = idx % {tile_n}u;
            sB[r * {stride_b}u + c] = B[(k0 + r) * pc.N + (wg_col0 + c)];
        }}
        barrier();

        for (uint kk = 0; kk < {bk}u; kk += CK) {{
            coopmat<float16_t, gl_ScopeSubgroup, 8, 16, gl_MatrixUseA> a_frag[{rm}];
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b_frag[{rn}];
            for (uint i = 0; i < {rm}; ++i) {{
                coopMatLoad(a_frag[i], sA, (local_row0 + i * CM) * {stride_a}u + kk, {stride_a}u, gl_CooperativeMatrixLayoutRowMajor);
            }}
            for (uint j = 0; j < {rn}; ++j) {{
                coopMatLoad(b_frag[j], sB, kk * {stride_b}u + (local_col0 + j * CN), {stride_b}u, gl_CooperativeMatrixLayoutRowMajor);
            }}
            for (uint i = 0; i < {rm}; ++i) {{
                for (uint j = 0; j < {rn}; ++j) {{
                    acc[i][j] = coopMatMulAdd(a_frag[i], b_frag[j], acc[i][j]);
                }}
            }}
        }}
        barrier();
    }}

    for (uint i = 0; i < {rm}; ++i) {{
        for (uint j = 0; j < {rn}; ++j) {{
            uint c_idx = (wg_row0 + local_row0 + i * CM) * pc.N + (wg_col0 + local_col0 + j * CN);
            coopMatStore(acc[i][j], C, c_idx, pc.N, gl_CooperativeMatrixLayoutRowMajor);
        }}
    }}
}}
"""
    return glsl, (gx, gy, 1), tile_m, tile_n


def bench_xmx_config(M: int, N: int, K: int, mode: str, sg_m: int, sg_n: int, rm: int, rn: int, bk: int = 32, iters: int = 20) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    A = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
    B = (rng.standard_normal((K, N)) * 0.1).astype(np.float16)
    ref = (A.astype(np.float32) @ B.astype(np.float32)).astype(np.float32)

    if mode == "direct":
        glsl, grid, tm, tn = build_xmx_direct_glsl(M, N, K, sg_m=sg_m, sg_n=sg_n, rm=rm, rn=rn)
        tag = f"xmx_dir_{M}x{N}x{K}_sg{sg_m}x{sg_n}_r{rm}x{rn}"
    else:
        glsl, grid, tm, tn = build_xmx_slm_glsl(M, N, K, sg_m=sg_m, sg_n=sg_n, rm=rm, rn=rn, bk=bk)
        tag = f"xmx_slm_{M}x{N}x{K}_sg{sg_m}x{sg_n}_r{rm}x{rn}_bk{bk}"

    if M % tm != 0 or N % tn != 0 or K % bk != 0:
        return {"ok": False, "tag": tag, "error": f"non-divisible tile {tm}x{tn}x{bk}"}

    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    spv = SHADERS_DIR / f"{tag}.spv"
    ok_c, err_c, compile_ms = compile_glsl_to_spv(glsl, spv)
    if not ok_c:
        return {"ok": False, "tag": tag, "error": f"glslc: {err_c[:180]}", "compile_ms": compile_ms}

    push_hex = struct.pack("<III", M, N, K).hex()
    buffers = [
        (A.nbytes, A, False),
        (B.nbytes, B, False),
        (ref.nbytes, None, True),
    ]
    # REQUIRED: subgroup_size=16 for Intel Xe2 DPAS!
    ok_r, stats, outs = run_spv(spv, grid=grid, buffers=buffers, subgroup_size=16, push_hex=push_hex, warmup=4, iters=iters, timeout=30)
    if not ok_r:
        return {"ok": False, "tag": tag, "error": f"vk: {stats.get('error','')[:180]}", "compile_ms": compile_ms}

    got = outs[2][: ref.size].reshape(M, N)
    max_abs = float(np.max(np.abs(got - ref)))
    verified = bool(np.all(np.isfinite(got)) and max_abs < 5e-2)
    med_us = float(stats["median_ms"]) * 1000.0
    flops = 2.0 * M * N * K
    tflops = (flops / (med_us * 1e-6)) / 1e12
    # Theoretical B580 XMX FP16 peak: 109.4 TFLOPS @ 2670 MHz (116.7 @ 2850 MHz)
    sol_pct = (tflops / 109.4) * 100.0
    return {
        "ok": True,
        "verified": verified,
        "tag": tag,
        "shape": [M, N, K],
        "mode": mode,
        "tile": f"{tm}x{tn}x{bk}",
        "median_us": round(med_us, 2),
        "min_us": round(float(stats["min_ms"]) * 1000.0, 2),
        "tflops": round(tflops, 2),
        "sol_xmx_pct": round(sol_pct, 1),
        "compile_ms": round(compile_ms, 1),
        "max_abs_err": max_abs,
    }


def main() -> None:
    all_res: List[Dict[str, Any]] = []
    for (M, N, K) in [(256, 1024, 1024), (1024, 4096, 4096)]:
        print(f"\n=== Intel Xe2 XMX DPAS (VK_KHR_cooperative_matrix fp16->fp32, SIMD16) | {M}x{N}x{K} ===")
        configs = [
            ("direct", 2, 2, 2, 2, 16),
            ("direct", 2, 4, 2, 2, 16),
            ("direct", 4, 2, 2, 2, 16),
            ("direct", 2, 2, 4, 2, 16),
            ("direct", 2, 2, 4, 4, 16),
            ("slm",    2, 2, 2, 2, 32),
            ("slm",    2, 4, 2, 2, 32),
            ("slm",    4, 2, 4, 2, 32),
            ("slm",    2, 4, 4, 2, 32),
        ]
        shape_res = []
        for mode, sgm, sgn, rm, rn, bk in configs:
            r = bench_xmx_config(M, N, K, mode, sgm, sgn, rm, rn, bk, iters=15 if M >= 1024 else 20)
            all_res.append(r)
            shape_res.append(r)
            if r.get("ok") and r.get("verified"):
                print(f"  [PASS] {r['mode']:6s} sg={sgm}x{sgn} r={rm}x{rn} tile={r['tile']:11s} | {r['median_us']:8.2f} us (min {r['min_us']:7.2f}) | {r['tflops']:6.2f} TFLOPS ({r['sol_xmx_pct']:5.1f}% XMX) | c={r['compile_ms']:.1f}ms | err={r['max_abs_err']:.2e}")
            else:
                err_msg = r.get("error") or f"err={r.get('max_abs_err')}"
                print(f"  [FAIL] {r['tag']} | {err_msg[:120]}")
        valid = [r for r in shape_res if r.get("ok") and r.get("verified")]
        if valid:
            best = max(valid, key=lambda x: x["tflops"])
            print(f"  => BEST {M}x{N}x{K}: {best['tflops']:.2f} TFLOPS ({best['median_us']:.2f} us, {best['sol_xmx_pct']:.1f}% of 109.4 TFLOPS XMX peak) [{best['tag']}]")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "xmx_gemm.json").write_text(json.dumps({"results": all_res}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
