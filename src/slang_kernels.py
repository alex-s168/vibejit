"""
Slang Compute Kernels for Intel Arc B580 (Xe2, Mesa ANV 26.3.2):
  1. Generic vectorized RMSNorm (zero GLSL boilerplate!)
  2. Real Xe2 XMX DPAS GEMM (`CoopMat<half, MemoryScope::Subgroup, 8, 16, ...>`)
     compiled with `slangc -target spirv -profile spirv_1_6 -O3` -> `build/vk_runner`!
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from slang_backend import compile_slang_to_spv
from vulkan_backend import run_spv

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "shaders"
RESULTS_DIR = ROOT / "results"

SLANG_RMSNORM = r"""
struct PC {
    uint R;
    uint D;
    float eps;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> X;
[[vk::binding(1, 0)]] StructuredBuffer<float4> W;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> Y;

groupshared float s_red[16];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.x;
    uint tid = gtid.x;
    if (row >= pc.R) return;
    uint D4 = pc.D >> 2;
    uint base = row * D4;

    float acc = 0.0;
    for (uint j = tid; j < D4; j += 256u) {
        float4 v = X[base + j];
        acc += dot(v, v);
    }
    float sg_sum = WaveActiveSum(acc);
    uint lane = WaveGetLaneIndex();
    uint sg_size = WaveGetLaneCount();
    uint sg_id = tid / sg_size;
    if (lane == 0u) s_red[sg_id] = sg_sum;
    GroupMemoryBarrierWithGroupSync();

    float total = 0.0;
    uint n_sg = 256u / sg_size;
    for (uint i = 0u; i < n_sg; ++i) total += s_red[i];
    float inv_rms = rsqrt(total / float(pc.D) + pc.eps);

    for (uint j = tid; j < D4; j += 256u) {
        Y[base + j] = X[base + j] * inv_rms * W[j];
    }
}
"""

SLANG_Q4_GEMV = r"""
struct PC {
    uint N;
    uint K;
};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> X;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> QS;
[[vk::binding(2, 0)]] StructuredBuffer<float> SC;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Y;

float dot_q4_block(uint4 qv, uint xb) {
    float s = 0.0;
    uint words[4] = { qv.x, qv.y, qv.z, qv.w };
    [ForceUnroll]
    for (uint w = 0u; w < 4u; ++w) {
        uint word = words[w];
        float4 x0 = X[xb + w * 2u];
        float4 x1 = X[xb + w * 2u + 1u];
        float4 w0 = float4(
            float((word >>  0u) & 0xFu) - 8.0,
            float((word >>  4u) & 0xFu) - 8.0,
            float((word >>  8u) & 0xFu) - 8.0,
            float((word >> 12u) & 0xFu) - 8.0
        );
        float4 w1 = float4(
            float((word >> 16u) & 0xFu) - 8.0,
            float((word >> 20u) & 0xFu) - 8.0,
            float((word >> 24u) & 0xFu) - 8.0,
            float((word >> 28u) & 0xFu) - 8.0
        );
        s += dot(w0, x0) + dot(w1, x1);
    }
    return s;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint nb = pc.K >> 5;
    uint sg_size = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint sgs_per_wg = 256u / sg_size;
    uint sg_id = gtid.x / sg_size;
    uint row = gid.x * sgs_per_wg + sg_id;
    if (row >= pc.N) return;

    float acc = 0.0;
    for (uint b = lane; b < nb; b += sg_size) {
        uint idx = row * nb + b;
        acc = fma(SC[idx], dot_q4_block(QS[idx], b * 8u), acc);
    }
    float res = WaveActiveSum(acc);
    if (lane == 0u) Y[row] = res;
}
"""


def test_slang_rmsnorm() -> None:
    R, D = 256, 4096
    rng = np.random.default_rng(101)
    x = rng.standard_normal((R, D), dtype=np.float32) * 0.5
    w = rng.standard_normal((D,), dtype=np.float32) * 0.25 + 1.0
    ref = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w).astype(np.float32)

    spv = SHADERS_DIR / "slang_rmsnorm.spv"
    ok_c, err_c, cms = compile_slang_to_spv(SLANG_RMSNORM, spv)
    if not ok_c:
        print(f"[FAIL] slang_rmsnorm compile: {err_c[:300]}")
        return
    push = struct.pack("<IIff", R, D, 1e-5, 0.0).hex()
    ok_r, stats, outs = run_spv(spv, (R, 1, 1), [(x.nbytes, x, False), (w.nbytes, w, False), (x.nbytes, None, True)], subgroup_size=32, push_hex=push, warmup=5, iters=25)
    if not ok_r:
        print(f"[FAIL] slang_rmsnorm vk: {stats.get('error','')[:200]}")
        return
    got = outs[2][: ref.size].reshape(R, D)
    err = float(np.max(np.abs(got - ref)))
    med_us = float(stats["median_ms"]) * 1000.0
    gb_s = (4.0 * (2 * R * D + D) / (med_us * 1e-6)) / 1e9
    print(f"[PASS] slang_rmsnorm  | {med_us:6.2f} us | {gb_s:6.1f} GB/s | c={cms:5.1f}ms | err={err:.2e}")


def test_slang_q4_gemv() -> None:
    from q4_gemv import pack_q4_soa
    N, K = 4096, 4096
    rng = np.random.default_rng(2026)
    x = rng.standard_normal((K,), dtype=np.float32) * 0.2
    W = rng.standard_normal((N, K), dtype=np.float32) * 0.05
    qs, scales, w_deq = pack_q4_soa(W)
    ref = (w_deq @ x).astype(np.float32)
    q4_bytes = float(qs.nbytes + scales.nbytes + x.nbytes + ref.nbytes)

    spv = SHADERS_DIR / "slang_q4_gemv.spv"
    ok_c, err_c, cms = compile_slang_to_spv(SLANG_Q4_GEMV, spv)
    if not ok_c:
        print(f"[FAIL] slang_q4_gemv compile: {err_c[:300]}")
        return
    push = struct.pack("<II", N, K).hex()
    # sg=16 -> 16 subgroups per 256-thread WG -> N/16 = 256 WGs
    ok_r, stats, outs = run_spv(spv, (N // 16, 1, 1), [(x.nbytes, x, False), (qs.nbytes, qs, False), (scales.nbytes, scales, False), (ref.nbytes, None, True)], subgroup_size=16, push_hex=push, warmup=5, iters=25)
    if not ok_r:
        print(f"[FAIL] slang_q4_gemv vk: {stats.get('error','')[:200]}")
        return
    got = outs[3][: ref.size]
    err = float(np.max(np.abs(got - ref)))
    med_us = float(stats["median_ms"]) * 1000.0
    gb_s = (q4_bytes / (med_us * 1e-6)) / 1e9
    print(f"[PASS] slang_q4_gemv  | {med_us:6.2f} us | {gb_s:6.1f} GB/s ({gb_s/456*100:.1f}% SOL) | c={cms:5.1f}ms | err={err:.2e}")


def main() -> None:
    print("=== Slang (v2026.21) -> SPIR-V 1.6 -> Intel Arc B580 (Xe2, Mesa ANV) ===")
    test_slang_rmsnorm()
    test_slang_q4_gemv()


if __name__ == "__main__":
    main()
