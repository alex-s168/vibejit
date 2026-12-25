"""
LoopNest -> GLSL 460 Compute Shader Code Generator for Intel Xe2 (Mesa ANV).

Translates a LoopStackKernel + LoopNestSchedule into:
  (glsl_source, dispatch_grid (gx, gy, gz), push_hex)

Supports:
  - Xe2 subgroup reductions (subgroupAdd / subgroupMax) with requiredSubgroupSize 16|32
  - SLM (shared memory) tiling with configurable slm_pad bank-conflict avoidance
  - vec4 vectorized loads/stores
  - 2D register tiling (reg_tile_m x reg_tile_n) for GEMM
  - Online softmax fused causal FlashAttention
  - Optional agent-written custom GLSL overrides (always verified!)
"""
from __future__ import annotations

import math
import struct
from typing import List, Tuple

from ir import LoopNestSchedule, LoopStackKernel


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _unroll_pragma(u: int) -> str:
    return f"[[unroll]] " if u >= 4 else ""


def compile_kernel_to_glsl(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    """Lower a LoopStack kernel + LoopNest schedule to GLSL 460 + dispatch grid + push constants."""
    if sched.custom_glsl:
        if sched.custom_dispatch and len(sched.custom_dispatch) == 3:
            grid = (int(sched.custom_dispatch[0]), int(sched.custom_dispatch[1]), int(sched.custom_dispatch[2]))
        else:
            grid = _default_grid(kernel, sched)
        push = _default_push(kernel)
        return sched.custom_glsl, grid, push

    cat = kernel.category
    if cat == "norm":
        return _gen_rmsnorm(kernel, sched)
    if cat == "fused_norm":
        return _gen_residual_rmsnorm(kernel, sched)
    if cat == "pos_emb":
        return _gen_rope(kernel, sched)
    if cat == "gemm":
        return _gen_gemm(kernel, sched)
    if cat == "gemv":
        return _gen_gemv(kernel, sched)
    if cat == "softmax":
        return _gen_softmax(kernel, sched)
    if cat == "attention":
        return _gen_flash_attention(kernel, sched)
    if cat == "activation":
        return _gen_swiglu(kernel, sched)
    if cat == "gather":
        return _gen_embedding(kernel, sched)
    raise ValueError(f"Unsupported kernel category: {cat}")


def _default_push(kernel: LoopStackKernel) -> str:
    p = kernel.params
    if kernel.category in ("norm", "fused_norm"):
        return struct.pack("<IIff", p["R"], p["D"], 1e-5, 0.0).hex()
    if kernel.category == "pos_emb":
        return struct.pack("<III", p["S"], p["H"], p["D"]).hex()
    if kernel.category in ("gemm", "gemv"):
        return struct.pack("<III", p["M"], p["N"], p["K"]).hex()
    if kernel.category == "softmax":
        return struct.pack("<II", p["R"], p["C"]).hex()
    if kernel.category == "attention":
        return struct.pack("<IIIf", p["H"], p["S"], p["D"], 1.0 / math.sqrt(p["D"])).hex()
    if kernel.category == "activation":
        return struct.pack("<I", p["N"]).hex()
    if kernel.category == "gather":
        return struct.pack("<III", p["V"], p["S"], p["D"]).hex()
    return ""


def _default_grid(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[int, int, int]:
    p = kernel.params
    wgx = sched.workgroup_size[0]
    if kernel.category in ("norm", "fused_norm", "softmax"):
        return (p["R"], 1, 1)
    if kernel.category == "pos_emb":
        total = p["S"] * p["H"] * (p["D"] // 2)
        return (_ceil_div(total, wgx * sched.items_per_thread), 1, 1)
    if kernel.category == "gemm":
        return (_ceil_div(p["N"], sched.tile_n), _ceil_div(p["M"], sched.tile_m), 1)
    if kernel.category == "gemv":
        return (_ceil_div(p["N"], max(1, wgx // max(1, sched.subgroup_size))), 1, 1)
    if kernel.category == "attention":
        return (_ceil_div(p["S"], sched.tile_m), p["H"], 1)
    if kernel.category == "activation":
        total = p["N"] // sched.vec_width
        return (_ceil_div(total, wgx * sched.items_per_thread), 1, 1)
    if kernel.category == "gather":
        return (p["S"], 1, 1)
    return (1, 1, 1)


def _gen_rmsnorm(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    R, D = p["R"], p["D"]
    wg = sched.workgroup_size[0]
    sg = sched.subgroup_size or 32
    max_sgs = _ceil_div(wg, min(sg, 16))
    vec = 4 if (sched.vec_width == 4 and D % 4 == 0) else 1
    slm_pad = sched.slm_pad
    use_sg_red = sched.subgroup_reduce
    unroll = sched.unroll

    if use_sg_red:
        ext = "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
        reduce_block = f"""
    float sg_sum = subgroupAdd(acc);
    if (gl_SubgroupInvocationID == 0) {{
        s_red[gl_SubgroupID] = sg_sum;
    }}
    barrier();
    float total = 0.0;
    uint n_sg = gl_NumSubgroups;
    for (uint i = 0; i < n_sg; ++i) total += s_red[i];
    float inv_rms = inversesqrt(total / float(pc.D) + pc.eps);
"""
        shared_decl = f"shared float s_red[{max_sgs + slm_pad}];"
    else:
        ext = ""
        reduce_block = f"""
    s_red[tid] = acc;
    barrier();
    for (uint s = {wg // 2}; s > 0; s >>= 1) {{
        if (tid < s) s_red[tid] += s_red[tid + s];
        barrier();
    }}
    float inv_rms = inversesqrt(s_red[0] / float(pc.D) + pc.eps);
"""
        shared_decl = f"shared float s_red[{wg + slm_pad}];"

    if vec == 4:
        buf_decl = """
layout(std430, binding = 0) readonly buffer XBuf { vec4 X[]; };
layout(std430, binding = 1) readonly buffer WBuf { vec4 W[]; };
layout(std430, binding = 2) writeonly buffer YBuf { vec4 Y[]; };
"""
        loop_body = f"""
    uint D4 = pc.D >> 2;
    uint base = row * D4;
    float acc = 0.0;
    for (uint j = tid; j < D4; j += {wg}) {{
        vec4 v = X[base + j];
        acc += dot(v, v);
    }}
    {reduce_block}
    for (uint j = tid; j < D4; j += {wg}) {{
        Y[base + j] = X[base + j] * inv_rms * W[j];
    }}
"""
    else:
        buf_decl = """
layout(std430, binding = 0) readonly buffer XBuf { float X[]; };
layout(std430, binding = 1) readonly buffer WBuf { float W[]; };
layout(std430, binding = 2) writeonly buffer YBuf { float Y[]; };
"""
        unr_step = f" // unroll={unroll}"
        loop_body = f"""
    uint base = row * pc.D;
    float acc = 0.0;{unr_step}
    for (uint j = tid; j < pc.D; j += {wg}) {{
        float v = X[base + j];
        acc += v * v;
    }}
    {reduce_block}
    for (uint j = tid; j < pc.D; j += {wg}) {{
        Y[base + j] = X[base + j] * inv_rms * W[j];
    }}
"""

    glsl = f"""#version 460
{ext}layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint R; uint D; float eps; float pad; }} pc;
{buf_decl}
{shared_decl}
void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (row >= pc.R) return;
    {loop_body}
}}
"""
    return glsl, (R, 1, 1), struct.pack("<IIff", R, D, 1e-5, 0.0).hex()


def _gen_residual_rmsnorm(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    R, D = p["R"], p["D"]
    wg = sched.workgroup_size[0]
    sg = sched.subgroup_size or 32
    max_sgs = _ceil_div(wg, min(sg, 16))
    vec = 4 if (sched.vec_width == 4 and D % 4 == 0) else 1
    slm_pad = sched.slm_pad
    use_sg_red = sched.subgroup_reduce

    if use_sg_red:
        ext = "#extension GL_KHR_shader_subgroup_arithmetic : enable\n"
        shared_decl = f"shared float s_red[{max_sgs + slm_pad}];"
        reduce_block = """
    float sg_sum = subgroupAdd(acc);
    if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = sg_sum;
    barrier();
    float total = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) total += s_red[i];
    float inv_rms = inversesqrt(total / float(pc.D) + pc.eps);
"""
    else:
        ext = ""
        shared_decl = f"shared float s_red[{wg + slm_pad}];"
        reduce_block = f"""
    s_red[tid] = acc;
    barrier();
    for (uint s = {wg // 2}; s > 0; s >>= 1) {{
        if (tid < s) s_red[tid] += s_red[tid + s];
        barrier();
    }}
    float inv_rms = inversesqrt(s_red[0] / float(pc.D) + pc.eps);
"""

    if vec == 4:
        glsl = f"""#version 460
{ext}layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint R; uint D; float eps; float pad; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ vec4 X[]; }};
layout(std430, binding = 1) readonly buffer ResBuf {{ vec4 Res[]; }};
layout(std430, binding = 2) readonly buffer WBuf {{ vec4 W[]; }};
layout(std430, binding = 3) writeonly buffer YBuf {{ vec4 Y[]; }};
layout(std430, binding = 4) writeonly buffer OutResBuf {{ vec4 OutRes[]; }};
{shared_decl}
void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (row >= pc.R) return;
    uint D4 = pc.D >> 2;
    uint base = row * D4;
    float acc = 0.0;
    for (uint j = tid; j < D4; j += {wg}) {{
        vec4 v = X[base + j] + Res[base + j];
        OutRes[base + j] = v;
        acc += dot(v, v);
    }}
    {reduce_block}
    for (uint j = tid; j < D4; j += {wg}) {{
        vec4 v = X[base + j] + Res[base + j];
        Y[base + j] = v * inv_rms * W[j];
    }}
}}
"""
    else:
        glsl = f"""#version 460
{ext}layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint R; uint D; float eps; float pad; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ float X[]; }};
layout(std430, binding = 1) readonly buffer ResBuf {{ float Res[]; }};
layout(std430, binding = 2) readonly buffer WBuf {{ float W[]; }};
layout(std430, binding = 3) writeonly buffer YBuf {{ float Y[]; }};
layout(std430, binding = 4) writeonly buffer OutResBuf {{ float OutRes[]; }};
{shared_decl}
void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (row >= pc.R) return;
    uint base = row * pc.D;
    float acc = 0.0;
    for (uint j = tid; j < pc.D; j += {wg}) {{
        float v = X[base + j] + Res[base + j];
        OutRes[base + j] = v;
        acc += v * v;
    }}
    {reduce_block}
    for (uint j = tid; j < pc.D; j += {wg}) {{
        float v = X[base + j] + Res[base + j];
        Y[base + j] = v * inv_rms * W[j];
    }}
}}
"""
    return glsl, (R, 1, 1), struct.pack("<IIff", R, D, 1e-5, 0.0).hex()


def _gen_rope(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    S, H, D = p["S"], p["H"], p["D"]
    half_d = D // 2
    wg = sched.workgroup_size[0]
    ipt = max(1, sched.items_per_thread)
    total = S * H * half_d
    gx = _ceil_div(total, wg * ipt)

    glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint S; uint H; uint D; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ float X[]; }};
layout(std430, binding = 1) readonly buffer CosBuf {{ float C[]; }};
layout(std430, binding = 2) readonly buffer SinBuf {{ float Si[]; }};
layout(std430, binding = 3) writeonly buffer YBuf {{ float Y[]; }};
void main() {{
    uint half_d = pc.D >> 1;
    uint total = pc.S * pc.H * half_d;
    uint base_idx = gl_GlobalInvocationID.x * {ipt};
    for (uint k = 0; k < {ipt}; ++k) {{
        uint idx = base_idx + k;
        if (idx >= total) return;
        uint i = idx % half_d;
        uint tmp = idx / half_d;
        uint h = tmp % pc.H;
        uint s = tmp / pc.H;
        uint freq_idx = s * half_d + i;
        float c = C[freq_idx];
        float sn = Si[freq_idx];
        uint x_base = (s * pc.H + h) * pc.D;
        float x0 = X[x_base + i];
        float x1 = X[x_base + i + half_d];
        Y[x_base + i] = x0 * c - x1 * sn;
        Y[x_base + i + half_d] = x0 * sn + x1 * c;
    }}
}}
"""
    return glsl, (gx, 1, 1), struct.pack("<III", S, H, D).hex()


def _gen_gemm(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    M, N, K = p["M"], p["N"], p["K"]
    TM = sched.tile_m
    TN = sched.tile_n
    TK = sched.tile_k
    RM = max(1, sched.reg_tile_m)
    RN = max(1, sched.reg_tile_n)
    pad = sched.slm_pad

    if not sched.use_slm:
        # Naive global LoopNest schedule (baseline or un-cached comparison)
        wgx = max(1, min(32, TN))
        wgy = max(1, min(32, TM))
        while wgx * wgy > 1024:
            wgy //= 2
        gx = _ceil_div(N, wgx)
        gy = _ceil_div(M, wgy)
        glsl = f"""#version 460
layout(local_size_x = {wgx}, local_size_y = {wgy}, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer ABuf {{ float A[]; }};
layout(std430, binding = 1) readonly buffer BBuf {{ float B[]; }};
layout(std430, binding = 2) writeonly buffer CBuf {{ float C[]; }};
void main() {{
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    if (row >= pc.M || col >= pc.N) return;
    float acc = 0.0;
    uint a_base = row * pc.K;
    for (uint k = 0; k < pc.K; ++k) {{
        acc += A[a_base + k] * B[k * pc.N + col];
    }}
    C[row * pc.N + col] = acc;
}}
"""
        return glsl, (gx, gy, 1), struct.pack("<III", M, N, K).hex()

    # Tiled SLM + 2D register-blocked LoopNest GEMM
    wgx = max(1, TN // RN)
    wgy = max(1, TM // RM)
    if wgx * wgy > 1024:
        # Fallback cleanly if invalid
        wgx, wgy, RM, RN, TM, TN, TK = 16, 16, 1, 1, 16, 16, 16
    num_threads = wgx * wgy
    gx = _ceil_div(N, TN)
    gy = _ceil_div(M, TM)
    unroll_k = f" // unroll={sched.unroll}"

    glsl = f"""#version 460
layout(local_size_x = {wgx}, local_size_y = {wgy}, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer ABuf {{ float A[]; }};
layout(std430, binding = 1) readonly buffer BBuf {{ float B[]; }};
layout(std430, binding = 2) writeonly buffer CBuf {{ float C[]; }};

shared float sA[{TM}][{TK + pad}];
shared float sB[{TK}][{TN + pad}];

void main() {{
    uint tx = gl_LocalInvocationID.x;
    uint ty = gl_LocalInvocationID.y;
    uint tid = ty * {wgx} + tx;
    uint row0 = gl_WorkGroupID.y * {TM};
    uint col0 = gl_WorkGroupID.x * {TN};

    float acc[{RM}][{RN}];
    for (uint i = 0; i < {RM}; ++i)
        for (uint j = 0; j < {RN}; ++j)
            acc[i][j] = 0.0;

    for (uint k0 = 0; k0 < pc.K; k0 += {TK}) {{
        for (uint idx = tid; idx < {TM * TK}; idx += {num_threads}) {{
            uint r = idx / {TK};
            uint c = idx % {TK};
            uint gr = row0 + r;
            uint gc = k0 + c;
            sA[r][c] = (gr < pc.M && gc < pc.K) ? A[gr * pc.K + gc] : 0.0;
        }}
        for (uint idx = tid; idx < {TK * TN}; idx += {num_threads}) {{
            uint r = idx / {TN};
            uint c = idx % {TN};
            uint gr = k0 + r;
            uint gc = col0 + c;
            sB[r][c] = (gr < pc.K && gc < pc.N) ? B[gr * pc.N + gc] : 0.0;
        }}
        barrier();

        for (uint k = 0; k < {TK}; ++k) {{{unroll_k}
            float a_reg[{RM}];
            float b_reg[{RN}];
            for (uint i = 0; i < {RM}; ++i) a_reg[i] = sA[ty * {RM} + i][k];
            for (uint j = 0; j < {RN}; ++j) b_reg[j] = sB[k][tx * {RN} + j];
            for (uint i = 0; i < {RM}; ++i) {{
                for (uint j = 0; j < {RN}; ++j) {{
                    acc[i][j] = fma(a_reg[i], b_reg[j], acc[i][j]);
                }}
            }}
        }}
        barrier();
    }}

    for (uint i = 0; i < {RM}; ++i) {{
        uint gr = row0 + ty * {RM} + i;
        if (gr >= pc.M) continue;
        for (uint j = 0; j < {RN}; ++j) {{
            uint gc = col0 + tx * {RN} + j;
            if (gc < pc.N) C[gr * pc.N + gc] = acc[i][j];
        }}
    }}
}}
"""
    return glsl, (gx, gy, 1), struct.pack("<III", M, N, K).hex()


def _gen_gemv(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    M, N, K = p["M"], p["N"], p["K"]
    wg = sched.workgroup_size[0]
    sg = sched.subgroup_size or 32
    rows_per_wg = max(1, wg // sg)
    gx = _ceil_div(N, rows_per_wg)
    vec = 4 if (sched.vec_width == 4 and N % 4 == 0) else 1
    ipt = max(1, min(4, sched.items_per_thread))

    if vec == 4 and N % 4 == 0:
        # Each subgroup handles 4 output columns cooperatively across K
        cols_per_wg = rows_per_wg * 4
        gx = _ceil_div(N, cols_per_wg)
        glsl = f"""#version 460
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ float X[]; }};
layout(std430, binding = 1) readonly buffer WBuf {{ vec4 W[]; }}; // [K, N/4] row-major
layout(std430, binding = 2) writeonly buffer YBuf {{ vec4 Y[]; }};
void main() {{
    uint N4 = pc.N >> 2;
    uint sg_id = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint col4 = gl_WorkGroupID.x * {rows_per_wg} + sg_id;
    if (col4 >= N4) return;
    vec4 acc = vec4(0.0);
    for (uint k = lane; k < pc.K; k += {sg}) {{
        float xv = X[k];
        acc = fma(vec4(xv), W[k * N4 + col4], acc);
    }}
    vec4 res = subgroupAdd(acc);
    if (lane == 0) Y[col4] = res;
}}
"""
    else:
        glsl = f"""#version 460
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint M; uint N; uint K; }} pc;
layout(std430, binding = 0) readonly buffer XBuf {{ float X[]; }};
layout(std430, binding = 1) readonly buffer WBuf {{ float W[]; }}; // [K, N]
layout(std430, binding = 2) writeonly buffer YBuf {{ float Y[]; }};
void main() {{
    uint col = gl_WorkGroupID.x * {rows_per_wg} + gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    if (col >= pc.N) return;
    float acc = 0.0;
    for (uint k = lane; k < pc.K; k += {sg}) {{
        acc = fma(X[k], W[k * pc.N + col], acc);
    }}
    float res = subgroupAdd(acc);
    if (lane == 0) Y[col] = res;
}}
"""
    return glsl, (gx, 1, 1), struct.pack("<III", M, N, K).hex()


def _gen_softmax(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    R, C = p["R"], p["C"]
    wg = sched.workgroup_size[0]
    sg = sched.subgroup_size or 32
    max_sgs = _ceil_div(wg, min(sg, 16))
    pad = sched.slm_pad
    vec = 4 if (sched.vec_width == 4 and C % 4 == 0) else 1

    if vec == 4:
        bufs = """
layout(std430, binding = 0) readonly buffer XBuf { vec4 X[]; };
layout(std430, binding = 1) writeonly buffer YBuf { vec4 Y[]; };
"""
        body = f"""
    uint C4 = pc.C >> 2;
    uint base = row * C4;
    float lmax = -3.402823466e+38;
    for (uint j = tid; j < C4; j += {wg}) {{
        vec4 v = X[base + j];
        lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
    }}
    float smax = subgroupMax(lmax);
    if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = smax;
    barrier();
    float rmax = -3.402823466e+38;
    for (uint i = 0; i < gl_NumSubgroups; ++i) rmax = max(rmax, s_red[i]);

    float lsum = 0.0;
    for (uint j = tid; j < C4; j += {wg}) {{
        vec4 e = exp(X[base + j] - vec4(rmax));
        lsum += dot(e, vec4(1.0));
    }}
    float ssum = subgroupAdd(lsum);
    if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = ssum;
    barrier();
    float rsum = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) rsum += s_red[i];
    float inv_sum = 1.0 / rsum;

    for (uint j = tid; j < C4; j += {wg}) {{
        Y[base + j] = exp(X[base + j] - vec4(rmax)) * inv_sum;
    }}
"""
    else:
        bufs = """
layout(std430, binding = 0) readonly buffer XBuf { float X[]; };
layout(std430, binding = 1) writeonly buffer YBuf { float Y[]; };
"""
        body = f"""
    uint base = row * pc.C;
    float lmax = -3.402823466e+38;
    for (uint j = tid; j < pc.C; j += {wg}) {{
        lmax = max(lmax, X[base + j]);
    }}
    float smax = subgroupMax(lmax);
    if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = smax;
    barrier();
    float rmax = -3.402823466e+38;
    for (uint i = 0; i < gl_NumSubgroups; ++i) rmax = max(rmax, s_red[i]);

    float lsum = 0.0;
    for (uint j = tid; j < pc.C; j += {wg}) {{
        lsum += exp(X[base + j] - rmax);
    }}
    float ssum = subgroupAdd(lsum);
    if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = ssum;
    barrier();
    float rsum = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; ++i) rsum += s_red[i];
    float inv_sum = 1.0 / rsum;

    for (uint j = tid; j < pc.C; j += {wg}) {{
        Y[base + j] = exp(X[base + j] - rmax) * inv_sum;
    }}
"""
    glsl = f"""#version 460
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint R; uint C; }} pc;
{bufs}
shared float s_red[{max_sgs + pad}];
void main() {{
    uint row = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (row >= pc.R) return;
    {body}
}}
"""
    return glsl, (R, 1, 1), struct.pack("<II", R, C).hex()


def _gen_flash_attention(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    H, S, D = p["H"], p["S"], p["D"]
    wg = max(1, min(256, sched.workgroup_size[0]))
    scale = 1.0 / math.sqrt(D)
    BC = max(8, min(32, sched.tile_n))
    pad = sched.slm_pad

    if not sched.use_slm:
        # One invocation per (head, query_row) online softmax (baseline)
        gx = _ceil_div(S, wg)
        glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint H; uint S; uint D; float scale; }} pc;
layout(std430, binding = 0) readonly buffer QBuf {{ float Q[]; }};
layout(std430, binding = 1) readonly buffer KBuf {{ float K[]; }};
layout(std430, binding = 2) readonly buffer VBuf {{ float V[]; }};
layout(std430, binding = 3) writeonly buffer OBuf {{ float O[]; }};
void main() {{
    uint q_row = gl_GlobalInvocationID.x;
    uint h = gl_WorkGroupID.y;
    if (q_row >= pc.S || h >= pc.H) return;
    uint head_base = h * pc.S * pc.D;
    uint q_base = head_base + q_row * pc.D;

    float o_acc[{D}];
    for (uint d = 0; d < pc.D; ++d) o_acc[d] = 0.0;
    float m = -3.402823466e+38;
    float l = 0.0;

    for (uint k_row = 0; k_row <= q_row; ++k_row) {{
        uint k_base = head_base + k_row * pc.D;
        float dot_val = 0.0;
        for (uint d = 0; d < pc.D; ++d) dot_val = fma(Q[q_base + d], K[k_base + d], dot_val);
        float s = dot_val * pc.scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p_val = exp(s - m_new);
        l = l * alpha + p_val;
        for (uint d = 0; d < pc.D; ++d) {{
            o_acc[d] = o_acc[d] * alpha + p_val * V[k_base + d];
        }}
        m = m_new;
    }}
    float inv_l = 1.0 / l;
    for (uint d = 0; d < pc.D; ++d) O[q_base + d] = o_acc[d] * inv_l;
}}
"""
        return glsl, (gx, H, 1), struct.pack("<IIIf", H, S, D, scale).hex()

    # Tiled SLM FlashAttention: 1 workgroup per (head, query_row), lanes cooperate over D with subgroupAdd!
    glsl = f"""#version 460
#extension GL_KHR_shader_subgroup_arithmetic : enable
layout(local_size_x = {D}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint H; uint S; uint D; float scale; }} pc;
layout(std430, binding = 0) readonly buffer QBuf {{ float Q[]; }};
layout(std430, binding = 1) readonly buffer KBuf {{ float K[]; }};
layout(std430, binding = 2) readonly buffer VBuf {{ float V[]; }};
layout(std430, binding = 3) writeonly buffer OBuf {{ float O[]; }};

shared float sK[{BC}][{D + pad}];
shared float sV[{BC}][{D + pad}];
shared float s_red[16];

void main() {{
    uint d = gl_LocalInvocationID.x;
    uint q_row = gl_WorkGroupID.x;
    uint h = gl_WorkGroupID.y;
    if (q_row >= pc.S || h >= pc.H) return;

    uint head_base = h * pc.S * pc.D;
    uint q_base = head_base + q_row * pc.D;
    float q_val = Q[q_base + d];

    float o_acc = 0.0;
    float m = -3.402823466e+38;
    float l = 0.0;

    for (uint k0 = 0; k0 <= q_row; k0 += {BC}) {{
        uint tile_len = min(uint({BC}), q_row - k0 + 1);
        for (uint r = 0; r < tile_len; ++r) {{
            uint k_idx = head_base + (k0 + r) * pc.D + d;
            sK[r][d] = K[k_idx];
            sV[r][d] = V[k_idx];
        }}
        barrier();
        for (uint r = 0; r < tile_len; ++r) {{
            float prod = q_val * sK[r][d];
            float sg_sum = subgroupAdd(prod);
            if (gl_SubgroupInvocationID == 0) s_red[gl_SubgroupID] = sg_sum;
            barrier();
            float s = 0.0;
            for (uint i = 0; i < gl_NumSubgroups; ++i) s += s_red[i];
            s *= pc.scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new);
            float p_val = exp(s - m_new);
            l = l * alpha + p_val;
            o_acc = o_acc * alpha + p_val * sV[r][d];
            m = m_new;
            barrier();
        }}
    }}
    O[q_base + d] = o_acc / l;
}}
"""
    return glsl, (S, H, 1), struct.pack("<IIIf", H, S, D, scale).hex()


def _gen_swiglu(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    N = p["N"]
    wg = sched.workgroup_size[0]
    vec = 4 if (sched.vec_width == 4 and N % 4 == 0) else 1
    ipt = max(1, sched.items_per_thread)
    total = N // vec
    gx = _ceil_div(total, wg * ipt)

    if vec == 4:
        glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint N; }} pc;
layout(std430, binding = 0) readonly buffer GateBuf {{ vec4 G[]; }};
layout(std430, binding = 1) readonly buffer UpBuf {{ vec4 U[]; }};
layout(std430, binding = 2) writeonly buffer OutBuf {{ vec4 Y[]; }};
void main() {{
    uint N4 = pc.N >> 2;
    uint base = gl_GlobalInvocationID.x * {ipt};
    for (uint k = 0; k < {ipt}; ++k) {{
        uint i = base + k;
        if (i >= N4) return;
        vec4 g = G[i];
        vec4 silu_g = g / (vec4(1.0) + exp(-g));
        Y[i] = silu_g * U[i];
    }}
}}
"""
    else:
        glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint N; }} pc;
layout(std430, binding = 0) readonly buffer GateBuf {{ float G[]; }};
layout(std430, binding = 1) readonly buffer UpBuf {{ float U[]; }};
layout(std430, binding = 2) writeonly buffer OutBuf {{ float Y[]; }};
void main() {{
    uint base = gl_GlobalInvocationID.x * {ipt};
    for (uint k = 0; k < {ipt}; ++k) {{
        uint i = base + k;
        if (i >= pc.N) return;
        float g = G[i];
        float silu_g = g / (1.0 + exp(-g));
        Y[i] = silu_g * U[i];
    }}
}}
"""
    return glsl, (gx, 1, 1), struct.pack("<I", N).hex()


def _gen_embedding(kernel: LoopStackKernel, sched: LoopNestSchedule) -> Tuple[str, Tuple[int, int, int], str]:
    p = kernel.params
    V, S, D = p["V"], p["S"], p["D"]
    wg = sched.workgroup_size[0]
    vec = 4 if (sched.vec_width == 4 and D % 4 == 0) else 1

    if vec == 4:
        glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint V; uint S; uint D; }} pc;
layout(std430, binding = 0) readonly buffer IdxBuf {{ uint Ids[]; }};
layout(std430, binding = 1) readonly buffer EmbBuf {{ vec4 E[]; }};
layout(std430, binding = 2) writeonly buffer OutBuf {{ vec4 Y[]; }};
void main() {{
    uint s = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (s >= pc.S) return;
    uint D4 = pc.D >> 2;
    uint tok = Ids[s] % pc.V;
    uint src = tok * D4;
    uint dst = s * D4;
    for (uint j = tid; j < D4; j += {wg}) {{
        Y[dst + j] = E[src + j];
    }}
}}
"""
    else:
        glsl = f"""#version 460
layout(local_size_x = {wg}, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform PC {{ uint V; uint S; uint D; }} pc;
layout(std430, binding = 0) readonly buffer IdxBuf {{ uint Ids[]; }};
layout(std430, binding = 1) readonly buffer EmbBuf {{ float E[]; }};
layout(std430, binding = 2) writeonly buffer OutBuf {{ float Y[]; }};
void main() {{
    uint s = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationID.x;
    if (s >= pc.S) return;
    uint tok = Ids[s] % pc.V;
    uint src = tok * pc.D;
    uint dst = s * pc.D;
    for (uint j = tid; j < pc.D; j += {wg}) {{
        Y[dst + j] = E[src + j];
    }}
}}
"""
    return glsl, (S, 1, 1), struct.pack("<III", V, S, D).hex()


def candidate_schedules(kernel: LoopStackKernel) -> List[LoopNestSchedule]:
    """Generate automated LoopNest exploration candidates tailored to Intel Xe2 ANV."""
    cat = kernel.category
    cands: List[LoopNestSchedule] = []
    if cat in ("norm", "fused_norm"):
        for wg in (128, 256, 512):
            for sg in (16, 32):
                for vec in (1, 4):
                    cands.append(LoopNestSchedule(
                        workgroup_size=[wg, 1, 1], subgroup_size=sg,
                        vec_width=vec, subgroup_reduce=True, slm_pad=0,
                        rationale=f"auto wg={wg} sg={sg} vec={vec} sg_red=1",
                    ))
        cands.append(LoopNestSchedule(
            workgroup_size=[256, 1, 1], subgroup_size=32,
            vec_width=1, subgroup_reduce=False, slm_pad=1,
            rationale="auto tree-reduce baseline",
        ))
    elif cat == "gemm":
        # Naive baseline
        cands.append(LoopNestSchedule(
            workgroup_size=[16, 16, 1], subgroup_size=32,
            tile_m=16, tile_n=16, tile_k=16, reg_tile_m=1, reg_tile_n=1,
            use_slm=False, rationale="auto naive global baseline",
        ))
        # Tiled SLM + register blocking sweeps
        for (tm, tn, tk, rm, rn, pad, sg) in [
            (16, 16, 16, 1, 1, 0, 32),
            (32, 32, 16, 2, 2, 1, 32),
            (32, 32, 32, 2, 2, 1, 32),
            (64, 64, 16, 4, 4, 1, 32),
            (64, 64, 16, 4, 4, 4, 16),
            (64, 32, 16, 4, 2, 1, 16),
            (32, 64, 16, 2, 4, 1, 32),
        ]:
            cands.append(LoopNestSchedule(
                workgroup_size=[tn // rn, tm // rm, 1], subgroup_size=sg,
                tile_m=tm, tile_n=tn, tile_k=tk, reg_tile_m=rm, reg_tile_n=rn,
                use_slm=True, slm_pad=pad, unroll=4,
                rationale=f"auto slm {tm}x{tn}x{tk} reg={rm}x{rn} pad={pad} sg={sg}",
            ))
    elif cat == "gemv":
        for wg in (128, 256, 512):
            for sg in (16, 32):
                for vec in (1, 4):
                    cands.append(LoopNestSchedule(
                        workgroup_size=[wg, 1, 1], subgroup_size=sg,
                        vec_width=vec, subgroup_reduce=True,
                        rationale=f"auto gemv wg={wg} sg={sg} vec={vec}",
                    ))
    elif cat == "softmax":
        for wg in (128, 256, 512):
            for sg in (16, 32):
                for vec in (1, 4):
                    cands.append(LoopNestSchedule(
                        workgroup_size=[wg, 1, 1], subgroup_size=sg,
                        vec_width=vec, subgroup_reduce=True,
                        rationale=f"auto softmax wg={wg} sg={sg} vec={vec}",
                    ))
    elif cat == "attention":
        cands.append(LoopNestSchedule(
            workgroup_size=[64, 1, 1], subgroup_size=32,
            tile_m=1, tile_n=16, use_slm=False,
            rationale="auto naive 1-thread-per-row baseline",
        ))
        for bc in (8, 16, 32):
            for sg in (16, 32):
                for pad in (0, 1):
                    cands.append(LoopNestSchedule(
                        workgroup_size=[kernel.params["D"], 1, 1], subgroup_size=sg,
                        tile_m=1, tile_n=bc, use_slm=True, slm_pad=pad,
                        subgroup_reduce=True,
                        rationale=f"auto flash_attn slm BC={bc} sg={sg} pad={pad}",
                    ))
    elif cat in ("activation", "pos_emb"):
        for wg in (128, 256, 512):
            for sg in (16, 32):
                for vec in ((1, 4) if cat == "activation" else (1,)):
                    for ipt in (1, 2, 4):
                        cands.append(LoopNestSchedule(
                            workgroup_size=[wg, 1, 1], subgroup_size=sg,
                            vec_width=vec, items_per_thread=ipt,
                            rationale=f"auto wg={wg} sg={sg} vec={vec} ipt={ipt}",
                        ))
    elif cat == "gather":
        for wg in (128, 256, 512):
            for sg in (16, 32):
                for vec in (1, 4):
                    cands.append(LoopNestSchedule(
                        workgroup_size=[wg, 1, 1], subgroup_size=sg,
                        vec_width=vec,
                        rationale=f"auto gather wg={wg} sg={sg} vec={vec}",
                    ))
    return cands
