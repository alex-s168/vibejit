"""
Full Llama-3 Kernel Suite expressed in LoopStack IR with deterministic FP32
NumPy reference implementations and buffer specs for Vulkan execution.

Shapes reflect real Llama-3-8B architecture (D_model=4096, D_head=128, etc.)
tuned so every kernel runs cleanly and rapidly on Intel Arc B580 (Xe2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ir import LoopNestSchedule, LoopStackKernel, TensorNode


@dataclass
class KernelTestCase:
    kernel: LoopStackKernel
    inputs: List[np.ndarray]          # Arrays passed to vk_runner (order = bindings)
    output_indices: List[int]         # Indices in buffers list that are outputs
    buffer_sizes: List[int]           # Total byte size of each binding
    ref_fn: Callable[[List[np.ndarray]], List[np.ndarray]]


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def make_rmsnorm(R: int = 256, D: int = 4096) -> KernelTestCase:
    rng = _rng(101)
    x = rng.standard_normal((R, D), dtype=np.float32) * 0.5
    w = rng.standard_normal((D,), dtype=np.float32) * 0.25 + 1.0
    eps = 1e-5

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        xi, wi = ins[0], ins[1]
        rms = np.sqrt(np.mean(xi * xi, axis=-1, keepdims=True) + eps)
        return [(xi / rms * wi).astype(np.float32)]

    k = LoopStackKernel(
        name="rmsnorm",
        category="norm",
        description="Llama-3 RMSNorm y = (x / sqrt(mean(x^2) + eps)) * w",
        params={"R": R, "D": D},
        flops=R * D * 4.0,
        bytes_moved=4.0 * (2 * R * D + D),
        nodes=[
            TensorNode("x", "INPUT", axes=["r", "d"], shape=[R, D]),
            TensorNode("w", "INPUT", axes=["d"], shape=[D]),
            TensorNode("sq", "MUL", inputs=["x", "x"], axes=["r", "d"], shape=[R, D]),
            TensorNode("sum_sq", "SUM", inputs=["sq"], axes=["r"], shape=[R], reduce_axes=["d"]),
            TensorNode("inv_rms", "RSQRT", inputs=["sum_sq"], axes=["r"], shape=[R], attrs={"div": D, "eps": eps}),
            TensorNode("normed", "MUL", inputs=["x", "inv_rms"], axes=["r", "d"], shape=[R, D]),
            TensorNode("y", "MUL", inputs=["normed", "w"], axes=["r", "d"], shape=[R, D]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1, subgroup_reduce=False),
        atol=2e-4, rtol=2e-4,
    )
    return KernelTestCase(k, [x, w], [2], [x.nbytes, w.nbytes, x.nbytes], ref)


def make_residual_rmsnorm(R: int = 256, D: int = 4096) -> KernelTestCase:
    rng = _rng(102)
    x = rng.standard_normal((R, D), dtype=np.float32) * 0.5
    res = rng.standard_normal((R, D), dtype=np.float32) * 0.5
    w = rng.standard_normal((D,), dtype=np.float32) * 0.25 + 1.0
    eps = 1e-5

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        xi, ri, wi = ins[0], ins[1], ins[2]
        out_res = (xi + ri).astype(np.float32)
        rms = np.sqrt(np.mean(out_res * out_res, axis=-1, keepdims=True) + eps)
        return [(out_res / rms * wi).astype(np.float32), out_res]

    k = LoopStackKernel(
        name="residual_rmsnorm",
        category="fused_norm",
        description="Llama-3 Fused Residual Add + RMSNorm",
        params={"R": R, "D": D},
        flops=R * D * 5.0,
        bytes_moved=4.0 * (4 * R * D + D),
        nodes=[
            TensorNode("x", "INPUT", axes=["r", "d"], shape=[R, D]),
            TensorNode("res", "INPUT", axes=["r", "d"], shape=[R, D]),
            TensorNode("w", "INPUT", axes=["d"], shape=[D]),
            TensorNode("out_res", "ADD", inputs=["x", "res"], axes=["r", "d"], shape=[R, D]),
            TensorNode("sq", "MUL", inputs=["out_res", "out_res"], axes=["r", "d"], shape=[R, D]),
            TensorNode("sum_sq", "SUM", inputs=["sq"], axes=["r"], shape=[R], reduce_axes=["d"]),
            TensorNode("inv_rms", "RSQRT", inputs=["sum_sq"], axes=["r"], shape=[R], attrs={"div": D, "eps": eps}),
            TensorNode("y", "MUL", inputs=["out_res", "inv_rms", "w"], axes=["r", "d"], shape=[R, D]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1, subgroup_reduce=False),
        atol=2e-4, rtol=2e-4,
    )
    return KernelTestCase(k, [x, res, w], [3, 4], [x.nbytes, res.nbytes, w.nbytes, x.nbytes, x.nbytes], ref)


def make_rope(S: int = 256, H: int = 32, D: int = 128) -> KernelTestCase:
    rng = _rng(103)
    x = rng.standard_normal((S, H, D), dtype=np.float32) * 0.5
    half_d = D // 2
    pos = np.arange(S, dtype=np.float32)[:, None]
    inv_freq = 1.0 / (500000.0 ** (np.arange(0, D, 2, dtype=np.float32) / D))[None, :]
    angles = pos * inv_freq
    cos_t = np.cos(angles).astype(np.float32)
    sin_t = np.sin(angles).astype(np.float32)

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        xi, ci, si = ins[0], ins[1], ins[2]
        x0 = xi[..., :half_d]
        x1 = xi[..., half_d:]
        c = ci[:, None, :]
        sn = si[:, None, :]
        y0 = x0 * c - x1 * sn
        y1 = x0 * sn + x1 * c
        return [np.concatenate([y0, y1], axis=-1).astype(np.float32)]

    k = LoopStackKernel(
        name="rope",
        category="pos_emb",
        description="Llama-3 Rotary Positional Embedding (theta=500k)",
        params={"S": S, "H": H, "D": D},
        flops=S * H * D * 3.0,
        bytes_moved=4.0 * (2 * S * H * D + 2 * S * half_d),
        nodes=[
            TensorNode("x", "INPUT", axes=["s", "h", "d"], shape=[S, H, D]),
            TensorNode("cos", "INPUT", axes=["s", "d2"], shape=[S, half_d]),
            TensorNode("sin", "INPUT", axes=["s", "d2"], shape=[S, half_d]),
            TensorNode("y", "ROPE_ROTATE", inputs=["x", "cos", "sin"], axes=["s", "h", "d"], shape=[S, H, D]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, items_per_thread=1),
        atol=1e-4, rtol=1e-4,
    )
    return KernelTestCase(k, [x, cos_t, sin_t], [3], [x.nbytes, cos_t.nbytes, sin_t.nbytes, x.nbytes], ref)


def make_gemm_prefill(M: int = 256, N: int = 1024, K: int = 1024) -> KernelTestCase:
    rng = _rng(104)
    A = rng.standard_normal((M, K), dtype=np.float32) * 0.1
    B = rng.standard_normal((K, N), dtype=np.float32) * 0.1

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        return [(ins[0] @ ins[1]).astype(np.float32)]

    k = LoopStackKernel(
        name="gemm_prefill",
        category="gemm",
        description="Llama-3 Prefill Linear Projection GEMM C = A @ B",
        params={"M": M, "N": N, "K": K},
        flops=2.0 * M * N * K,
        bytes_moved=4.0 * (M * K + K * N + M * N),
        nodes=[
            TensorNode("A", "INPUT", axes=["m", "k"], shape=[M, K]),
            TensorNode("B", "INPUT", axes=["k", "n"], shape=[K, N]),
            TensorNode("C", "MATMUL", inputs=["A", "B"], axes=["m", "n"], shape=[M, N], reduce_axes=["k"]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[16, 16, 1], subgroup_size=32, tile_m=16, tile_n=16, tile_k=16, use_slm=False),
        atol=2e-3, rtol=2e-3,
    )
    c_bytes = M * N * 4
    return KernelTestCase(k, [A, B], [2], [A.nbytes, B.nbytes, c_bytes], ref)


def make_gemv_decode(N: int = 4096, K: int = 4096) -> KernelTestCase:
    rng = _rng(105)
    x = rng.standard_normal((1, K), dtype=np.float32) * 0.1
    W = rng.standard_normal((K, N), dtype=np.float32) * 0.1

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        return [(ins[0] @ ins[1]).astype(np.float32)]

    k = LoopStackKernel(
        name="gemv_decode",
        category="gemv",
        description="Llama-3 Decode Linear Projection GEMV y = x @ W (1x4096 @ 4096x4096)",
        params={"M": 1, "N": N, "K": K},
        flops=2.0 * N * K,
        bytes_moved=4.0 * (K + K * N + N),
        nodes=[
            TensorNode("x", "INPUT", axes=["k"], shape=[K]),
            TensorNode("W", "INPUT", axes=["k", "n"], shape=[K, N]),
            TensorNode("y", "MATMUL", inputs=["x", "W"], axes=["n"], shape=[N], reduce_axes=["k"]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1, subgroup_reduce=True),
        atol=2e-3, rtol=2e-3,
    )
    return KernelTestCase(k, [x, W], [2], [x.nbytes, W.nbytes, N * 4], ref)


def make_softmax(R: int = 256, C: int = 2048) -> KernelTestCase:
    rng = _rng(106)
    x = rng.standard_normal((R, C), dtype=np.float32) * 1.5

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        xi = ins[0]
        m = np.max(xi, axis=-1, keepdims=True)
        e = np.exp(xi - m)
        return [(e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)]

    k = LoopStackKernel(
        name="softmax",
        category="softmax",
        description="Llama-3 Row-wise Numerically Stable Softmax",
        params={"R": R, "C": C},
        flops=R * C * 5.0,
        bytes_moved=4.0 * (2 * R * C),
        nodes=[
            TensorNode("x", "INPUT", axes=["r", "c"], shape=[R, C]),
            TensorNode("m", "MAX", inputs=["x"], axes=["r"], shape=[R], reduce_axes=["c"]),
            TensorNode("e", "EXP", inputs=["x", "m"], axes=["r", "c"], shape=[R, C]),
            TensorNode("s", "SUM", inputs=["e"], axes=["r"], shape=[R], reduce_axes=["c"]),
            TensorNode("y", "DIV", inputs=["e", "s"], axes=["r", "c"], shape=[R, C]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1, subgroup_reduce=True),
        atol=1e-4, rtol=1e-4,
    )
    return KernelTestCase(k, [x], [1], [x.nbytes, x.nbytes], ref)


def make_flash_attention(H: int = 16, S: int = 128, D: int = 128) -> KernelTestCase:
    rng = _rng(107)
    Q = rng.standard_normal((H, S, D), dtype=np.float32) * 0.2
    K = rng.standard_normal((H, S, D), dtype=np.float32) * 0.2
    V = rng.standard_normal((H, S, D), dtype=np.float32) * 0.2
    scale = float(1.0 / np.sqrt(D))

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        qi, ki, vi = ins[0], ins[1], ins[2]
        mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
        scores = np.matmul(qi, np.swapaxes(ki, -1, -2)) * scale + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        return [np.matmul(probs, vi).astype(np.float32)]

    # Causal attention FLOPs ~ 2 * H * S * S * D (half full S^2 for QK^T + half for PV = 2*H*S^2*D)
    k = LoopStackKernel(
        name="flash_attention",
        category="attention",
        description="Llama-3 Fused Causal FlashAttention (Online Softmax, D_head=128)",
        params={"H": H, "S": S, "D": D},
        flops=2.0 * H * S * S * D,
        bytes_moved=4.0 * (4 * H * S * D),
        nodes=[
            TensorNode("Q", "INPUT", axes=["h", "sq", "d"], shape=[H, S, D]),
            TensorNode("K", "INPUT", axes=["h", "sk", "d"], shape=[H, S, D]),
            TensorNode("V", "INPUT", axes=["h", "sk", "d"], shape=[H, S, D]),
            TensorNode("scores", "MATMUL", inputs=["Q", "K"], axes=["h", "sq", "sk"], shape=[H, S, S], reduce_axes=["d"], attrs={"scale": scale, "causal": True}),
            TensorNode("probs", "SOFTMAX", inputs=["scores"], axes=["h", "sq", "sk"], shape=[H, S, S]),
            TensorNode("O", "MATMUL", inputs=["probs", "V"], axes=["h", "sq", "d"], shape=[H, S, D], reduce_axes=["sk"]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[64, 1, 1], subgroup_size=32, tile_m=1, tile_n=16, use_slm=False),
        atol=5e-4, rtol=5e-4,
    )
    return KernelTestCase(k, [Q, K, V], [3], [Q.nbytes, K.nbytes, V.nbytes, Q.nbytes], ref)


def make_swiglu(N: int = 256 * 4096) -> KernelTestCase:
    rng = _rng(108)
    gate = rng.standard_normal((N,), dtype=np.float32) * 1.0
    up = rng.standard_normal((N,), dtype=np.float32) * 0.5

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        g, u = ins[0], ins[1]
        silu_g = g / (1.0 + np.exp(-g))
        return [(silu_g * u).astype(np.float32)]

    k = LoopStackKernel(
        name="swiglu",
        category="activation",
        description="Llama-3 Fused SwiGLU MLP Activation silu(gate) * up",
        params={"N": N},
        flops=N * 5.0,
        bytes_moved=4.0 * (3 * N),
        nodes=[
            TensorNode("gate", "INPUT", axes=["n"], shape=[N]),
            TensorNode("up", "INPUT", axes=["n"], shape=[N]),
            TensorNode("sg", "SILU", inputs=["gate"], axes=["n"], shape=[N]),
            TensorNode("y", "MUL", inputs=["sg", "up"], axes=["n"], shape=[N]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1, items_per_thread=1),
        atol=1e-4, rtol=1e-4,
    )
    return KernelTestCase(k, [gate, up], [2], [gate.nbytes, up.nbytes, gate.nbytes], ref)


def make_embedding_lookup(V: int = 4096, S: int = 512, D: int = 4096) -> KernelTestCase:
    rng = _rng(109)
    ids = rng.integers(0, V, size=(S,), dtype=np.uint32)
    table = rng.standard_normal((V, D), dtype=np.float32) * 0.1

    def ref(ins: List[np.ndarray]) -> List[np.ndarray]:
        idx, emb = ins[0], ins[1]
        return [emb[idx % V].astype(np.float32)]

    k = LoopStackKernel(
        name="embedding_lookup",
        category="gather",
        description="Llama-3 Token Embedding Gather",
        params={"V": V, "S": S, "D": D},
        flops=float(S * D),
        bytes_moved=4.0 * (S + 2 * S * D),
        nodes=[
            TensorNode("ids", "INPUT", axes=["s"], shape=[S]),
            TensorNode("table", "INPUT", axes=["v", "d"], shape=[V, D]),
            TensorNode("y", "EMBED", inputs=["ids", "table"], axes=["s", "d"], shape=[S, D]),
        ],
        default_schedule=LoopNestSchedule(workgroup_size=[256, 1, 1], subgroup_size=32, vec_width=1),
        atol=1e-6, rtol=1e-6,
    )
    return KernelTestCase(k, [ids, table], [2], [ids.nbytes, table.nbytes, S * D * 4], ref)


def build_llama3_suite(names: Optional[List[str]] = None) -> Dict[str, KernelTestCase]:
    builders = {
        "rmsnorm": make_rmsnorm,
        "residual_rmsnorm": make_residual_rmsnorm,
        "rope": make_rope,
        "gemm_prefill": make_gemm_prefill,
        "gemv_decode": make_gemv_decode,
        "softmax": make_softmax,
        "flash_attention": make_flash_attention,
        "swiglu": make_swiglu,
        "embedding_lookup": make_embedding_lookup,
    }
    if not names or names == ["all"]:
        return {k: fn() for k, fn in builders.items()}
    return {k: builders[k]() for k in names if k in builders}
