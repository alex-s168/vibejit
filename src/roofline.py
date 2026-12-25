"""
Intel Arc B580 (Battlemage Xe2, BMG G21) Speed-of-Light (SOL) Roofline Model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

# Hardware specifications for Intel Arc B580 (BMG G21, Xe2)
XE2_SPECS: Dict[str, float] = {
    "mem_bw_gbs": 456.0,         # 192-bit GDDR6 @ 19 Gbps = 456 GB/s theoretical peak
    "fp32_tflops": 12.6,         # Practical FP32 vector peak (20 Xe2 cores, ~2.67-2.85 GHz)
    "fp16_xmx_tflops": 116.0,    # XMX FP16/BF16 DPAS peak (~100-116 TFLOPS)
    "slm_bytes": 49152.0,        # 48 KB max compute shared memory per workgroup
    "subgroups": 32.0,           # Default 32, supports 16 or 32 via subgroup_size_control
    "l2_bytes": 18 * 1024 * 1024 # 18 MB L2 cache on B580
}


@dataclass
class PerfMetrics:
    time_ms: float
    min_ms: float
    p95_ms: float
    gflops: float
    gb_s: float
    arithmetic_intensity: float
    bound: str  # "memory" or "compute"
    sol_pct: float
    used_xmx: bool = False

    def summary(self) -> str:
        return (
            f"{self.time_ms*1000:8.2f} us | "
            f"{self.gb_s:6.1f} GB/s | "
            f"{self.gflops:7.1f} GFLOP/s | "
            f"SOL {self.sol_pct:5.1f}% ({self.bound[0].upper()})"
        )


def compute_metrics(
    flops: float,
    bytes_moved: float,
    median_ms: float,
    min_ms: float = 0.0,
    p95_ms: float = 0.0,
    used_xmx: bool = False,
) -> PerfMetrics:
    sec = max(median_ms / 1000.0, 1e-12)
    gflops = (flops / sec) / 1e9
    gb_s = (bytes_moved / sec) / 1e9
    ai = flops / max(bytes_moved, 1.0)

    peak_tflops = XE2_SPECS["fp16_xmx_tflops"] if used_xmx else XE2_SPECS["fp32_tflops"]
    peak_gflops = peak_tflops * 1e3
    peak_gbs = XE2_SPECS["mem_bw_gbs"]

    ridge = peak_gflops / peak_gbs
    if ai < ridge:
        bound = "memory"
        sol_pct = (gb_s / peak_gbs) * 100.0
    else:
        bound = "compute"
        sol_pct = (gflops / peak_gflops) * 100.0

    return PerfMetrics(
        time_ms=median_ms,
        min_ms=min_ms or median_ms,
        p95_ms=p95_ms or median_ms,
        gflops=gflops,
        gb_s=gb_s,
        arithmetic_intensity=ai,
        bound=bound,
        sol_pct=sol_pct,
        used_xmx=used_xmx,
    )
