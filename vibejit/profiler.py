"""
Profile-First Pareto Triage Engine for vibejit.

Kills the 1700s cold-start ETA by separating profiling from tuning:
  - Phase 1 (`PROFILING`, Step 0): runs fast default lowering, recording real GPU timestamp
    totals per UNIQUE kernel (`total_us = calls * avg_us`) with ZERO tuning or LLM stalls.
  - Step boundary (`mark_step_end()`): ranks all unique kernels by share of total GPU time
    (Amdahl's Law) and selects ONLY the Hot Set (default: top <= 12 unique kernels covering
    >= 90% of GPU time, ignoring anything < 1% share or < 50 us).
  - Phase 2 (`TUNING`, Step 1): tunes ONLY the Hot Set kernels right on their live GPU buffers
    and hot-swaps winners across all live instances; all cold kernels run unblocked.
  - Phase 3 (`RUNNING`, Step 2+): pure batched async execution with zero overhead.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class KernelProfile:
    prog_key: str
    name: str
    motif: str = "generic"
    calls: int = 0
    total_us: float = 0.0
    min_us: float = float("inf")
    max_us: float = 0.0
    gws: Tuple[int, int, int] = (1, 1, 1)
    nbufs: int = 0

    @property
    def avg_us(self) -> float:
        return self.total_us / max(1, self.calls)


class SessionProfiler:
    """Tracks per-unique-kernel GPU timings and computes the Pareto Hot Set."""

    PHASE_PROFILING = "profiling"
    PHASE_TUNING = "tuning"
    PHASE_RUNNING = "running"

    def __init__(self) -> None:
        self.phase: str = self.PHASE_PROFILING
        self.profiles: Dict[str, KernelProfile] = {}
        self.hot_set: Set[str] = set()
        self.hot_order: List[str] = []
        self.tuned_keys: Set[str] = set()
        self.total_dispatches: int = 0
        self.total_gpu_us: float = 0.0
        self._step_dispatches: int = 0
        self._step_unique: Set[str] = set()
        self._profile_steps_done: int = 0

    def reset(self) -> None:
        self.__init__()

    @property
    def target_profile_steps(self) -> int:
        return max(1, int(os.environ.get("VIBEJIT_PROFILE_STEPS", "2")))

    def is_profiling(self) -> bool:
        return self.phase == self.PHASE_PROFILING

    def should_tune_now(self, prog_key: str) -> bool:
        return self.phase == self.PHASE_TUNING and prog_key in self.hot_set and prog_key not in self.tuned_keys

    def mark_tuned(self, prog_key: str) -> None:
        self.tuned_keys.add(prog_key)
        if self.phase == self.PHASE_TUNING and self.hot_set.issubset(self.tuned_keys):
            self.phase = self.PHASE_RUNNING

    def record(
        self,
        prog_key: str,
        name: str,
        time_us: float,
        gws: Tuple[int, int, int],
        nbufs: int,
        motif: str = "generic",
    ) -> None:
        if time_us <= 0:
            return
        self.total_dispatches += 1
        self._step_dispatches += 1
        self._step_unique.add(prog_key)
        self.total_gpu_us += time_us

        p = self.profiles.get(prog_key)
        if p is None:
            p = KernelProfile(prog_key=prog_key, name=name, motif=motif, gws=gws, nbufs=nbufs)
            self.profiles[prog_key] = p
        p.calls += 1
        p.total_us += time_us
        if time_us < p.min_us:
            p.min_us = time_us
        if time_us > p.max_us:
            p.max_us = time_us

    def maybe_finish_profile_step(self, force: bool = False) -> bool:
        """
        Called at synchronization / copyout boundaries (e.g., `loss.item()`).
        Returns True when transitioning from PROFILING -> TUNING with a finalized Hot Set.
        """
        if self.phase != self.PHASE_PROFILING:
            return False

        min_unique = int(os.environ.get("VIBEJIT_PROFILE_MIN_KERNELS", "12"))
        min_gpu_us = float(os.environ.get("VIBEJIT_PROFILE_MIN_US", "5000.0"))
        if not force and len(self._step_unique) < min_unique and self.total_gpu_us < min_gpu_us:
            return False

        self._profile_steps_done += 1
        self._step_dispatches = 0
        self._step_unique.clear()

        if not force and self._profile_steps_done < self.target_profile_steps:
            # Discard cold Step-0 init/first-run timings so Step 1 captures the pure steady-state graph!
            self.profiles.clear()
            self.total_dispatches = 0
            self.total_gpu_us = 0.0
            return False

        return self.finalize_hot_set()

    def finalize_hot_set(self) -> bool:
        """Rank all unique kernels by `total_us = calls * avg_us` and pick the Top-K Pareto Hot Set."""
        if not self.profiles:
            return False

        top_k = int(os.environ.get("VIBEJIT_TOP_K", "28"))
        cover_pct = float(os.environ.get("VIBEJIT_COVER_PCT", "96.0"))
        min_share_pct = float(os.environ.get("VIBEJIT_MIN_SHARE_PCT", "0.25"))
        min_us = float(os.environ.get("VIBEJIT_MIN_US", "40.0"))

        ranked = sorted(self.profiles.values(), key=lambda p: p.total_us, reverse=True)
        tot = max(self.total_gpu_us, 1e-6)

        selected: List[KernelProfile] = []
        cum_us = 0.0
        for p in ranked:
            if len(selected) >= top_k:
                break
            share = 100.0 * p.total_us / tot
            if p.avg_us < min_us and len(selected) > 0:
                continue
            if share < min_share_pct and len(selected) > 0:
                break
            selected.append(p)
            cum_us += p.total_us
            if (100.0 * cum_us / tot) >= cover_pct:
                break

        self.hot_order = [p.prog_key for p in selected]
        self.hot_set = set(self.hot_order)
        if not self.hot_set or self.hot_set.issubset(self.tuned_keys):
            self.phase = self.PHASE_RUNNING
        else:
            self.phase = self.PHASE_TUNING

        if os.environ.get("VIBEJIT_TUI", "1") != "0":
            cov = 100.0 * cum_us / tot
            sys.stderr.write(
                f"[VIBEJIT] profile | {self.total_dispatches} dispatches ({len(self.profiles)} unique) "
                f"= {tot/1000.0:.1f}ms -> tuning top {len(selected)} hot kernels ({cov:.1f}% GPU time)\n"
            )
            sys.stderr.flush()
        return True

    def hot_rank(self, prog_key: str) -> Tuple[int, int]:
        """Return (1-based rank, total_hot) for TUI display."""
        try:
            return self.hot_order.index(prog_key) + 1, len(self.hot_order)
        except ValueError:
            return 0, len(self.hot_order)

    def share_pct(self, prog_key: str) -> float:
        p = self.profiles.get(prog_key)
        if not p or self.total_gpu_us <= 0:
            return 0.0
        return 100.0 * p.total_us / self.total_gpu_us

    def summary_rows(self, limit: int = 20) -> List[Dict[str, object]]:
        ranked = sorted(self.profiles.values(), key=lambda p: p.total_us, reverse=True)
        tot = max(self.total_gpu_us, 1e-6)
        out = []
        for p in ranked[:limit]:
            out.append({
                "prog_key": p.prog_key,
                "name": p.name,
                "motif": p.motif,
                "calls": p.calls,
                "avg_us": round(p.avg_us, 2),
                "total_ms": round(p.total_us / 1000.0, 3),
                "share_pct": round(100.0 * p.total_us / tot, 2),
                "hot": p.prog_key in self.hot_set,
            })
        return out


GLOBAL_PROFILER = SessionProfiler()
