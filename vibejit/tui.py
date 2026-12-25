"""
Live stderr TUI for VIBEJIT-CL kernel optimization:
  - Progress estimate bar with live ETA
  - Unicode kernel speed graph (latency us, lower = faster)
  - Cost-used this run & cumulative budget counter ($ / $3.00)
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

_BLOCKS = "▁▂▃▄▅▆▇█"
_BAR_FILL = "█"
_BAR_EMPTY = "░"
_PERSIST_ACTIVE = False
_ATEXIT_REGISTERED = False
_SESSION_START: Optional[float] = None
_SESSION_KERNELS_DONE = 0
_SESSION_KERNELS_EST = 1
_SESSION_OPT_TIME = 0.0


def set_session_total(n: int) -> None:
    """Update exact total kernel count discovered from tinygrad's scheduler."""
    global _SESSION_KERNELS_EST
    if n > _SESSION_KERNELS_EST:
        _SESSION_KERNELS_EST = n


def _ensure_atexit_newline() -> None:
    global _ATEXIT_REGISTERED
    if _ATEXIT_REGISTERED:
        return
    _ATEXIT_REGISTERED = True

    def _cleanup() -> None:
        if _PERSIST_ACTIVE and sys.stderr.isatty():
            sys.stderr.write("\n")
            sys.stderr.flush()

    atexit.register(_cleanup)


def _clamp_line(line: str) -> str:
    """Prevent terminal line-wrapping so persistent stderr updates stay on ONE line."""
    try:
        cols = shutil.get_terminal_size((120, 24)).columns
    except Exception:
        cols = 120
    max_w = max(40, cols - 1)
    if len(line) > max_w:
        return line[: max_w - 1] + "…"
    return line


def _fmt_bar(done: int, total: int, width: int = 18) -> str:
    frac = max(0.0, min(1.0, done / max(total, 1)))
    filled = int(round(frac * width))
    return _BAR_FILL * filled + _BAR_EMPTY * (width - filled)


def _sparkline(times_us: List[float]) -> str:
    """Render latency sparkline (inverted: taller bar = FASTER throughput!)."""
    if not times_us:
        return ""
    speeds = [1.0 / max(t, 1e-9) for t in times_us]
    lo, hi = min(speeds), max(speeds)
    span = hi - lo
    if span < 1e-12:
        return _BLOCKS[4] * len(speeds)
    out = []
    for s in speeds:
        idx = int(round(((s - lo) / span) * (len(_BLOCKS) - 1)))
        out.append(_BLOCKS[max(0, min(len(_BLOCKS) - 1, idx))])
    return "".join(out)


class VibeJitTUI:
    """Prints a compact live optimization dashboard to stderr (never pollutes stdout)."""

    def __init__(self, kernel_name: str, total_steps: int, budget_limit_usd: float = 3.00, enabled: bool = True) -> None:
        global _SESSION_START, _SESSION_KERNELS_EST
        if _SESSION_START is None:
            _SESSION_START = time.perf_counter()
        self.kernel_name = kernel_name
        self.total_steps = max(1, total_steps)
        self.budget_limit_usd = budget_limit_usd
        self.enabled = enabled
        self.t_start = time.perf_counter()
        self.is_tty = bool(sys.stderr.isatty())
        self.times_us: List[float] = []
        self.labels: List[str] = []
        self.base_us: Optional[float] = None
        self.best_us: Optional[float] = None
        self.best_stage: str = "base"
        self.run_cost_usd: float = 0.0
        self.total_cost_usd: float = 0.0
        self.step = 0
        # Allow explicit total kernel hint via VIBEJIT_TOTAL_KERNELS, else grow dynamically
        hint = int(os.environ.get("VIBEJIT_TOTAL_KERNELS", "0") or "0")
        _SESSION_KERNELS_EST = max(_SESSION_KERNELS_EST, _SESSION_KERNELS_DONE + 1, hint)

    def update(
        self,
        stage: str,
        ok: bool,
        time_us: Optional[float] = None,
        run_cost_usd: Optional[float] = None,
        total_cost_usd: Optional[float] = None,
        note: str = "",
    ) -> None:
        if not self.enabled:
            return
        self.step += 1
        if run_cost_usd is not None:
            self.run_cost_usd += run_cost_usd
        if total_cost_usd is not None:
            self.total_cost_usd = total_cost_usd

        if ok and time_us is not None:
            if self.base_us is None:
                self.base_us = time_us
            if self.best_us is None or time_us < self.best_us:
                self.best_us = time_us
                self.best_stage = stage
            self.times_us.append(time_us)
            self.labels.append(stage)

        elapsed = time.perf_counter() - self.t_start
        avg_per_step = elapsed / max(self.step, 1)
        cur_rem = max(0.0, (self.total_steps - self.step) * avg_per_step)
        # Global rolling ETA across all kernels in session
        avg_k = (_SESSION_OPT_TIME / _SESSION_KERNELS_DONE) if _SESSION_KERNELS_DONE > 0 else max(elapsed, 0.25)
        rem_kernels = max(0, _SESSION_KERNELS_EST - (_SESSION_KERNELS_DONE + 1))
        total_eta_s = cur_rem + rem_kernels * avg_k
        pct = min(100, int(round((self.step / self.total_steps) * 100)))
        bar = _fmt_bar(self.step, self.total_steps, width=16)
        spark = _sparkline(self.times_us)

        sp = (self.base_us / self.best_us) if (self.base_us and self.best_us) else 1.0
        t_str = f"{time_us:6.2f}us" if (ok and time_us is not None) else "  FAIL  "
        best_str = f"{self.best_us:6.2f}us" if self.best_us is not None else "   -   "

        line = (
            f"[VIBEJIT] {self.kernel_name:10s} [{bar}] {self.step:2d}/{self.total_steps:<2d} {pct:3d}% "
            f"k{_SESSION_KERNELS_DONE + 1}/{_SESSION_KERNELS_EST} ETA {total_eta_s:4.1f}s | {stage:8s} {t_str} | best {best_str} ({sp:4.2f}x) "
            f"| {spark:<6s} | ${self.run_cost_usd:.4f} (${self.total_cost_usd:.3f}/${self.budget_limit_usd:.2f})"
        )
        if note:
            line += f" | {note[:36]}"

        if self.is_tty:
            global _PERSIST_ACTIVE
            _ensure_atexit_newline()
            _PERSIST_ACTIVE = True
            sys.stderr.write(f"\r\x1b[2K{_clamp_line(line)}")
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()

    def finish(self, winner: str, speedup: float, cache_hit: bool = False) -> None:
        global _SESSION_KERNELS_DONE, _SESSION_OPT_TIME
        if not cache_hit:
            _SESSION_KERNELS_DONE += 1
            _SESSION_OPT_TIME += time.perf_counter() - self.t_start
        if not self.enabled:
            return
        if cache_hit and os.environ.get("VIBEJIT_VERBOSE", "0") != "1":
            return
        elapsed = time.perf_counter() - self.t_start
        tag = "HIT" if cache_hit else f"DONE {elapsed:.1f}s"
        best_str = f"{self.best_us:.2f}us" if self.best_us is not None else "-"
        spark = _sparkline(self.times_us)
        line = (
            f"[VIBEJIT] {self.kernel_name:12s} {tag} | {winner} ({best_str}, {speedup:.2f}x) "
            f"| spd {spark} | run ${self.run_cost_usd:.5f} (tot ${self.total_cost_usd:.4f}/${self.budget_limit_usd:.2f})"
        )
        if self.is_tty:
            sys.stderr.write(f"\r\x1b[2K{_clamp_line(line)}\n")
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()
