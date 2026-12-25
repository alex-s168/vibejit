"""
Single-line stderr TUI for vibejit.
Tracks ONLY deduplicated hot kernels (not raw pre-fusion call counts!) so ETAs are accurate.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import time
from typing import List, Optional

_BLOCKS = "▁▂▃▄▅▆▇█"
_BAR_FILL = "█"
_BAR_EMPTY = "░"
_PERSIST_ACTIVE = False
_ATEXIT_REGISTERED = False
_SESSION_START: Optional[float] = None
_SESSION_HOT_DONE = 0
_SESSION_HOT_TOTAL = 1
_SESSION_OPT_TIME = 0.0


def set_session_total(n: int) -> None:
    """Set the number of deduplicated hot kernels slated for tuning in this session."""
    global _SESSION_HOT_TOTAL
    if n > 0:
        _SESSION_HOT_TOTAL = n


def reset_session() -> None:
    global _SESSION_START, _SESSION_HOT_DONE, _SESSION_HOT_TOTAL, _SESSION_OPT_TIME
    _SESSION_START = None
    _SESSION_HOT_DONE = 0
    _SESSION_HOT_TOTAL = 1
    _SESSION_OPT_TIME = 0.0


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
    try:
        cols = shutil.get_terminal_size((120, 24)).columns
    except Exception:
        cols = 120
    max_w = max(48, cols - 1)
    return line[: max_w - 1] + "…" if len(line) > max_w else line


def _fmt_bar(done: int, total: int, width: int = 14) -> str:
    frac = max(0.0, min(1.0, done / max(total, 1)))
    filled = int(round(frac * width))
    return _BAR_FILL * filled + _BAR_EMPTY * (width - filled)


def _sparkline(times_us: List[float]) -> str:
    if not times_us:
        return ""
    speeds = [1.0 / max(t, 1e-9) for t in times_us]
    lo, hi = min(speeds), max(speeds)
    span = hi - lo
    if span < 1e-12:
        return _BLOCKS[4] * len(speeds)
    return "".join(
        _BLOCKS[max(0, min(len(_BLOCKS) - 1, int(round(((s - lo) / span) * (len(_BLOCKS) - 1)))))]
        for s in speeds
    )


class VibeJitTUI:
    """Compact live optimization dashboard on stderr."""

    def __init__(
        self,
        kernel_name: str,
        total_steps: int,
        budget_limit_usd: float = 1.00,
        enabled: bool = True,
        hot_rank: int = 0,
        hot_total: int = 0,
        share_pct: float = 0.0,
    ) -> None:
        global _SESSION_START, _SESSION_HOT_TOTAL
        if _SESSION_START is None:
            _SESSION_START = time.perf_counter()
        if hot_total > 0:
            _SESSION_HOT_TOTAL = hot_total
        self.kernel_name = kernel_name[:16]
        self.total_steps = max(1, total_steps)
        self.budget_limit_usd = budget_limit_usd
        self.enabled = enabled
        self.hot_rank = hot_rank
        self.share_pct = share_pct
        self.t_start = time.perf_counter()
        self.is_tty = bool(sys.stderr.isatty())
        self.times_us: List[float] = []
        self.base_us: Optional[float] = None
        self.best_us: Optional[float] = None
        self.best_stage: str = "base"
        self.run_cost_usd: float = 0.0
        self.total_cost_usd: float = 0.0
        self.step = 0

    def update(
        self,
        stage: str,
        ok: bool,
        time_us: Optional[float] = None,
        verified: bool = True,
        run_cost_usd: Optional[float] = None,
        total_cost_usd: Optional[float] = None,
        note: str = "",
    ) -> None:
        if not self.enabled:
            return
        self.step += 1
        if self.step > self.total_steps:
            self.total_steps = self.step
        if run_cost_usd is not None:
            self.run_cost_usd += run_cost_usd
        if total_cost_usd is not None:
            self.total_cost_usd = total_cost_usd

        if ok and verified and time_us is not None:
            if self.base_us is None:
                self.base_us = time_us
            if self.best_us is None or time_us < self.best_us:
                self.best_us = time_us
                self.best_stage = stage
            self.times_us.append(time_us)

        elapsed = time.perf_counter() - self.t_start
        avg_per_step = elapsed / max(self.step, 1)
        cur_rem = max(0.0, (self.total_steps - self.step) * avg_per_step)
        avg_k = (_SESSION_OPT_TIME / _SESSION_HOT_DONE) if _SESSION_HOT_DONE > 0 else max(elapsed, 0.5)
        rem_kernels = max(0, _SESSION_HOT_TOTAL - (_SESSION_HOT_DONE + 1))
        total_eta_s = cur_rem + rem_kernels * avg_k

        bar = _fmt_bar(self.step, self.total_steps)
        spark = _sparkline(self.times_us[-8:])
        sp = (self.base_us / self.best_us) if (self.base_us and self.best_us) else 1.0
        if not ok:
            t_str = "  ERR   "
        elif not verified:
            t_str = "MISMATCH"
        elif time_us is not None:
            t_str = f"{time_us:6.1f}us"
        else:
            t_str = "   -    "
        best_str = f"{self.best_us:6.1f}us" if self.best_us is not None else "   -   "
        rank_s = f"hot {self.hot_rank or (_SESSION_HOT_DONE + 1)}/{_SESSION_HOT_TOTAL}"
        share_s = f" ({self.share_pct:.1f}%)" if self.share_pct > 0 else ""

        line = (
            f"[VIBEJIT] {rank_s}{share_s} {self.kernel_name:14s} [{bar}] {self.step:2d}/{self.total_steps:<2d} "
            f"ETA {total_eta_s:4.1f}s | {stage[:12]:12s} {t_str} | best {best_str} ({sp:4.2f}x) "
            f"| {spark:<8s} | ${self.total_cost_usd:.3f}/${self.budget_limit_usd:.2f}"
        )
        if note:
            line += f" | {note[:28]}"

        if self.is_tty:
            global _PERSIST_ACTIVE
            _ensure_atexit_newline()
            _PERSIST_ACTIVE = True
            sys.stderr.write(f"\r\x1b[2K{_clamp_line(line)}")
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()

    def finish(
        self,
        winner: str,
        speedup: float,
        cache_hit: bool = False,
        max_abs_err: float = 0.0,
    ) -> None:
        global _SESSION_HOT_DONE, _SESSION_OPT_TIME
        if not cache_hit:
            _SESSION_HOT_DONE += 1
            _SESSION_OPT_TIME += time.perf_counter() - self.t_start
        if not self.enabled:
            return
        if cache_hit and os.environ.get("VIBEJIT_VERBOSE", "0") != "1":
            return
        elapsed = time.perf_counter() - self.t_start
        tag = "HIT" if cache_hit else f"DONE {elapsed:.1f}s"
        best_str = f"{self.best_us:.1f}us" if self.best_us is not None else "-"
        base_str = f"{self.base_us:.1f}us" if self.base_us is not None else "-"
        spark = _sparkline(self.times_us[-8:])
        share_s = f" [{self.share_pct:.1f}%]" if self.share_pct > 0 else ""
        line = (
            f"[VIBEJIT] {self.kernel_name:14s}{share_s} {tag} | {winner} "
            f"({base_str} -> {best_str}, {speedup:.2f}x, err={max_abs_err:.1e}) "
            f"| {spark} | tot ${self.total_cost_usd:.4f}/${self.budget_limit_usd:.2f}"
        )
        if self.is_tty:
            sys.stderr.write(f"\r\x1b[2K{_clamp_line(line)}\n")
        else:
            sys.stderr.write(line + "\n")
        sys.stderr.flush()
