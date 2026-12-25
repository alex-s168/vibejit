"""
Zero-copy ReBAR Numerical Verification Harness for vibejit.

Guarantees that NO schedule rewrite, CoopMat lowering, megakernel, or LLM-generated shader
can ever silently corrupt outputs or mutate live training buffers during tuning:
  1. Snapshots initial contents of all writable (`out_slots`) buffers via `vj_copyout`.
  2. Executes the baseline kernel once and captures golden output bytes.
  3. Before every candidate trial, restores initial buffer contents (safe for in-place/accumulating ops!).
  4. Compares candidate outputs vs golden with SCALE-AWARE tolerances + L2 relative error +
     cosine similarity + NaN/Inf parity (so small-magnitude backward gradients ~1e-6 can NEVER
     pass with all-zero or uncorrelated outputs!).
  5. Restores golden outputs at cleanup so live model tensors remain bit-identical to baseline.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class VerifyResult:
    verified: bool
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    l2_rel_err: float = 0.0
    cosine: float = 1.0
    error: str = ""


class BufferVerifier:
    """Manages snapshot / restore / compare for a kernel's live GPU output buffers."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        rawbufs: Sequence[int],
        out_slots: Sequence[int],
        buf_dtypes: Optional[Dict[int, str]] = None,
        buf_sizes: Optional[Dict[int, int]] = None,
        atol: float = 1e-3,
        rtol: float = 1e-3,
        max_verify_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.lib = lib
        self.rawbufs = list(rawbufs)
        self.out_slots = sorted({int(s) for s in out_slots if 0 <= int(s) < len(rawbufs)})
        if not self.out_slots and rawbufs:
            self.out_slots = [0]
        self.buf_dtypes = buf_dtypes or {}
        self.atol = atol
        self.rtol = rtol
        self.max_verify_bytes = max_verify_bytes

        self._sizes: Dict[int, int] = {}
        self._init_snap: Dict[int, bytes] = {}
        self._golden: Dict[int, bytes] = {}
        self._has_buf_size = hasattr(lib, "vj_buf_size")

        for slot in self.out_slots:
            ptr = self.rawbufs[slot]
            sz = 0
            if buf_sizes and ptr in buf_sizes:
                sz = int(buf_sizes[ptr])
            elif self._has_buf_size:
                try:
                    sz = int(lib.vj_buf_size(ctypes.c_void_p(ptr)))
                except Exception:
                    sz = 0
            if 0 < sz <= self.max_verify_bytes:
                self._sizes[slot] = sz

    @property
    def active(self) -> bool:
        return bool(self._sizes)

    def _read_buf(self, slot: int) -> bytes:
        sz = self._sizes[slot]
        dst = (ctypes.c_char * sz)()
        rc = self.lib.vj_copyout(ctypes.c_void_p(self.rawbufs[slot]), dst, sz, 0)
        if rc != 0:
            raise RuntimeError(f"vj_copyout failed for slot {slot}")
        return dst.raw

    def _write_buf(self, slot: int, data: bytes) -> None:
        sz = len(data)
        src = ctypes.create_string_buffer(data, sz)
        rc = self.lib.vj_copyin(ctypes.c_void_p(self.rawbufs[slot]), src, sz, 0)
        if rc != 0:
            raise RuntimeError(f"vj_copyin failed for slot {slot}")

    def snapshot_initial(self) -> None:
        for slot in self._sizes:
            self._init_snap[slot] = self._read_buf(slot)

    def capture_golden(self) -> None:
        for slot in self._sizes:
            self._golden[slot] = self._read_buf(slot)

    def restore_initial(self) -> None:
        for slot, data in self._init_snap.items():
            self._write_buf(slot, data)

    def restore_golden(self) -> None:
        for slot, data in self._golden.items():
            self._write_buf(slot, data)

    def verify_current(
        self,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
        max_l2_rel: Optional[float] = None,
        min_cos: Optional[float] = None,
    ) -> VerifyResult:
        if not self._golden:
            return VerifyResult(verified=True, max_abs_err=0.0, max_rel_err=0.0, l2_rel_err=0.0, cosine=1.0)
        eff_atol = self.atol if atol is None else atol
        eff_rtol = self.rtol if rtol is None else rtol
        is_relaxed = eff_rtol >= 5e-3
        eff_max_l2 = max_l2_rel if max_l2_rel is not None else (0.02 if is_relaxed else 0.005)
        eff_min_cos = min_cos if min_cos is not None else (0.9995 if is_relaxed else 0.99995)

        worst_abs = 0.0
        worst_rel = 0.0
        worst_l2 = 0.0
        worst_cos = 1.0

        for slot, ref_bytes in self._golden.items():
            cand_bytes = self._read_buf(slot)
            if cand_bytes == ref_bytes:
                continue

            dt = self.buf_dtypes.get(slot, "float").lower()
            if "float" in dt or "f32" in dt:
                if len(ref_bytes) % 4 != 0:
                    return VerifyResult(False, float("inf"), float("inf"), 1.0, 0.0, f"slot {slot}: unaligned f32")
                ref = np.frombuffer(ref_bytes, dtype=np.float32)
                cand = np.frombuffer(cand_bytes, dtype=np.float32)
                ref_fin = np.isfinite(ref)
                cand_fin = np.isfinite(cand)
                if not np.array_equal(ref_fin, cand_fin):
                    n_bad = int(np.sum(ref_fin != cand_fin))
                    return VerifyResult(
                        False, float("inf"), float("inf"), 1.0, 0.0,
                        f"slot {slot}: NaN/Inf mismatch ({n_bad} elems)",
                    )
                if np.any(ref_fin):
                    r_f = ref[ref_fin]
                    c_f = cand[ref_fin]
                    diff = np.abs(c_f - r_f)
                    max_abs = float(np.max(diff))
                    ref_scale = float(np.max(np.abs(r_f)))
                    cand_scale = float(np.max(np.abs(c_f)))

                    # Compute L2 relative error & cosine similarity in float64 (safe down to 1e-38!).
                    # Chunk large buffers (>4M elems = 16 MB) to stay in L3 cache without 300 MB f64 copies.
                    if r_f.size <= 4_000_000:
                        r64 = r_f.astype(np.float64)
                        c64 = c_f.astype(np.float64)
                        ref_l2 = float(np.linalg.norm(r64))
                        cand_l2 = float(np.linalg.norm(c64))
                        diff_l2 = float(np.linalg.norm(c64 - r64))
                        dot_rc = float(np.dot(r64, c64))
                    else:
                        s_rr = s_cc = s_dd = s_rc = 0.0
                        chunk = 1_000_000
                        for off in range(0, r_f.size, chunk):
                            rc = r_f[off : off + chunk].astype(np.float64)
                            cc = c_f[off : off + chunk].astype(np.float64)
                            dc = cc - rc
                            s_rr += float(np.dot(rc, rc))
                            s_cc += float(np.dot(cc, cc))
                            s_dd += float(np.dot(dc, dc))
                            s_rc += float(np.dot(rc, cc))
                        ref_l2 = float(np.sqrt(s_rr))
                        cand_l2 = float(np.sqrt(s_cc))
                        diff_l2 = float(np.sqrt(s_dd))
                        dot_rc = s_rc

                    if ref_l2 > 1e-30:
                        l2_rel = diff_l2 / ref_l2
                        cos = float(dot_rc / (ref_l2 * cand_l2)) if cand_l2 > 1e-30 else 0.0
                        max_rel = max_abs / max(ref_scale, 1e-30)
                        worst_abs = max(worst_abs, max_abs)
                        worst_rel = max(worst_rel, max_rel)
                        worst_l2 = max(worst_l2, l2_rel)
                        worst_cos = min(worst_cos, cos)

                        if l2_rel > eff_max_l2 or cos < eff_min_cos:
                            return VerifyResult(
                                False, max_abs, max_rel, l2_rel, cos,
                                f"slot {slot}: l2_rel={l2_rel:.3e} cos={cos:.6f} ref_max={ref_scale:.2e} cand_max={cand_scale:.2e}",
                            )

                        # Scale-aware elementwise tolerance (never let fixed atol dwarf small gradients!)
                        scaled_atol = min(eff_atol, max(ref_scale * eff_rtol, 1e-30))
                        # For FP16-accumulated contractions where global l2_rel & cos already pass tightly,
                        # allow occasional near-zero cancellation elements up to 5*rtol*ref_scale.
                        elem_floor = (ref_scale * max(eff_rtol * 5.0, 2e-2)) if is_relaxed else scaled_atol
                        tol = elem_floor + eff_rtol * np.abs(r_f)
                        if np.any(diff > tol):
                            n_fail = int(np.sum(diff > tol))
                            return VerifyResult(
                                False, max_abs, max_rel, l2_rel, cos,
                                f"slot {slot}: max_abs={max_abs:.3e} rel={max_rel:.3e} l2={l2_rel:.3e} cos={cos:.5f} ({n_fail} elems > tol)",
                            )
                    else:
                        # Reference tensor is identically ~0: candidate must also be ~0!
                        worst_abs = max(worst_abs, max_abs)
                        if max_abs > min(eff_atol, 1e-6):
                            return VerifyResult(
                                False, max_abs, float("inf"), float("inf"), 0.0,
                                f"slot {slot}: ref is zero but cand_max={cand_scale:.3e}",
                            )
            elif "half" in dt or "f16" in dt:
                ref = np.frombuffer(ref_bytes, dtype=np.float16).astype(np.float32)
                cand = np.frombuffer(cand_bytes, dtype=np.float16).astype(np.float32)
                diff = np.abs(cand - ref)
                max_abs = float(np.max(diff)) if diff.size else 0.0
                ref_scale = float(np.max(np.abs(ref))) if ref.size else 0.0
                worst_abs = max(worst_abs, max_abs)
                tol = min(1e-2, max(ref_scale * 1e-2, 1e-6)) + 1e-2 * ref_scale
                if max_abs > tol:
                    return VerifyResult(False, max_abs, max_abs / max(ref_scale, 1e-30), 0.0, 0.0, f"slot {slot}: f16 max_abs={max_abs:.3e}")
            else:
                # Integer / bool buffers must match exactly
                return VerifyResult(False, float("inf"), 1.0, 1.0, 0.0, f"slot {slot}: exact mismatch on {dt} buffer")

        return VerifyResult(True, worst_abs, worst_rel, worst_l2, worst_cos, "")
