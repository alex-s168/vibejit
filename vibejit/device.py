"""
Unified Native Vulkan 1.3 + Slang `tinygrad` Device (`DEV=VIBEJIT-VK`).
Single clean module: libvibejit_vk.so runtime, VibeJitVKAllocator, VibeJitVKCompiler,
VibeJitVKRenderer (module-scope picklable Slang emitter), VibeJitVKProgram, VibeJitVKDevice.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .compiler import ROOT, compile_slang_to_spv, lookup_meta_for_spv, lookup_slang_for_spv, save_meta_for_spv
from .optimizer import optimize_slang_kernel

_LIB: Optional[ctypes.CDLL] = None
_SPV_TO_SLANG: dict[str, str] = {}
_VIBEJIT_ACTIVE = False


def is_vibejit_enabled() -> bool:
    dev = os.environ.get("DEV", "").upper()
    return _VIBEJIT_ACTIVE or dev.startswith("VIBEJIT-") or os.environ.get("VIBEJIT", "0") == "1"


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = Path(os.environ.get("VIBEJIT_VK_LIB", ROOT / "build" / "libvibejit_vk.so"))
    if not lib_path.exists():
        raise RuntimeError(
            f"libvibejit_vk.so not found at {lib_path}. "
            "Add `vibejit.packages.${system}.vk-lib` and export VIBEJIT_VK_LIB in flake.nix."
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.vj_init.restype = ctypes.c_int
    lib.vj_device_name.restype = ctypes.c_char_p
    lib.vj_alloc.argtypes = [ctypes.c_uint64]
    lib.vj_alloc.restype = ctypes.c_void_p
    lib.vj_offset.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.vj_offset.restype = ctypes.c_void_p
    lib.vj_free.argtypes = [ctypes.c_void_p]
    lib.vj_copyin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.vj_copyin.restype = ctypes.c_int
    lib.vj_copyout.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.vj_copyout.restype = ctypes.c_int
    lib.vj_pipe_create.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.vj_pipe_create.restype = ctypes.c_void_p
    lib.vj_pipe_destroy.argtypes = [ctypes.c_void_p]
    lib.vj_dispatch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.vj_dispatch.restype = ctypes.c_double
    if lib.vj_init() != 0:
        raise RuntimeError("vj_init() failed — no Vulkan 1.3 compute device found")
    _LIB = lib
    return lib


try:
    from tinygrad.device import Allocator as _Allocator, Compiled as _Compiled, Compiler as _Compiler
    from tinygrad.dtype import dtypes as _dtypes
    from tinygrad.renderer.cstyle import CStyleLanguage as _CStyleLanguage, base_rewrite as _base_rewrite
    from tinygrad.uop.ops import Ops as _Ops, PatternMatcher as _PatternMatcher, UOp as _UOp, UPat as _UPat
    _HAS_TINYGRAD = True
except ImportError:
    _HAS_TINYGRAD = False


if _HAS_TINYGRAD:
    class VibeJitVKAllocator(_Allocator):
        def _alloc(self, size: int, options: Any = None) -> int:
            ptr = _get_lib().vj_alloc(max(16, int(size)))
            if not ptr:
                raise MemoryError(f"vj_alloc({size}) failed")
            return int(ptr)

        def _offset(self, buf: int, size: int, offset: int) -> int:
            ptr = _get_lib().vj_offset(ctypes.c_void_p(buf), int(size), int(offset))
            if not ptr:
                raise MemoryError("vj_offset failed")
            return int(ptr)

        def _free(self, opaque: int, options: Any = None) -> None:
            _get_lib().vj_free(ctypes.c_void_p(opaque))

        def _copyin(self, dest: int, src: memoryview) -> None:
            buf = (ctypes.c_char * src.nbytes).from_buffer(src)
            if _get_lib().vj_copyin(ctypes.c_void_p(dest), buf, src.nbytes, 0) != 0:
                raise RuntimeError("vj_copyin failed")

        def _copyout(self, dest: memoryview, src: int) -> None:
            buf = (ctypes.c_char * dest.nbytes).from_buffer(dest)
            if _get_lib().vj_copyout(ctypes.c_void_p(src), buf, dest.nbytes, 0) != 0:
                raise RuntimeError("vj_copyout failed")

    class VibeJitVKCompiler(_Compiler):
        def __init__(self) -> None:
            super().__init__("compile_vibejit_vk")

        def compile(self, src: str) -> bytes:
            ok, spv_bytes, err, _cms = compile_slang_to_spv(src)
            if not ok:
                raise RuntimeError(f"Slang compile failed:\n{err}")
            _SPV_TO_SLANG[hashlib.sha256(spv_bytes).hexdigest()[:24]] = src
            return spv_bytes

    class VibeJitVKRenderer(_CStyleLanguage):
        device = "VIBEJIT-VK"
        suffix = "SLANG"
        compiler = VibeJitVKCompiler()
        global_max = (65535, 65535, 65535)
        local_max = (1024, 1024, 64)
        has_local = True
        has_shared = True
        shared_max = 49152
        supports_float4 = False
        barrier = "GroupMemoryBarrierWithGroupSync();"
        code_for_workitem = {
            "g": lambda x: f"int(gid.{'xyz'[int(x)]})",
            "l": lambda x: f"int(gtid.{'xyz'[int(x)]})",
        }
        code_for_op = {
            **_CStyleLanguage.code_for_op,
            _Ops.WHERE: lambda a, b, c, dtype: f"(({a}) ? ({b}) : ({c}))",
            _Ops.RECIPROCAL: lambda a, dtype: f"(1.0 / ({a}))",
            _Ops.EXP2: lambda a, dtype: f"exp2({a})",
            _Ops.LOG2: lambda a, dtype: f"log2({a})",
            _Ops.SQRT: lambda a, dtype: f"sqrt({a})",
            _Ops.SIN: lambda a, dtype: f"sin({a})",
        }
        type_map = {
            _dtypes.float: "float",
            _dtypes.int32: "int",
            _dtypes.uint32: "uint",
            _dtypes.bool: "bool",
            _dtypes.uchar: "uint",
            _dtypes.ushort: "uint",
            _dtypes.short: "int",
            _dtypes.char: "int",
        }
        string_rewrite = _PatternMatcher([
            (_UPat(_Ops.BITCAST, name="x"),
             lambda ctx, x: f"bit_cast<{ctx.type_map.get(x.dtype, 'float')}>({ctx[x.src[0]]})"),
            (_UPat(_Ops.INDEX, src=(_UPat.var("b"), _UPat.var("idx"))),
             lambda ctx, b, idx: f"{ctx[b]}[{ctx[idx]}]"),
            (_UPat.load(_UPat.var("b"), _UPat.var("v"), _UPat.var("gate")),
             lambda ctx, b, v, gate: f"(({ctx[gate]}) ? ({ctx[b]}) : ({ctx[v]}))"),
            (_UPat.load(_UPat.var("b")), lambda ctx, b: f"{ctx[b]}"),
            (_UPat.store(_UPat.var("b"), _UPat.var("v")), lambda ctx, b, v: f"{ctx[b]} = {ctx[v]};"),
        ]) + _base_rewrite

        def render_cast(self, u: _UOp, val: str) -> str:
            return f"{self.type_map.get(u.dtype, 'float')}({val})"

        def render_kernel(
            self,
            function_name: str,
            kernel: list[str],
            bufs: list[tuple[str, tuple[_UOp, bool]]],
            uops: list[_UOp],
            prefix=None,
        ) -> str:
            local_size = [
                u.src[0].ssimplify()
                for u in sorted([u for u in uops if u.op is _Ops.SPECIAL and u.arg[0] == "l"], key=lambda u: u.arg)
            ]
            while len(local_size) < 3:
                local_size.append(1)

            decls = [
                f"[[vk::binding({bi}, 0)]] RWStructuredBuffer<{self.type_map.get(u.dtype.scalar() if hasattr(u.dtype, 'scalar') else u.dtype, 'float')}> {name};"
                for bi, (name, (u, _)) in enumerate(bufs)
            ]
            shared = [ln.replace("shared ", "groupshared ") for ln in kernel if "shared " in ln or "groupshared " in ln]
            body = [ln for ln in kernel if "shared " not in ln and "groupshared " not in ln]
            return "\n".join([
                "static const float INFINITY = asfloat(0x7f800000u);",
                "static const float NAN = asfloat(0x7fc00000u);",
                *decls,
                *shared,
                '[shader("compute")]',
                f"[numthreads({local_size[0]}, {local_size[1]}, {local_size[2]})]",
                "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {",
                *body,
                "}",
            ]) + "\n"

    class VibeJitVKProgram:
        def __init__(self, dev: Any, obj: Any) -> None:
            self.dev = dev
            self.name = getattr(obj, "name", "vk_kernel")
            self.spv = obj.lib if hasattr(obj, "lib") else bytes(obj)
            spv_hash = hashlib.sha256(self.spv).hexdigest()[:24]
            self.src = _SPV_TO_SLANG.get(spv_hash) or lookup_slang_for_spv(self.spv)
            self.lib = _get_lib()
            self.pipe = None
            self.nbufs = -1
            self.subgroup_size = 32
            self._opt_done = False

        def _dispatch_spv(self, spv: bytes, sg: int, rawbufs: List[int], gws: Tuple[int, int, int], measure: int = 0) -> float:
            nbufs = len(rawbufs)
            spv_buf = ctypes.create_string_buffer(spv, len(spv))
            pipe = self.lib.vj_pipe_create(spv_buf, len(spv), nbufs, 0, sg)
            if not pipe:
                return -1.0
            try:
                arr = (ctypes.c_void_p * max(1, nbufs))(*[ctypes.c_void_p(b) for b in rawbufs])
                return float(self.lib.vj_dispatch(pipe, arr, nbufs, None, 0, gws[0], gws[1], gws[2], measure))
            finally:
                self.lib.vj_pipe_destroy(pipe)

        def _ensure_pipe(self, nbufs: int) -> None:
            if self.pipe is not None and self.nbufs == nbufs:
                return
            if self.pipe is not None:
                self.lib.vj_pipe_destroy(self.pipe)
            spv_buf = ctypes.create_string_buffer(self.spv, len(self.spv))
            self.pipe = self.lib.vj_pipe_create(spv_buf, len(self.spv), nbufs, 0, self.subgroup_size)
            if not self.pipe:
                raise RuntimeError(f"vj_pipe_create failed for {self.name}")
            self.nbufs = nbufs

        def __call__(self, *bufs: int, global_size=(1, 1, 1), local_size=(1, 1, 1), vals=(), wait: bool = False, timeout: Any = None):
            gws = (int(global_size[0]), int(global_size[1]) if len(global_size) > 1 else 1, int(global_size[2]) if len(global_size) > 2 else 1)
            rawbufs = list(bufs)
            if not self._opt_done and self.src:
                self._opt_done = True
                k_name = "vk_" + hashlib.sha256(self.src.encode("utf-8")).hexdigest()[:6]
                # Estimate real FLOPs & memory bytes from rendered Slang + buffer signature / dispatch grid
                meta = lookup_meta_for_spv(self.spv)
                est_flops = float(meta.get("flops", 0.0))
                est_bytes = float(meta.get("bytes", 0.0))
                if est_flops <= 0 or est_bytes <= 0:
                    elems = max(1, gws[0] * gws[1] * gws[2])
                    # Count buffer accesses and arithmetic ops per thread from Slang source
                    n_loads = max(1, self.src.count("["))
                    n_alu = max(1, sum(self.src.count(op) for op in (" + ", " - ", " * ", " / ", "exp2(", "log2(", "sqrt(", "sin(", "fma(")))
                    # Multiply by total threads (grid * numthreads)
                    import re as _re
                    nt = _re.search(r"numthreads\((\d+),\s*(\d+),\s*(\d+)\)", self.src)
                    wg_thr = (int(nt.group(1)) * int(nt.group(2)) * int(nt.group(3))) if nt else 1
                    est_flops = float(elems * wg_thr * n_alu)
                    est_bytes = float(elems * wg_thr * n_loads * 4)
                    save_meta_for_spv(self.spv, {"flops": est_flops, "bytes": est_bytes})

                best_spv, best_sg, best_src = optimize_slang_kernel(
                    k_name, self.src, self.spv, gws,
                    lambda spv, sg: self._dispatch_spv(spv, sg, rawbufs, gws, measure=1),
                    flops=est_flops, bytes_moved=est_bytes,
                )
                if best_spv != self.spv or best_sg != self.subgroup_size:
                    self.spv, self.subgroup_size, self.src = best_spv, best_sg, best_src
                    if self.pipe is not None:
                        self.lib.vj_pipe_destroy(self.pipe)
                        self.pipe = None

            self._ensure_pipe(len(rawbufs))
            arr = (ctypes.c_void_p * max(1, len(rawbufs)))(*[ctypes.c_void_p(b) for b in rawbufs])
            t_us = float(self.lib.vj_dispatch(self.pipe, arr, len(rawbufs), None, 0, gws[0], gws[1], gws[2], 1 if wait else 0))
            return t_us * 1e-6 if wait else None

        def __del__(self) -> None:
            if getattr(self, "pipe", None) is not None:
                try:
                    self.lib.vj_pipe_destroy(self.pipe)
                except Exception:
                    pass

    class VibeJitVKDevice(_Compiled):
        def __init__(self, device: str) -> None:
            _get_lib()
            super().__init__(device, VibeJitVKAllocator(self), [VibeJitVKRenderer], VibeJitVKProgram)


def register_vibejit_device() -> bool:
    """Register native `DEV=VIBEJIT-VK` in tinygrad."""
    global _VIBEJIT_ACTIVE
    if is_vibejit_enabled():
        _VIBEJIT_ACTIVE = True
    if not _HAS_TINYGRAD:
        return False
    from tinygrad.device import Device

    if "VIBEJIT-VK" not in getattr(Device, "_devices", []):
        Device._devices.append("VIBEJIT-VK")

    dev_cls = type(Device)
    if not getattr(dev_cls, "_vibejit_patched", False):
        orig_get_class = dev_cls.get_class.__wrapped__ if hasattr(dev_cls.get_class, "__wrapped__") else dev_cls.get_class

        def _vibejit_get_class(self: Any, ix: str):
            if ix.split(":", 1)[0].upper() == "VIBEJIT-VK":
                return VibeJitVKDevice
            return orig_get_class(self, ix)

        dev_cls.get_class = _vibejit_get_class  # type: ignore[method-assign]
        dev_cls._vibejit_patched = True  # type: ignore[attr-defined]

    # Hook lower_and_compile once so the TUI ETA automatically knows tinygrad's exact kernel count
    try:
        import tinygrad.engine.realize as tg_realize
        from .tui import set_session_total
        if not getattr(tg_realize, "_vibejit_count_patched", False):
            orig_lac = tg_realize.lower_and_compile

            def _counting_lac(linear: Any):
                try:
                    from tinygrad.uop.ops import Ops
                    n_k = sum(1 for u in linear.src if u.op is Ops.CALL)
                    if n_k > 0:
                        set_session_total(n_k)
                except Exception:
                    pass
                return orig_lac(linear)

            tg_realize.lower_and_compile = _counting_lac  # type: ignore[assignment]
            tg_realize._vibejit_count_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass
    return True
