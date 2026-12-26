"""
Native Vulkan 1.3 + Slang `tinygrad` Device (`DEV=VIBEJIT-VK`) for vibejit v2.

Key architectural improvements over v1:
  1. Installs the pre-split LoopNest IR fusion hook (`fusion.install_fusion_hook`) right inside
     tinygrad's `get_kernel_graph()` BEFORE `split_kernels()`.
  2. Hooks `lower_and_compile` & `get_runtime` cleanly so every `VibeJitVKProgram` receives its
     REAL pre-opt `Ops.SINK` AST, full `Ops.PROGRAM`, Slang source, `Estimates` (FLOPs/bytes),
     and exact `outs`/`ins` buffer slots — never lost across `multiprocessing.Pool` or disk cache!
  3. Never collides with tinygrad `BEAM` or `optimize_local_size` (`cache=False` search calls).
  4. Profile-first execution: Step 0 runs fast default kernels with GPU timestamps to identify
     the Pareto Top-K Hot Set; Step 1 tunes ONLY those Top-K unique kernels with real LoopNest
     schedules + ReBAR numerical verification, hot-swapping winners across all live instances.
  5. Batched Vulkan command buffer execution (`vj_sync`) eliminates hundreds of CPU-GPU stalls!
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import weakref
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .cache import VibeJitCache, kernel_fingerprint, megakernel_fingerprint
from .compiler import ROOT, compile_slang_to_spv, lookup_slang_for_spv
from .fusion import install_fusion_hook
from .hw import get_hardware_profile, probe_hardware
from .ir import classify_uop_motif
from .megakernel import (
    CompiledMegakernel,
    SubKernelInfo,
    _estimate_slm_bytes,
    emit_megakernel_slang,
    parse_slang_kernel,
    partition_into_megakernels,
)
from .optimizer import optimize_hot_kernel, print_config_banner
from .profiler import GLOBAL_PROFILER
from .verifier import BufferVerifier

_LIB: Optional[ctypes.CDLL] = None
_SPV_TO_SLANG: Dict[str, str] = {}
_BUF_SIZES: Dict[int, int] = {}
_PRG_KEY_TO_PREOPT_AST: Dict[bytes, Any] = {}
_PRG_KEY_TO_RENDERER: Dict[bytes, Any] = {}
_LIVE_PROGRAMS_BY_KEY: Dict[str, List[Any]] = defaultdict(list)
_MEGA_PLANS_BY_LINEAR: Dict[bytes, Dict[int, CompiledMegakernel]] = {}
_MEGA_AGENT_BUDGET_USED = 0
_MEGA_AGENT_MAX_REGIONS = 6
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
        # Also check local build inside repo if VIBEJIT_VK_LIB not set
        alt = ROOT / "runtime" / "libvibejit_vk.so"
        if alt.exists():
            lib_path = alt
        else:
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
    if hasattr(lib, "vj_buf_size"):
        lib.vj_buf_size.argtypes = [ctypes.c_void_p]
        lib.vj_buf_size.restype = ctypes.c_uint64
    if hasattr(lib, "vj_sync"):
        lib.vj_sync.argtypes = []
        lib.vj_sync.restype = None
    if lib.vj_init() != 0:
        raise RuntimeError("vj_init() failed — no Vulkan 1.3 compute device found")
    _LIB = lib
    probe_hardware(lib)
    return lib


try:
    from tinygrad.device import Allocator as _Allocator, Compiled as _Compiled, Compiler as _Compiler
    from tinygrad.dtype import dtypes as _dtypes
    from tinygrad.renderer.cstyle import CStyleLanguage as _CStyleLanguage, base_rewrite as _base_rewrite
    from tinygrad.uop.ops import Ops as _Ops, PatternMatcher as _PatternMatcher, UOp as _UOp, UPat as _UPat, sym_infer as _sym_infer
    _HAS_TINYGRAD = True
except ImportError:
    _HAS_TINYGRAD = False


if _HAS_TINYGRAD:
    class VibeJitVKAllocator(_Allocator):
        def _alloc(self, size: int, options: Any = None) -> int:
            sz = max(16, int(size))
            ptr = _get_lib().vj_alloc(sz)
            if not ptr:
                raise MemoryError(f"vj_alloc({size}) failed")
            ip = int(ptr)
            _BUF_SIZES[ip] = sz
            return ip

        def _offset(self, buf: int, size: int, offset: int) -> int:
            ptr = _get_lib().vj_offset(ctypes.c_void_p(buf), int(size), int(offset))
            if not ptr:
                raise MemoryError("vj_offset failed")
            ip = int(ptr)
            _BUF_SIZES[ip] = int(size)
            return ip

        def _free(self, opaque: int, options: Any = None) -> None:
            _BUF_SIZES.pop(int(opaque), None)
            _get_lib().vj_free(ctypes.c_void_p(opaque))

        def _copyin(self, dest: int, src: memoryview) -> None:
            buf = (ctypes.c_char * src.nbytes).from_buffer(src)
            if _get_lib().vj_copyin(ctypes.c_void_p(dest), buf, src.nbytes, 0) != 0:
                raise RuntimeError("vj_copyin failed")

        def _copyout(self, dest: memoryview, src: int) -> None:
            buf = (ctypes.c_char * dest.nbytes).from_buffer(dest)
            if _get_lib().vj_copyout(ctypes.c_void_p(src), buf, dest.nbytes, 0) != 0:
                raise RuntimeError("vj_copyout failed")
            # A host readback (e.g., loss.item()) marks a clean step boundary for Step-0 profiling!
            GLOBAL_PROFILER.maybe_finish_profile_step()

    class VibeJitVKCompiler(_Compiler):
        def __init__(self) -> None:
            super().__init__("compile_vibejit_vk_v3")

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
        smem_prefix = "groupshared "
        smem_prefix_for_cast = False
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
            _dtypes.half: "half",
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
            shared = [ln.strip() for ln in kernel if "groupshared " in ln]
            body = [ln for ln in kernel if "groupshared " not in ln]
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
            self.spv = bytes(obj.lib) if hasattr(obj, "lib") else bytes(obj)
            self.orig_spv = self.spv

            spv_hash = hashlib.sha256(self.spv).hexdigest()[:24]
            self.prog_key: str = spv_hash[:16]
            self.src: str = _SPV_TO_SLANG.get(spv_hash) or lookup_slang_for_spv(self.spv)
            self.orig_src: str = self.src
            self.prg_uop: Any = None
            self.preopt_ast: Any = None
            self.renderer: Any = None
            self.outs: Tuple[int, ...] = (0,)
            self.ins: Tuple[int, ...] = ()
            self.buf_dtypes: Dict[int, str] = {}
            self.flops: float = 0.0
            self.bytes_moved: float = 0.0
            self.motif: str = "generic"
            self.is_search_candidate: bool = False

            self.lib = _get_lib()
            self.pipe = None
            self.nbufs = -1
            self.subgroup_size = 32
            self.override_gws_map: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
            self._tuned = False

        def attach_metadata(
            self,
            prg_uop: Any,
            preopt_ast: Any = None,
            renderer: Any = None,
            is_search_candidate: bool = False,
        ) -> None:
            """Attach exact tinygrad UOp compiler metadata directly from `get_runtime`."""
            self.prg_uop = prg_uop
            self.preopt_ast = preopt_ast
            self.renderer = renderer
            self.is_search_candidate = is_search_candidate
            if prg_uop is None:
                return

            self.prog_key = prg_uop.key.hex()[:16]
            pinfo = prg_uop.arg
            if hasattr(pinfo, "name") and pinfo.name:
                self.name = re.sub(r"\x1b\[[0-9;]*m", "", str(pinfo.name))
            if hasattr(pinfo, "outs"):
                self.outs = tuple(int(i) for i in pinfo.outs)
            if hasattr(pinfo, "ins"):
                self.ins = tuple(int(i) for i in pinfo.ins)

            # Extract exact Slang source directly from Ops.SOURCE (even on tinygrad disk cache hits!)
            for s in prg_uop.src:
                if s.op is _Ops.SOURCE and s.arg:
                    self.src = str(s.arg)
                    self.orig_src = self.src
                    break

            # Extract exact FLOPs, bytes_moved, motif, and buffer dtypes from Ops.SINK
            sink = prg_uop.src[0] if prg_uop.src else None
            if sink is not None:
                est = getattr(getattr(sink, "arg", None), "estimates", None)
                if est is not None:
                    try:
                        self.flops = float(_sym_infer(est.ops, {}))
                        self.bytes_moved = float(_sym_infer(est.mem, {}))
                    except Exception:
                        pass
                nodes = list(sink.toposort())
                self.motif = classify_uop_motif(nodes)
                for u in nodes:
                    if u.op is _Ops.PARAM and getattr(u.arg, "slot", -1) >= 0:
                        self.buf_dtypes[int(u.arg.slot)] = str(
                            u.dtype.name if hasattr(u.dtype, "name") else u.dtype
                        )

            if not is_search_candidate:
                _LIVE_PROGRAMS_BY_KEY[self.prog_key].append(weakref.ref(self))
                self._try_preload_cache()

        def _try_preload_cache(self) -> None:
            """If this kernel already has a verified tuned winner on disk, load it immediately!"""
            if self.prg_uop is None:
                return
            do_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
            try:
                gs_raw, ls_raw = self.prg_uop.arg.launch_dims({})
                gws = (int(gs_raw[0]), int(gs_raw[1]) if len(gs_raw) > 1 else 1, int(gs_raw[2]) if len(gs_raw) > 2 else 1)
                lws = (int(ls_raw[0]), int(ls_raw[1]) if len(ls_raw) > 1 else 1, int(ls_raw[2]) if len(ls_raw) > 2 else 1) if ls_raw else (1, 1, 1)
            except Exception:
                return

            cache = VibeJitCache()
            # ALWAYS preload the fastest verified cached winner so Step-1 profiling sees current timings!
            # When VIBEJIT_AGENT=1, keep `_tuned=False` so top remaining bottlenecks get incremental agent rounds.
            best_pair = cache.get_best_for_prog(self.prog_key, gws)
            if best_pair is not None:
                fk, hit = best_pair
                spv = cache.load_spv(fk)
                if spv:
                    bg = hit.get("best_gws") or list(gws)
                    self.apply_tuned(spv, int(hit.get("subgroup_size", 32)), gws, (int(bg[0]), int(bg[1]), int(bg[2])), hit.get("best_src", self.src))
                    if do_agent:
                        self._tuned = False
                    else:
                        GLOBAL_PROFILER.mark_tuned(self.prog_key)
                    return

        def apply_tuned(
            self,
            spv: bytes,
            sg: int,
            orig_gws: Tuple[int, int, int],
            tuned_gws: Tuple[int, int, int],
            src: str,
        ) -> None:
            self.spv = spv
            self.subgroup_size = sg
            self.src = src
            self.override_gws_map[orig_gws] = tuned_gws
            self._tuned = True
            if self.pipe is not None:
                self.lib.vj_pipe_destroy(self.pipe)
                self.pipe = None

        def _dispatch_spv(
            self,
            spv: bytes,
            sg: int,
            rawbufs: List[int],
            gws: Tuple[int, int, int],
            measure: int = 1,
        ) -> float:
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
                raise RuntimeError(f"vj_pipe_create failed for {self.name} (nbufs={nbufs})")
            self.nbufs = nbufs

        def _run_hot_tuning(
            self,
            rawbufs: List[int],
            gws: Tuple[int, int, int],
            lws: Tuple[int, int, int],
        ) -> None:
            verifier = BufferVerifier(
                lib=self.lib,
                rawbufs=rawbufs,
                out_slots=self.outs,
                buf_dtypes=self.buf_dtypes,
                buf_sizes=_BUF_SIZES,
            )
            rank, total_hot = GLOBAL_PROFILER.hot_rank(self.prog_key)
            share = GLOBAL_PROFILER.share_pct(self.prog_key)
            prof = GLOBAL_PROFILER.profiles.get(self.prog_key)
            calls = prof.calls if prof else 1

            best_spv, best_sg, best_gws, best_src = optimize_hot_kernel(
                name=self.name,
                prog_key=self.prog_key,
                slang_src=self.orig_src or self.src,
                base_spv=self.orig_spv,
                gws=gws,
                lws=lws,
                dispatch_fn=lambda spv, sg, cgws: self._dispatch_spv(spv, sg, rawbufs, cgws, measure=1),
                verifier=verifier,
                preopt_ast=self.preopt_ast,
                prg_uop=self.prg_uop,
                renderer=self.renderer,
                outs=self.outs,
                ins=self.ins,
                flops=self.flops,
                bytes_moved=self.bytes_moved,
                hot_rank=rank,
                hot_total=total_hot,
                share_pct=share,
                calls=calls,
            )
            GLOBAL_PROFILER.mark_tuned(self.prog_key)

            # Hot-swap ALL live VibeJitVKProgram instances sharing this prog_key!
            alive = []
            for ref in _LIVE_PROGRAMS_BY_KEY.get(self.prog_key, []):
                prog = ref()
                if prog is not None:
                    prog.apply_tuned(best_spv, best_sg, gws, best_gws, best_src)
                    alive.append(ref)
            _LIVE_PROGRAMS_BY_KEY[self.prog_key] = alive
            if not self._tuned:
                self.apply_tuned(best_spv, best_sg, gws, best_gws, best_src)

        def __call__(
            self,
            *bufs: int,
            global_size=(1, 1, 1),
            local_size=(1, 1, 1),
            vals=(),
            wait: bool = False,
            timeout: Any = None,
        ):
            gws = (
                int(global_size[0]),
                int(global_size[1]) if len(global_size) > 1 else 1,
                int(global_size[2]) if len(global_size) > 2 else 1,
            )
            lws = (
                int(local_size[0]),
                int(local_size[1]) if len(local_size) > 1 else 1,
                int(local_size[2]) if len(local_size) > 2 else 1,
            ) if local_size else (1, 1, 1)
            rawbufs = list(bufs)

            # Never interfere with tinygrad's BEAM or optimize_local_size timing calls!
            if not self.is_search_candidate:
                if not self._tuned and GLOBAL_PROFILER.should_tune_now(self.prog_key):
                    self._run_hot_tuning(rawbufs, gws, lws)
                    # Note: _run_hot_tuning already left golden/verified outputs in `rawbufs`!
                    return 0.0 if wait else None

            eff_gws = self.override_gws_map.get(gws, gws)
            self._ensure_pipe(len(rawbufs))
            arr = (ctypes.c_void_p * max(1, len(rawbufs)))(*[ctypes.c_void_p(b) for b in rawbufs])

            # Measure GPU timestamps ONLY when explicitly asked OR during fast Step-0/1 profiling pass
            do_profile = not self.is_search_candidate and GLOBAL_PROFILER.is_profiling()
            measure = 1 if (wait or do_profile) else 0
            t_us = float(
                self.lib.vj_dispatch(
                    self.pipe, arr, len(rawbufs), None, 0,
                    eff_gws[0], eff_gws[1], eff_gws[2], measure,
                )
            )
            if do_profile and t_us > 0:
                GLOBAL_PROFILER.record(self.prog_key, self.name, t_us, gws, len(rawbufs), motif=self.motif)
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

        def synchronize(self) -> None:
            lib = _get_lib()
            if hasattr(lib, "vj_sync"):
                lib.vj_sync()
            GLOBAL_PROFILER.maybe_finish_profile_step()


def register_vibejit_device() -> bool:
    """Register native `DEV=VIBEJIT-VK` + pre-split LoopNest fusion + profile-first tuning hooks."""
    global _VIBEJIT_ACTIVE
    if is_vibejit_enabled():
        _VIBEJIT_ACTIVE = True
    if not _HAS_TINYGRAD:
        return False
    from tinygrad.device import Device

    try:
        _get_lib()
    except Exception:
        pass
    print_config_banner()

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

    # 1. Install pre-split LoopNest IR fusion hook inside tinygrad.schedule.rangeify.get_kernel_graph!
    install_fusion_hook()

    # 2. Hook lower_and_compile + get_runtime so every VibeJitVKProgram gets exact UOp metadata
    try:
        import tinygrad.engine.realize as tg_realize

        if not getattr(tg_realize, "_vibejit_v2_patched", False):
            orig_lac = tg_realize.lower_and_compile
            orig_get_runtime = tg_realize.get_runtime

            def _vibejit_lac(linear: Any):
                # Capture (preopt_ast, renderer) BEFORE lower_and_compile compiles them
                pre_map = []
                try:
                    ar = {
                        c: a
                        for c in linear.toposort()
                        if c.op is _Ops.CALL and (a := tg_realize._get_call_to_compile(c)) is not None
                    }
                    for _c, (ast_in, ren) in ar.items():
                        key = tg_realize.to_program_key(ast_in, ren)
                        pre_map.append((key, ast_in, ren))
                except Exception:
                    pass

                res = orig_lac(linear)

                for key, ast_in, ren in pre_map:
                    prg = tg_realize.to_program_cache.get(key)
                    if prg is not None and getattr(ast_in, "op", None) is _Ops.SINK:
                        _PRG_KEY_TO_PREOPT_AST[prg.key] = ast_in
                        _PRG_KEY_TO_RENDERER[prg.key] = ren
                return res

            def _vibejit_get_runtime(device: str, ast: Any, cache: bool = True):
                rt = orig_get_runtime(device, ast, cache=cache)
                if isinstance(rt, VibeJitVKProgram) and getattr(rt, "prg_uop", None) is None:
                    preopt = _PRG_KEY_TO_PREOPT_AST.get(ast.key)
                    ren = _PRG_KEY_TO_RENDERER.get(ast.key) or Device[device].renderer
                    rt.attach_metadata(
                        prg_uop=ast,
                        preopt_ast=preopt,
                        renderer=ren,
                        is_search_candidate=(not cache),
                    )
                return rt

            tg_realize.lower_and_compile = _vibejit_lac  # type: ignore[assignment]
            tg_realize.get_runtime = _vibejit_get_runtime  # type: ignore[assignment]

            # 3. Hook run_linear for Automatic Megakernel compilation & execution!
            orig_run_linear = tg_realize.run_linear

            def _build_megakernel_plan(linear: Any, var_vals: Dict[str, int]) -> Dict[int, CompiledMegakernel]:
                hw = get_hardware_profile()
                lib = _get_lib()
                agent_on = os.environ.get("VIBEJIT_AGENT", "0") == "1"
                cache = VibeJitCache()
                subkernels: List[Optional[SubKernelInfo]] = []
                for idx, call in enumerate(linear.src):
                    ast = call.src[0] if call.src else None
                    if ast is None or ast.op is not _Ops.PROGRAM:
                        subkernels.append(None)
                        continue
                    dev_raw = call.src[1].device if len(call.src) > 1 else ""
                    dev_name = dev_raw if isinstance(dev_raw, str) else (dev_raw[0] if dev_raw else "")
                    if not dev_name.upper().startswith("VIBEJIT-VK"):
                        subkernels.append(None)
                        continue
                    pinfo = ast.arg
                    if getattr(pinfo, "vars", ()):
                        subkernels.append(None)
                        continue
                    try:
                        gs_raw, ls_raw = pinfo.launch_dims(var_vals)
                        gws = (
                            int(gs_raw[0]),
                            int(gs_raw[1]) if len(gs_raw) > 1 else 1,
                            int(gs_raw[2]) if len(gs_raw) > 2 else 1,
                        )
                    except Exception:
                        subkernels.append(None)
                        continue

                    # Prefer already-tuned Slang source if available, else Ops.SOURCE.
                    # Never swallow a GLSL / xmx_* coopmat winner into a scalar Slang megakernel!
                    # For non-CoopMat agent-tuned GLSL kernels when agent=1, keep orig_src Slang as the
                    # semantic spec so `mega-agent` can fuse multi-stage norm/softmax pipelines across barriers!
                    prog_key = ast.key.hex()[:16]
                    src_txt = ""
                    orig_slang_txt = ""
                    orig_gws = gws
                    is_tuned_glsl = False
                    live_refs = _LIVE_PROGRAMS_BY_KEY.get(prog_key, [])
                    for ref in live_refs:
                        p = ref()
                        if p is not None and p.src:
                            src_txt = p.src
                            orig_slang_txt = p.orig_src or ""
                            gws = p.override_gws_map.get(gws, gws)
                            break
                    if not src_txt:
                        cached_best = cache.get_best_for_prog(prog_key, gws)
                        if cached_best is not None and cached_best[1].get("best_src"):
                            src_txt = str(cached_best[1]["best_src"])
                            bg = cached_best[1].get("best_gws")
                            if bg and len(bg) == 3:
                                gws = (int(bg[0]), int(bg[1]), int(bg[2]))
                    if not orig_slang_txt:
                        for s in ast.src:
                            if s.op is _Ops.SOURCE and s.arg:
                                orig_slang_txt = str(s.arg)
                                break
                    if not src_txt:
                        src_txt = orig_slang_txt

                    if src_txt.lstrip().startswith("#version "):
                        if "GL_KHR_cooperative_matrix" in src_txt or not agent_on or not orig_slang_txt:
                            subkernels.append(None)
                            continue
                        src_txt = orig_slang_txt
                        gws = orig_gws
                        is_tuned_glsl = True

                    parsed = parse_slang_kernel(src_txt)
                    if parsed is None:
                        subkernels.append(None)
                        continue
                    buf_decls, shared_decls, lws, body = parsed
                    call_args = tg_realize.get_call_arg_uops(call)
                    glob_indices = tuple(getattr(pinfo, "globals", range(len(call_args))))
                    buf_uops = tuple(call_args[gi] for gi in glob_indices if gi < len(call_args))
                    # Map outs/ins (indices into call_args) -> local indices into buf_uops
                    g_to_local = {gi: li for li, gi in enumerate(glob_indices)}
                    out_slots = tuple(g_to_local[o] for o in getattr(pinfo, "outs", (0,)) if o in g_to_local)
                    in_slots = tuple(g_to_local[i] for i in getattr(pinfo, "ins", ()) if i in g_to_local)
                    prof = GLOBAL_PROFILER.profiles.get(prog_key)
                    if prof is not None:
                        est_us = prof.avg_us
                    else:
                        # Unprofiled kernel (e.g. eval_step): NEVER pretend it's 0us!
                        n_wgs_est = max(1, gws[0] * gws[1] * gws[2])
                        flops_est = 0.0
                        mem_est = 0.0
                        sink_u = ast.src[0] if ast.src else None
                        est_obj = getattr(getattr(sink_u, "arg", None), "estimates", None) if sink_u is not None else None
                        if est_obj is not None:
                            try:
                                flops_est = float(_sym_infer(est_obj.ops, {}))
                                mem_est = float(_sym_infer(est_obj.mem, {}))
                            except Exception:
                                pass
                        if n_wgs_est > 256 or flops_est > 5e6 or mem_est > 4e6:
                            est_us = 9999.0
                        else:
                            est_us = 50.0

                    subkernels.append(SubKernelInfo(
                        call_idx=idx,
                        name=re.sub(r"\x1b\[[0-9;]*m", "", str(getattr(pinfo, "name", f"k{idx}"))),
                        prog_key=prog_key,
                        slang_src=src_txt,
                        gws=gws,
                        lws=lws,
                        buf_uops=buf_uops,
                        out_slots=out_slots,
                        in_slots=in_slots,
                        has_wg_barrier=("GroupMemoryBarrierWithGroupSync" in body),
                        slm_bytes=_estimate_slm_bytes(shared_decls),
                        buf_decls=buf_decls,
                        shared_decls=shared_decls,
                        body=body,
                        est_us=est_us,
                        is_tuned_glsl=is_tuned_glsl,
                    ))

                regions = partition_into_megakernels(
                    subkernels,
                    allow_persistent=True,
                    max_persistent_stage_us=150.0,
                    max_persistent_wgs_per_stage=256,
                    agent_fusion_mode=agent_on,
                )
                plan: Dict[int, CompiledMegakernel] = {}
                n_cached_active = 0
                n_cached_skip = 0
                n_new = 0
                for reg in regions:
                    sub_sigs = [
                        (sk.prog_key, list(sk.gws), list(sk.lws), hashlib.sha256(sk.slang_src.encode("utf-8")).hexdigest()[:16])
                        for w in reg.waves for sk in w
                    ]
                    msig = megakernel_fingerprint(hw.device_name, hw.default_subgroup_size, reg.kind, reg.wg_x, sub_sigs)
                    cached_mk = cache.get_megakernel(msig)
                    if cached_mk is not None:
                        cmeta, cspv = cached_mk
                        # If VIBEJIT_AGENT=1 and a previously skipped persistent region with dead internal
                        # buffers has never tried agent cross-stage fusion yet, let it try ONCE!
                        retry_with_agent = (
                            agent_on
                            and reg.kind == "persistent"
                            and bool(reg.internal_buf_indices)
                            and not cmeta.get("active")
                            and not cmeta.get("agent_tried", False)
                        )
                        if not retry_with_agent:
                            if not cmeta.get("active"):
                                n_cached_skip += 1
                                continue
                            if cspv is not None:
                                dg = cmeta.get("dispatch_gws") or [1, 1, 1]
                                mk = CompiledMegakernel(
                                    region=reg,
                                    lib=lib,
                                    slang_src="",
                                    spv_bytes=cspv,
                                    dispatch_gws=(int(dg[0]), int(dg[1]), int(dg[2])),
                                    uses_sync_buf=bool(cmeta.get("uses_sync_buf", False)),
                                    subgroup_size=int(cmeta.get("subgroup_size", hw.default_subgroup_size)),
                                )
                                mk.verified = True
                                mk.active = True
                                mk.unfused_us = float(cmeta.get("unfused_us", 0.0))
                                mk.mega_us = float(cmeta.get("mega_us", 0.0))
                                mk.max_abs_err = float(cmeta.get("max_abs_err", 0.0))
                                mk.agent_tried = bool(cmeta.get("agent_tried", False))
                                mk.agent_fused = bool(cmeta.get("agent_fused", False))
                                mk.winner_label = str(cmeta.get("winner", "deterministic"))
                                mk.cache_sig = msig
                                plan[reg.start_idx] = mk
                                n_cached_active += 1
                                continue

                    msrc, mgws, uses_sync = emit_megakernel_slang(reg, persistent_wgs=hw.max_persistent_wgs)
                    ok, spv, _err, _cms = compile_slang_to_spv(msrc)
                    if not ok:
                        cache.put_megakernel(msig, {"active": False, "verified": False, "error": "compile_fail"})
                        continue
                    mk = CompiledMegakernel(
                        region=reg,
                        lib=lib,
                        slang_src=msrc,
                        spv_bytes=spv,
                        dispatch_gws=mgws,
                        uses_sync_buf=uses_sync,
                        subgroup_size=hw.default_subgroup_size,
                    )
                    mk.cache_sig = msig
                    plan[reg.start_idx] = mk
                    n_new += 1
                if os.environ.get("VIBEJIT_TUI", "1") != "0" and (plan or n_cached_skip):
                    n_orig = len(linear.src)
                    n_fused_calls = sum(mk.region.end_idx - mk.region.start_idx for mk in plan.values())
                    import sys as _sys
                    _sys.stderr.write(
                        f"[VIBEJIT] megakernels | {n_orig} calls -> {len(plan)} active/pending "
                        f"(cached={n_cached_active} active + {n_cached_skip} skipped, new={n_new}, covering {n_fused_calls}/{n_orig} calls)\n"
                    )
                    _sys.stderr.flush()
                return plan

            def _vibejit_run_linear(
                linear: Any,
                var_vals: Optional[Dict[str, int]] = None,
                input_uops: Any = (),
                update_stats: bool = True,
                jit: bool = False,
                wait: bool = False,
            ):
                # Activate megakernels automatically once per-kernel profiling/tuning finishes (steady-state!)
                if GLOBAL_PROFILER.phase != GLOBAL_PROFILER.PHASE_RUNNING or len(linear.src) < 4:
                    return orig_run_linear(linear, var_vals, input_uops, update_stats=update_stats, jit=jit, wait=wait)

                inputs = list(input_uops)
                if not jit:
                    linear = tg_realize.link_linear(
                        tg_realize.compile_linear(linear, validate=tg_realize.VALIDATE_WITH_CPU, input_uops=inputs)
                    )
                vv = var_vals or {}
                plan = _MEGA_PLANS_BY_LINEAR.get(linear.key)
                if plan is None:
                    plan = _build_megakernel_plan(linear, vv)
                    _MEGA_PLANS_BY_LINEAR[linear.key] = plan

                if not plan:
                    return orig_run_linear(linear, vv, tuple(inputs), update_stats=update_stats, jit=True, wait=wait)

                ctx = tg_realize.ExecContext(vv, tuple(inputs), update_stats, jit, wait or tg_realize.DEBUG >= 2)
                idx = 0
                n_calls = len(linear.src)
                while idx < n_calls:
                    mk = plan.get(idx)
                    if mk is not None:
                        # Resolve unified buffer UOps -> live GPU pointers
                        resolved_ptrs: List[int] = []
                        can_run = True
                        for bu in mk.region.unified_buf_uops:
                            rb = tg_realize._resolve(bu, ctx.input_uops)
                            try:
                                buf_obj = rb.buffer.ensure_allocated()
                                dev_str = buf_obj.device if isinstance(buf_obj.device, str) else buf_obj.device[0]
                                resolved_ptrs.append(int(buf_obj.get_buf(dev_str)))
                            except Exception:
                                can_run = False
                                break

                        if can_run and not mk.verified and mk.unfused_us == 0.0:
                            def _run_unfused_slice() -> float:
                                tot_us = 0.0
                                for si in range(mk.region.start_idx, mk.region.end_idx):
                                    sc = linear.src[si]
                                    s_ctx = tg_realize.ExecContext(vv, tuple(inputs), False, True, True)
                                    ets = tg_realize.pm_exec.rewrite(sc, s_ctx) or []
                                    for et in ets:
                                        if et is not None:
                                            tot_us += float(et) * 1e6
                                return tot_us

                            global _MEGA_AGENT_BUDGET_USED
                            allow_mk_agent = _MEGA_AGENT_BUDGET_USED < _MEGA_AGENT_MAX_REGIONS
                            mk.verify_and_benchmark(resolved_ptrs, _run_unfused_slice, _BUF_SIZES, allow_agent=allow_mk_agent)
                            if mk.agent_tried:
                                _MEGA_AGENT_BUDGET_USED += 1
                            if mk.cache_sig:
                                VibeJitCache().put_megakernel(
                                    mk.cache_sig,
                                    {
                                        "name": mk.region.region_id,
                                        "kind": mk.region.kind,
                                        "active": bool(mk.active),
                                        "verified": bool(mk.verified),
                                        "unfused_us": round(mk.unfused_us, 3),
                                        "mega_us": round(mk.mega_us, 3),
                                        "max_abs_err": mk.max_abs_err,
                                        "dispatch_gws": list(mk.dispatch_gws),
                                        "uses_sync_buf": bool(mk.uses_sync_buf),
                                        "subgroup_size": int(mk.subgroup_size),
                                        "agent_tried": bool(mk.agent_tried),
                                        "agent_fused": bool(mk.agent_fused),
                                        "winner": mk.winner_label,
                                    },
                                    spv_bytes=mk.spv if mk.active else None,
                                )
                            # Golden outputs are already in buffers after verify_and_benchmark!
                            idx = mk.region.end_idx
                            continue

                        if can_run and mk.active:
                            mk.dispatch(resolved_ptrs, measure=1 if ctx.wait else 0)
                            idx = mk.region.end_idx
                            continue

                        # Fallback: execute unfused slice if megakernel wasn't faster or failed verify
                        for si in range(mk.region.start_idx, mk.region.end_idx):
                            sc = linear.src[si]
                            tg_realize.track_stats(ctx, sc, tg_realize.perf_counter_us(), tg_realize.pm_exec.rewrite(sc, ctx))
                        idx = mk.region.end_idx
                        continue

                    call = linear.src[idx]
                    tg_realize.track_stats(ctx, call, tg_realize.perf_counter_us(), tg_realize.pm_exec.rewrite(call, ctx))
                    idx += 1

            tg_realize.run_linear = _vibejit_run_linear  # type: ignore[assignment]
            try:
                import tinygrad.engine.jit as tg_jit
                tg_jit.run_linear = _vibejit_run_linear  # type: ignore[assignment]
            except Exception:
                pass
            try:
                import tinygrad.tensor as tg_tensor
                tg_tensor.run_linear = _vibejit_run_linear  # type: ignore[assignment]
            except Exception:
                pass
            tg_realize._vibejit_v2_patched = True  # type: ignore[attr-defined]
    except Exception:
        pass
    return True
