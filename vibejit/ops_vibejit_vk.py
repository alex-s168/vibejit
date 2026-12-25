"""
Native Vulkan 1.3 `tinygrad` Device (`DEV=VIBEJIT-VK`) backed directly by vibejit:
  - In-process `build/libvibejit_vk.so` (Intel Arc B580 / Xe2 / Mesa ANV)
  - Real `VibeJitVKRenderer` lowering tinygrad UOps -> GLSL 460 compute shaders
  - SHA-256 cached GLSL -> SPIR-V compiler (zero OpenCL, zero Dawn/Tint!)
  - Native LoopNest + DeepSeek V4.1 Flash 1214 optimizer using hardware GPU timestamps
    and `VK_EXT_subgroup_size_control` (SIMD16/32) — NO tinygrad beam_search!
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from openrouter_agent import (
    ALLOWED_MODEL,
    HARD_BUDGET_USD,
    _extract_glsl,
    _extract_json,
    _load_tricks_doc,
    apply_glsl_patches,
    call_openrouter,
    load_budget,
)
from slang_backend import compile_slang_to_spv
from .cache import VibeJitCache, kernel_fingerprint
from .loopstack_extract import extract_loopstack_ir
from .optimizer_hook import _export_live_result, _print_config_banner, maybe_launch_viewer
from .tui import VibeJitTUI

_LIB: Optional[ctypes.CDLL] = None
_SPV_TO_SLANG: dict[str, str] = {}


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib_path = Path(os.environ.get("VIBEJIT_VK_LIB", ROOT / "build" / "libvibejit_vk.so"))
    if not lib_path.exists():
        # Auto-compile in writable build dir if running from Nix store
        build_dir = Path.cwd() / ".vibejit" / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        out_so = build_dir / "libvibejit_vk.so"
        if not out_so.exists():
            import subprocess
            c_src = ROOT / "src" / "vk_lib.c"
            cmd = ["clang", "-O2", "-shared", "-fPIC", str(c_src), "-lvulkan", "-lm", "-o", str(out_so)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to build libvibejit_vk.so: {proc.stderr[:400]}")
        lib_path = out_so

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


def _make_classes():
    """Construct tinygrad-compatible VibeJitVK classes at module scope for multiprocessing pickling."""
    from tinygrad.device import Allocator, Compiled, Compiler
    from tinygrad.dtype import dtypes
    from tinygrad.renderer.cstyle import CStyleLanguage, base_rewrite
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat

    return Allocator, Compiled, Compiler, dtypes, CStyleLanguage, base_rewrite, Ops, PatternMatcher, UOp, UPat


try:
    _Allocator, _Compiled, _Compiler, _dtypes, _CStyleLanguage, _base_rewrite, _Ops, _PatternMatcher, _UOp, _UPat = _make_classes()
    _HAS_TINYGRAD = True
except ImportError:
    _HAS_TINYGRAD = False


def build_vk_device_class():
    if not _HAS_TINYGRAD:
        raise RuntimeError("tinygrad is not installed in this Python environment")
    return VibeJitVKDevice


if _HAS_TINYGRAD:
    class VibeJitVKAllocator(_Allocator):
        def _alloc(self, size: int, options: Any = None) -> int:
            lib = _get_lib()
            ptr = lib.vj_alloc(max(16, int(size)))
            if not ptr:
                raise MemoryError(f"vj_alloc({size}) failed")
            return int(ptr)

        def _free(self, opaque: int, options: Any = None) -> None:
            _get_lib().vj_free(ctypes.c_void_p(opaque))

        def _offset(self, buf: int, size: int, offset: int) -> int:
            ptr = _get_lib().vj_offset(ctypes.c_void_p(buf), int(size), int(offset))
            if not ptr:
                raise MemoryError("vj_offset failed")
            return int(ptr)

        def _copyin(self, dest: int, src: memoryview) -> None:
            buf = (ctypes.c_char * src.nbytes).from_buffer(src)
            rc = _get_lib().vj_copyin(ctypes.c_void_p(dest), buf, src.nbytes, 0)
            if rc != 0:
                raise RuntimeError("vj_copyin failed")

        def _copyout(self, dest: memoryview, src: int) -> None:
            buf = (ctypes.c_char * dest.nbytes).from_buffer(dest)
            rc = _get_lib().vj_copyout(ctypes.c_void_p(src), buf, dest.nbytes, 0)
            if rc != 0:
                raise RuntimeError("vj_copyout failed")

    class VibeJitVKCompiler(_Compiler):
        def __init__(self) -> None:
            super().__init__("compile_vibejit_vk")

        def compile(self, src: str) -> bytes:
            with tempfile.TemporaryDirectory(prefix="vj_spv_") as td:
                spv_p = Path(td) / "k.spv"
                ok, err, _cms = compile_slang_to_spv(src, spv_p)
                if not ok:
                    raise RuntimeError(f"Slang compile failed:\n{err}")
                spv_bytes = spv_p.read_bytes()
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
            t = self.type_map.get(u.dtype, "float")
            return f"{t}({val})"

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

            decls: list[str] = []
            for bi, (name, (u, _)) in enumerate(bufs):
                dt = u.dtype.scalar() if hasattr(u.dtype, "scalar") else u.dtype
                t = self.type_map.get(dt, "float")
                decls.append(f"[[vk::binding({bi}, 0)]] RWStructuredBuffer<{t}> {name};")

            shared_lines = [ln.replace("shared ", "groupshared ") for ln in kernel if "shared " in ln or "groupshared " in ln]
            body_lines = [ln for ln in kernel if "shared " not in ln and "groupshared " not in ln]

            lines = [
                "static const float INFINITY = asfloat(0x7f800000u);",
                "static const float NAN = asfloat(0x7fc00000u);",
                *decls,
                *shared_lines,
                '[shader("compute")]',
                f"[numthreads({local_size[0]}, {local_size[1]}, {local_size[2]})]",
                "void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {",
                *body_lines,
                "}",
            ]
            return "\n".join(lines) + "\n"

    class VibeJitVKProgram:
        """Executes SPIR-V on Intel Arc B580 via libvibejit_vk.so + runs vibejit's own Xe2 optimizer!"""

        def __init__(self, dev: Any, obj: Any) -> None:
            self.dev = dev
            self.name = getattr(obj, "name", "vk_kernel")
            self.spv = obj.lib if hasattr(obj, "lib") else bytes(obj)
            spv_hash = hashlib.sha256(self.spv).hexdigest()[:24]
            self.src = _SPV_TO_SLANG.get(spv_hash, "")
            self.lib = _get_lib()
            self.pipe = None
            self.nbufs = -1
            self.subgroup_size = 32
            self._opt_done = False

        def _ensure_pipe(self, nbufs: int, sg: int = 32) -> None:
            if self.pipe is not None and self.nbufs == nbufs and self.subgroup_size == sg:
                return
            if self.pipe is not None:
                self.lib.vj_pipe_destroy(self.pipe)
            spv_buf = ctypes.create_string_buffer(self.spv, len(self.spv))
            self.pipe = self.lib.vj_pipe_create(spv_buf, len(self.spv), nbufs, 0, sg)
            if not self.pipe:
                raise RuntimeError(f"vj_pipe_create failed for {self.name}")
            self.nbufs = nbufs
            self.subgroup_size = sg

        def _dispatch(self, rawbufs: List[int], gws: Tuple[int, int, int], measure: int = 0) -> float:
            nbufs = len(rawbufs)
            self._ensure_pipe(nbufs, self.subgroup_size)
            arr = (ctypes.c_void_p * max(1, nbufs))(*[ctypes.c_void_p(b) for b in rawbufs])
            return float(self.lib.vj_dispatch(self.pipe, arr, nbufs, None, 0, gws[0], gws[1], gws[2], measure))

        def __call__(self, *bufs: int, global_size=(1, 1, 1), local_size=(1, 1, 1), vals=(), wait: bool = False, timeout: Any = None):
            gws = (int(global_size[0]), int(global_size[1]) if len(global_size) > 1 else 1, int(global_size[2]) if len(global_size) > 2 else 1)
            if not self._opt_done and self.src:
                self._opt_done = True
                self._maybe_optimize(list(bufs), gws)
            t_us = self._dispatch(list(bufs), gws, measure=1 if wait else 0)
            return t_us * 1e-6 if wait else None

        def _maybe_optimize(self, rawbufs: List[int], gws: Tuple[int, int, int]) -> None:
            _print_config_banner()
            maybe_launch_viewer()
            do_auto = os.environ.get("VIBEJIT_AUTO", "1") != "0"
            do_agent = os.environ.get("VIBEJIT_AGENT", "0") == "1"
            if not do_auto and not do_agent:
                return

            cache = VibeJitCache()
            k_name = "vk_" + hashlib.sha256((self.src or self.name).encode("utf-8")).hexdigest()[:6]
            agent_rounds = int(os.environ.get("VIBEJIT_AGENT_ROUNDS", "2")) if do_agent else 0
            mode_sig = f"native_vk_slang|auto={int(do_auto)}|agent={int(do_agent)}|rounds={agent_rounds}"
            key = kernel_fingerprint(self.src, gws, (self.subgroup_size,), name=k_name, dtype_sig=mode_sig)
            tui_enabled = os.environ.get("VIBEJIT_TUI", "1") != "0"

            hit = cache.get(key)
            if hit and hit.get("ok"):
                self.subgroup_size = int(hit.get("subgroup_size", 32))
                spv_cache_file = cache.cache_dir / f"{key}.spv"
                if spv_cache_file.exists():
                    self.spv = spv_cache_file.read_bytes()
                    self.pipe = None
                if tui_enabled:
                    t = VibeJitTUI(k_name, 1, HARD_BUDGET_USD, enabled=True)
                    t.best_us = hit.get("best_us")
                    t.total_cost_usd = load_budget().get("spent_usd", 0.0)
                    t.finish(hit.get("winner", "cache"), hit.get("speedup", 1.0), cache_hit=True)
                return

            min_agent_us = float(os.environ.get("VIBEJIT_MIN_US", "15.0"))
            # Time baseline on real B580 hardware timestamps
            self.subgroup_size = 32
            base_us = self._dispatch(rawbufs, gws, measure=1)
            run_agent_here = do_agent and base_us >= min_agent_us and bool(self.src)
            planned_agent = agent_rounds if run_agent_here else 0

            tui = VibeJitTUI(k_name, (2 if do_auto else 1) + planned_agent, HARD_BUDGET_USD, enabled=tui_enabled)
            tui.total_cost_usd = load_budget().get("spent_usd", 0.0)
            tui.update("base_sg32", True, base_us)

            best_us = base_us
            best_sg = 32
            best_spv = self.spv
            best_src = self.src
            winner = "base_sg32"
            trials: List[dict] = [{"stage": "base_sg32", "time_us": round(base_us, 3), "ok": True}]

            # Stage A: Sweep real Xe2 VK_EXT_subgroup_size_control (SIMD16 vs SIMD32)
            if do_auto:
                self.subgroup_size = 16
                sg16_us = self._dispatch(rawbufs, gws, measure=1)
                is_best = 0 < sg16_us < best_us
                trials.append({"stage": "sg16", "time_us": round(sg16_us, 3), "ok": sg16_us > 0})
                tui.update("sg16", sg16_us > 0, sg16_us if sg16_us > 0 else None, note="*BEST*" if is_best else "")
                if is_best:
                    best_us = sg16_us
                    best_sg = 16
                    winner = "sg16"
                self.subgroup_size = best_sg

            # Stage B: Expert-guided DeepSeek V4.1 Flash 1214 Slang patch-mode optimizer!
            if run_agent_here and planned_agent > 0:
                tricks = _load_tricks_doc()
                xmx_guide_p = ROOT / "docs" / "xe2_xmx_dpas_guide.md"
                xmx_guide = xmx_guide_p.read_text(encoding="utf-8").strip() if xmx_guide_p.exists() else ""
                sys_prompt = (
                    "You are an expert Intel Xe2 Slang/Vulkan kernel engineer optimizing a native `VIBEJIT-VK` kernel "
                    "compiled via `slangc -target spirv -profile spirv_1_6 -O3` for Intel Arc B580 (BMG-G21, Mesa ANV 26.3.2).\n"
                    "Output:\n"
                    "1. ```json```: {\"hypothesis\": \"1-line Xe2 reason\", \"subgroup_size\": 16 or 32}\n"
                    "2. Incremental SEARCH/REPLACE patch blocks OR a full Slang shader inside ```slang```.\n"
                    "Keep exact `[[vk::binding(i, 0)]]` buffer bindings, entry `main`, and mathematical output!\n"
                    f"\n---\n{tricks}\n\n---\n{xmx_guide}\n"
                )
                import time as _time
                for r in range(1, planned_agent + 1):
                    t0 = _time.time()
                    ir_text, _ = extract_loopstack_ir(k_name, best_src, gws, best_sg)
                    user_msg = (
                        f"Kernel `{k_name}` | Round {r}/{planned_agent} | Best: {best_us:.2f} us (base {base_us:.2f} us) | "
                        f"grid={list(gws)} subgroup={best_sg}\n\n"
                        f"LoopStack IR:\n```\n{ir_text}\n```\n\n"
                        f"Current Slang shader:\n```slang\n{best_src}\n```\n"
                        "Propose a faster, numerically identical Slang optimization for Intel Arc B580 (Xe2)!"
                    )
                    try:
                        text, meta = call_openrouter(
                            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                            model=ALLOWED_MODEL, temperature=0.3, max_tokens=3072,
                        )
                    except Exception as e:
                        tui.update(f"agent-r{r}", False, None, note=str(e)[:28])
                        trials.append({"stage": f"agent-r{r}", "ok": False, "error": str(e)[:120]})
                        break

                    obj = _extract_json(text) or {}
                    hyp = str(obj.get("hypothesis", ""))
                    cand_sg = int(obj.get("subgroup_size") or best_sg)
                    if cand_sg not in (16, 32):
                        cand_sg = best_sg
                    cost = float(meta.get("cost_usd", 0.0))
                    tot_cost = float(meta.get("total_spent_usd", tui.total_cost_usd))

                    patched, _np = apply_glsl_patches(best_src, text)
                    if patched is not None:
                        cand_src = patched
                    else:
                        m = re.search(r"```(?:slang|hlsl|glsl)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
                        cand_src = (m.group(1).strip() + "\n") if (m and "void main" in m.group(1)) else None

                    if not cand_src:
                        tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot_cost, note="no slang block")
                        trials.append({"stage": f"agent-r{r}", "ok": False, "error": "no slang block", "cost_usd": cost})
                        continue

                    with tempfile.TemporaryDirectory(prefix="vj_ag_") as td:
                        spv_p = Path(td) / "cand.spv"
                        ok_c, err_c, _cms = compile_slang_to_spv(cand_src, spv_p)
                        if not ok_c:
                            tui.update(f"agent-r{r}", False, None, run_cost_usd=cost, total_cost_usd=tot_cost, note="slangc fail")
                            trials.append({"stage": f"agent-r{r}", "ok": False, "error": err_c[:140], "cost_usd": cost, "hypothesis": hyp})
                            continue
                        cand_spv = spv_p.read_bytes()

                    # Swap candidate pipeline and benchmark on real B580 hardware timestamps
                    old_spv, old_sg = self.spv, self.subgroup_size
                    try:
                        self.spv = cand_spv
                        self.subgroup_size = cand_sg
                        self.pipe = None
                        cand_us = self._dispatch(rawbufs, gws, measure=1)
                        ok_r = cand_us > 0
                    except Exception as e:
                        cand_us = float("inf")
                        ok_r = False
                        trials.append({"stage": f"agent-r{r}", "ok": False, "error": str(e)[:120], "cost_usd": cost, "hypothesis": hyp})

                    is_best = ok_r and cand_us < best_us
                    if ok_r:
                        trials.append({
                            "stage": f"agent-r{r}", "ok": True, "time_us": round(cand_us, 3),
                            "hypothesis": hyp, "cost_usd": cost, "elapsed_s": round(_time.time() - t0, 2),
                        })
                    tui.update(
                        f"agent-r{r}", ok_r, cand_us if ok_r else None,
                        run_cost_usd=cost, total_cost_usd=tot_cost,
                        note="*BEST*" if is_best else hyp[:28],
                    )
                    if is_best:
                        best_us = cand_us
                        best_sg = cand_sg
                        best_spv = cand_spv
                        best_src = cand_src
                        winner = f"agent-r{r}"
                    else:
                        self.spv = old_spv
                        self.subgroup_size = old_sg
                        self.pipe = None

            self.spv = best_spv
            self.subgroup_size = best_sg
            self.src = best_src
            self.pipe = None
            speedup = round(base_us / max(best_us, 1e-6), 3)
            tui.finish(winner, speedup, cache_hit=False)

            try:
                (cache.cache_dir / f"{key}.spv").write_bytes(best_spv)
            except OSError:
                pass
            final_ir, final_sched = extract_loopstack_ir(k_name, best_src, gws, best_sg)
            entry = {
                "ok": True,
                "name": k_name,
                "key": key,
                "base_us": round(base_us, 3),
                "best_us": round(best_us, 3),
                "speedup": speedup,
                "subgroup_size": best_sg,
                "winner": winner,
                "best_gws": list(gws),
                "best_lws": final_sched.get("workgroup_size"),
                "best_src": best_src,
                "loopstack_ir": final_ir,
                "run_cost_usd": round(tui.run_cost_usd, 8),
                "trials": trials,
            }
            cache.put(key, entry)
            _export_live_result(k_name, entry)

        def __del__(self) -> None:
            if getattr(self, "pipe", None) is not None:
                try:
                    self.lib.vj_pipe_destroy(self.pipe)
                except Exception:
                    pass

    class VibeJitVKDevice(_Compiled):
        def __init__(self, device: str) -> None:
            _get_lib()
            super().__init__(
                device,
                VibeJitVKAllocator(self),
                [VibeJitVKRenderer],
                VibeJitVKProgram,
            )
