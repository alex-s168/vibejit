"""
GPU-agnostic Hardware Probing & Pluggable Hardware Template Loader for vibejit.

Queries the LIVE Vulkan physical device via `libvibejit_vk.so` (`vkGetPhysicalDeviceProperties`,
shared memory limit, max workgroup invocations, subgroup size, extensions) and dynamically loads
an optional vendor/architecture playbook template (e.g. `xe2` template or `generic_vulkan`),
so NO specific GPU model or peak number is hardcoded in the compiler core.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from .compiler import ROOT

_VENDOR_NAMES = {
    0x1002: "AMD",
    0x10DE: "NVIDIA",
    0x8086: "Intel",
    0x106B: "Apple",
    0x13B5: "ARM",
    0x5143: "Qualcomm",
}


@dataclass
class HWProfile:
    device_name: str = "Vulkan 1.3 Compute Device"
    vendor_id: int = 0
    vendor_name: str = "Unknown"
    template_name: str = "generic"
    max_shared_bytes: int = 32768
    max_wg_invocations: int = 256
    default_subgroup_size: int = 32
    has_sg_ctrl: bool = False
    has_coop_matrix: bool = False
    has_fp16: bool = False
    coop_m: int = 0
    coop_n: int = 0
    coop_k: int = 0
    coop_subgroup_size: int = 16
    queue_family: int = 0
    queue_is_compute_only: bool = False
    max_persistent_wgs: int = 16
    subgroup_candidates: List[int] = field(default_factory=lambda: [32])
    template_files: List[Path] = field(default_factory=list)

    def summary_line(self) -> str:
        exts = []
        if self.has_sg_ctrl:
            exts.append(f"sg_ctrl={self.subgroup_candidates}")
        if self.has_coop_matrix:
            if self.coop_m and self.coop_n and self.coop_k:
                exts.append(f"coop_matrix({self.coop_m}x{self.coop_n}x{self.coop_k})")
            else:
                exts.append("coop_matrix")
        if self.has_fp16:
            exts.append("fp16")
        ext_s = ",".join(exts) if exts else "core-vk1.3"
        return (
            f"{self.device_name} (vendor={self.vendor_name}, template={self.template_name}, "
            f"slm={self.max_shared_bytes // 1024}KB, max_wg={self.max_wg_invocations}, "
            f"sg={self.default_subgroup_size}, {ext_s})"
        )

    def load_template_text(self) -> str:
        parts: List[str] = []
        for p in self.template_files:
            if p.exists():
                try:
                    parts.append(p.read_text(encoding="utf-8").strip())
                except OSError:
                    pass
        return "\n\n---\n".join(parts)


_CACHED_HW: Optional[HWProfile] = None


def _resolve_template(device_name: str, vendor_id: int) -> tuple[str, List[Path]]:
    """Resolve hardware playbook template from `VIBEJIT_HW_TEMPLATE` or live Vulkan device identity."""
    override = os.environ.get("VIBEJIT_HW_TEMPLATE", "auto").strip()
    if override and override.lower() != "auto":
        # Allow direct path to a custom markdown template file
        custom = Path(override)
        if custom.exists():
            return custom.stem, [custom]
        name = override.lower()
    else:
        dn = device_name.lower()
        if vendor_id == 0x8086 and any(k in dn for k in ("xe2", "battlemage", "b580", "b570", "bmg", "arc")):
            name = "xe2"
        else:
            name = "generic"

    if name == "xe2":
        files = [ROOT / "docs" / "xe2_b580_tricks.md", ROOT / "docs" / "xe2_xmx_dpas_guide.md"]
        existing = [f for f in files if f.exists()]
        if existing:
            return "xe2", existing

    tpl_dir = ROOT / "docs" / "templates"
    cand = tpl_dir / f"{name}.md"
    if cand.exists():
        return name, [cand]
    gen = tpl_dir / "generic_vulkan.md"
    return "generic", ([gen] if gen.exists() else [])


def probe_hardware(lib: Optional[ctypes.CDLL] = None) -> HWProfile:
    """Query live Vulkan device properties once and return the active `HWProfile`."""
    global _CACHED_HW
    if _CACHED_HW is not None:
        return _CACHED_HW

    dev_name = "Vulkan 1.3 Compute Device"
    vendor_id = 0
    max_slm = 32768
    max_wg = 256
    sg_sz = 32
    has_sg = False
    has_cm = False
    has_f16 = False
    cm_m = cm_n = cm_k = 0
    qf = 0
    qf_compute_only = False

    if lib is not None:
        try:
            raw_name = lib.vj_device_name()
            if raw_name:
                dev_name = raw_name.decode("utf-8", "replace")
        except Exception:
            pass
        for attr, setter in (
            ("vj_vendor_id", "vendor_id"),
            ("vj_max_shared_mem", "max_slm"),
            ("vj_max_wg_invocations", "max_wg"),
            ("vj_subgroup_size", "sg_sz"),
            ("vj_has_sg_ctrl", "has_sg"),
            ("vj_has_coop_matrix", "has_cm"),
            ("vj_has_fp16", "has_f16"),
            ("vj_coop_m", "cm_m"),
            ("vj_coop_n", "cm_n"),
            ("vj_coop_k", "cm_k"),
            ("vj_queue_family", "qf"),
            ("vj_queue_is_compute_only", "qf_compute_only"),
        ):
            if hasattr(lib, attr):
                try:
                    fn = getattr(lib, attr)
                    fn.restype = ctypes.c_uint32 if attr in ("vj_vendor_id", "vj_max_shared_mem", "vj_max_wg_invocations", "vj_subgroup_size", "vj_coop_m", "vj_coop_n", "vj_coop_k", "vj_queue_family") else ctypes.c_int
                    val = int(fn())
                    if setter == "vendor_id": vendor_id = val
                    elif setter == "max_slm" and val > 0: max_slm = val
                    elif setter == "max_wg" and val > 0: max_wg = val
                    elif setter == "sg_sz" and val > 0: sg_sz = val
                    elif setter == "has_sg": has_sg = bool(val)
                    elif setter == "has_cm": has_cm = bool(val)
                    elif setter == "has_f16": has_f16 = bool(val)
                    elif setter == "cm_m": cm_m = val
                    elif setter == "cm_n": cm_n = val
                    elif setter == "cm_k": cm_k = val
                    elif setter == "qf": qf = val
                    elif setter == "qf_compute_only": qf_compute_only = bool(val)
                except Exception:
                    pass

    tpl_name, tpl_files = _resolve_template(dev_name, vendor_id)
    sg_cands = [32, 16] if has_sg else [sg_sz]
    if sg_sz not in sg_cands:
        sg_cands.insert(0, sg_sz)

    default_persist = 20 if tpl_name == "xe2" else 16
    max_persist = int(os.environ.get("VIBEJIT_MEGA_WGS", str(default_persist)))
    coop_sg = 16 if (vendor_id == 0x8086 and has_sg) else sg_sz

    _CACHED_HW = HWProfile(
        device_name=dev_name,
        vendor_id=vendor_id,
        vendor_name=_VENDOR_NAMES.get(vendor_id, f"0x{vendor_id:04x}" if vendor_id else "Unknown"),
        template_name=tpl_name,
        max_shared_bytes=max_slm,
        max_wg_invocations=max_wg,
        default_subgroup_size=sg_sz,
        has_sg_ctrl=has_sg,
        has_coop_matrix=has_cm,
        has_fp16=has_f16,
        coop_m=cm_m,
        coop_n=cm_n,
        coop_k=cm_k,
        coop_subgroup_size=coop_sg,
        queue_family=qf,
        queue_is_compute_only=qf_compute_only,
        max_persistent_wgs=max(1, max_persist),
        subgroup_candidates=sg_cands,
        template_files=tpl_files,
    )
    return _CACHED_HW


def get_hardware_profile() -> HWProfile:
    """Return cached `HWProfile` (probing lazily if needed)."""
    if _CACHED_HW is not None:
        return _CACHED_HW
    return probe_hardware(None)
