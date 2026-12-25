# vibejit

Native **Vulkan 1.3 + Slang + LoopStack IR** optimizer and `tinygrad` device (`DEV=VIBEJIT-VK`), with automated Xe2 subgroup tuning (`VK_EXT_subgroup_size_control`), incremental **DeepSeek V4.1 Flash 1214** agent optimization, a persistent SHA-256 cache, a single-line `stderr` TUI, and a Nix-built Rust `egui` optimization graph viewer.

> **Recommended model:** `deepseek/deepseek-v4.1-flash-1214` (OpenRouter) — fast, ~\$0.05/1M input & \$0.32/1M output (\$0.002/1M cached).

---

## Architecture

```text
runtime/vk_lib.c        In-process Vulkan 1.3 runtime (libvibejit_vk.so, GPU timestamps, SIMD16/32)
vibejit/ir.py           Unified LoopStackIR + LoopNestSchedule (tile, vec, slm, fusion, buffer_plan, xmx)
vibejit/compiler.py     SHA-256 cached Slang -> SPIR-V 1.6 compiler (Nix-store safe)
vibejit/agent.py        Locked DeepSeek V4.1 Flash 1214 client + SEARCH/REPLACE patch mode
vibejit/optimizer.py    Unified auto (SIMD16/32) + agent optimizer + TUI + viewer export
vibejit/device.py       Native DEV=VIBEJIT-VK tinygrad Device (Slang emitter, zero CL/Dawn)
vibejit/cache.py        Persistent kernel + SPIR-V cache
vibejit/tui.py          Single-line persistent stderr TUI
viewer/                 Rust egui optimization graph viewer (built via flake.nix)
docs/                   Xe2 hardware optimization guides (prompt-cached)
```

---

## Use in your project's `flake.nix`

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    vibejit.url = "github:alex-s168/vibejit";
  };

  outputs = { self, nixpkgs, vibejit }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.shader-slang
          pkgs.vulkan-loader
          vibejit.packages.${system}.vk-lib
          vibejit.packages.${system}.viewer
          (pkgs.python3.withPackages (ps: with ps; [ tinygrad numpy ]))
        ];
        shellHook = ''
          export PYTHONPATH="${vibejit}:$PYTHONPATH"
          export VIBEJIT_VK_LIB="${vibejit.packages.${system}.vk-lib}/lib/libvibejit_vk.so"
          export DEV=VIBEJIT-VK
        '';
      };
    };
}
```

At the top of your Python script:

```python
from vibejit import register_vibejit_device
register_vibejit_device()
```

---

## Env vars

```bash
export DEV=VIBEJIT-VK                      # native Vulkan 1.3 + Slang tinygrad device
export OPENROUTER_API_KEY="sk-or-v1-..."   # required when VIBEJIT_AGENT=1
export VIBEJIT_BUDGET_USD=1.00             # spend cap in USD (default: 1.00)
export VIBEJIT_AUTO=1                      # SIMD16/32 auto-sweep (default: 1)
export VIBEJIT_AGENT=1                     # DeepSeek V4.1 Flash 1214 rewrites (default: 0)
export VIBEJIT_AGENT_ROUNDS=1              # rounds per heavy kernel (default: 1)
export VIBEJIT_MIN_US=15.0                 # skip agent on kernels faster than this (default: 15 us)
export VIBEJIT_TUI=1                       # single-line stderr TUI (default: 1)
export VIBEJIT_VIEWER=1                    # auto-launch loopnest-viewer (default: 0)
export VIBEJIT_VERBOSE=0                   # show cache hits in stderr (default: 0)
```
