# vibejit

Incremental, cached auto-explore + LLM-guided kernel optimizer (LoopStack IR + Vulkan 1.3 / Slang / Xe2 XMX DPAS) with a drop-in `DEV=VIBEJIT-CL` backend for **tinygrad** (`@TinyJit`, inference & training) and a live Rust `egui` optimization viewer.

> **Recommended model:** `deepseek/deepseek-v4.1-flash-1214` (OpenRouter) — fast, ~\$0.05/1M input & \$0.32/1M output (\$0.002/1M cached). Our full 9-kernel Llama-3 + XMX DPAS runs cost **< \$0.05 total**.

---

## Use in your project's `flake.nix`

Add `vibejit` as a flake input and include it in your `devShell` (or `PYTHONPATH`) instead of vanilla `python3Packages.tinygrad`:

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
      py = pkgs.python3.withPackages (ps: with ps; [
        numpy
        # tinygrad comes from your fork with the 2-line hook in vibejit/README.md
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          py
          pkgs.shader-slang
          pkgs.shaderc
          pkgs.vulkan-loader
          vibejit.packages.${system}.viewer
        ];
        shellHook = ''
          export PYTHONPATH="${vibejit}:$PYTHONPATH"
        '';
      };
    };
}
```

Then drop this zero-fork monkey-patch at the top of your script (no tinygrad fork needed):

```python
import tinygrad.codegen.opt.search as tg_search
from vibejit import is_vibejit_enabled, register_vibejit_device, vibejit_beam_replacement

if is_vibejit_enabled():
    register_vibejit_device()
    tg_search.beam_search = lambda s, rawbufs, var_vals, amt, allow_test_size=True, disable_cache=0: \
        vibejit_beam_replacement(s, rawbufs, amt, allow_test_size, disable_cache, var_vals=var_vals)
```

---

## Env vars for tinygrad

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."   # required when VIBEJIT_AGENT=1
export VIBEJIT_BUDGET_USD=1.00             # spend cap in USD (default: 1.00)
export DEV=VIBEJIT-CL                      # enable vibejit instead of BEAM
export BEAM=1                              # triggers tinygrad's beam_search() hook
export VIBEJIT_AUTO=1                      # fast workgroup/schedule sweep (default: 1)
export VIBEJIT_AGENT=1                     # incremental LLM rewrites (default: 0)
export VIBEJIT_TUI=1                       # stderr progress bar, sparkline, cost (default: 1)
export VIBEJIT_VIEWER=1                    # auto-open the Rust egui viewer (default: 0)
```

---

## Quick CLI (standalone)

```bash
python3 run.py probe           # inspect GPU & XMX cooperative matrix shapes
python3 run.py verify          # verify all 9 Llama-3 kernels
python3 run.py explore         # automated LoopNest sweep
python3 run.py agent           # DeepSeek V4.1 Flash 1214 optimization loop
python3 src/slang_kernels.py   # Slang v2026 -> SPIR-V 1.6 kernels
python3 src/q4_gemv.py         # Q4_0 dequant-fused GEMV
python3 src/megakernel.py      # 1-dispatch persistent decode megakernel
./viewer/run.sh                # launch Rust egui optimization graph viewer
```
