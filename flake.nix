{
  description = "LoopNest-Xe2: LoopStack IR + Slang/Vulkan Xe2 optimizer + Rust egui viewer + VIBEJIT-CL tinygrad hook";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      pythonEnv = pkgs.python3.withPackages (ps: with ps; [
        numpy
      ]);
      viewerLibs = with pkgs; [
        libGL
        wayland
        libxkbcommon
        xorg.libX11
        xorg.libXcursor
        xorg.libXrandr
        xorg.libXi
      ];
    in {
      devShells.${system}.default = pkgs.mkShell {
        name = "loopnest-xe2";
        packages = with pkgs; [
          clang
          vulkan-headers
          vulkan-loader
          vulkan-tools
          shaderc
          glslang
          spirv-tools
          shader-slang
          pythonEnv
          rustc
          cargo
          pkg-config
        ] ++ viewerLibs;

        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (viewerLibs ++ [ pkgs.vulkan-loader ]);
        VULKAN_SDK = "${pkgs.vulkan-headers}";
        OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214";

        shellHook = ''
          echo "LoopNest-Xe2 devShell ready (Intel Arc B580 / Mesa ANV / Slang / Vulkan 1.3)"
          echo "  Build runner : clang -O2 src/vk_runner.c -lvulkan -lm -o build/vk_runner"
          echo "  Verify suite : python3 run.py verify"
          echo "  Explore/Agent: python3 run.py explore | agent"
          echo "  Slang test   : python3 src/slang_kernels.py"
          echo "  Q4_0 GEMV    : python3 src/q4_gemv.py"
          echo "  Megakernel   : python3 src/megakernel.py"
          echo "  Viewer       : ./viewer/run.sh"
        '';
      };
    };
}
