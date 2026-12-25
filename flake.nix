{
  description = "vibejit: LoopStack IR + Slang/Vulkan Xe2 optimizer + Rust egui viewer + VIBEJIT-VK tinygrad device";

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
      vkLibPkg = pkgs.stdenv.mkDerivation {
        pname = "libvibejit-vk";
        version = "0.1.0";
        src = ./runtime;
        nativeBuildInputs = [ pkgs.clang ];
        buildInputs = [ pkgs.vulkan-headers pkgs.vulkan-loader ];
        buildPhase = ''
          clang -O2 -shared -fPIC \
            -I${pkgs.vulkan-headers}/include \
            vk_lib.c \
            -L${pkgs.vulkan-loader}/lib \
            -Wl,-rpath,${pkgs.vulkan-loader}/lib \
            -lvulkan -lm \
            -o libvibejit_vk.so
        '';
        installPhase = ''
          mkdir -p $out/lib
          cp libvibejit_vk.so $out/lib/
        '';
      };
      viewerPkg = pkgs.rustPlatform.buildRustPackage {
        pname = "loopnest-viewer";
        version = "0.1.0";
        src = ./viewer;
        cargoLock = {
          lockFile = ./viewer/Cargo.lock;
        };
        nativeBuildInputs = [ pkgs.pkg-config pkgs.makeWrapper ];
        buildInputs = viewerLibs;
        postFixup = ''
          wrapProgram $out/bin/loopnest-viewer \
            --prefix LD_LIBRARY_PATH : "${pkgs.lib.makeLibraryPath viewerLibs}"
        '';
      };
    in {
      packages.${system} = {
        viewer = viewerPkg;
        vk-lib = vkLibPkg;
        default = viewerPkg;
      };

      devShells.${system}.default = pkgs.mkShell {
        name = "vibejit";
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
          viewerPkg
          vkLibPkg
        ] ++ viewerLibs;

        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (viewerLibs ++ [ pkgs.vulkan-loader ]);
        VULKAN_SDK = "${pkgs.vulkan-headers}";
        VIBEJIT_VK_LIB = "${vkLibPkg}/lib/libvibejit_vk.so";
        OPENROUTER_MODEL = "deepseek/deepseek-v4.1-flash-1214";

        shellHook = ''
          echo "vibejit devShell ready (Intel Arc B580 / Mesa ANV / Slang / Vulkan 1.3)"
          echo "  vk-lib       : $VIBEJIT_VK_LIB"
          echo "  Viewer       : loopnest-viewer (auto-launched when VIBEJIT_VIEWER=1)"
          echo "  Verify suite : python3 run.py verify"
          echo "  Explore/Agent: python3 run.py explore | agent"
        '';
      };
    };
}
