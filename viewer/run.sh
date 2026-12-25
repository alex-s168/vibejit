#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/target/release/loopnest-viewer"

# Resolve ELF64 Wayland/X11/OpenGL runtime libs on NixOS (skipping 32-bit multilib paths)
EXTRA_LD="$(python3 - <<'PY'
import glob, os
def is_elf64(p):
    try:
        with open(p, 'rb') as f:
            b = f.read(5)
            return b[:4] == b'\x7fELF' and b[4] == 2
    except OSError:
        return False
pats = [
    '/nix/store/*-libglvnd-*/lib/libGL.so.1',
    '/nix/store/*-wayland-1.*/lib/libwayland-client.so.0',
    '/nix/store/*-libxkbcommon-*/lib/libxkbcommon.so.0',
    '/nix/store/*-libx11-*/lib/libX11.so.6',
    '/nix/store/*-libxcursor-*/lib/libXcursor.so.1',
    '/nix/store/*-libxi-*/lib/libXi.so.6',
    '/nix/store/*-libxrandr-*/lib/libXrandr.so.2',
]
dirs = []
if os.path.isdir('/run/opengl-driver/lib'):
    dirs.append('/run/opengl-driver/lib')
for pat in pats:
    for p in sorted(glob.glob(pat)):
        if is_elf64(p):
            d = os.path.dirname(p)
            if d not in dirs:
                dirs.append(d)
            break
print(':'.join(dirs))
PY
)"

if [[ -n "$EXTRA_LD" ]]; then
  export LD_LIBRARY_PATH="$EXTRA_LD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$BIN" "$@"
