#!/usr/bin/env bash
# Build the split bookkeeping variant in its own source/build directory.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
variant=${1:-tiled}
patches=(echo-tiled-bookkeeping)
case "$variant" in
    tiled) ;;
    early) patches+=(echo-early-handoff) ;;
    mask) patches+=(echo-early-handoff echo-hit-mask) ;;
    *) echo "usage: $0 [tiled|early|mask]" >&2; exit 2 ;;
esac
out="$root/.local/echo-$variant"
mkdir -p "$out"
cp -R "$root/vendor/echo/csrc" "$root/vendor/echo/CMakeLists.txt" "$root/vendor/echo/build.sh" "$out/"
for name in "${patches[@]}"; do
    patch --directory="$out" -p1 < "$root/integration/patches/$name.patch"
done
JOBS="${JOBS:-2}" bash "$out/build.sh"
