#!/bin/sh
# Build the Linux x86_64 Vulkan engine package for the release feed.
#
#   tools/packaging/build_vulkan_linux.sh
#   OUT=/path BUILD=/path JOBS=8 tools/packaging/build_vulkan_linux.sh
#
# Run it on a Linux x86_64 box with CMake and a Vulkan SDK (the loader and headers for find_package(Vulkan), and glslc
# on PATH or under $VULKAN_SDK/bin). The package is the Gemma 4 runner, its BUILD.json and the MIT licence.
# The shaders are compiled into the binary, so no shader file ships. The Vulkan loader (libvulkan.so.1) and the driver
# stay the PC's own, like the SYCL package's level-zero runtime: nothing here bundles or patches them. The engine is
# portable SPIR-V (glslc --target-env=vulkan1.1), not code for one card, so the package's arch tag is the descriptive
# vulkan-compute (engine/vulkan/setup_vulkan.py's ARCH_TAG). No minimum driver version is enforced or claimed.
# The package lands in $OUT (default ./out-engine-vulkan). Nothing is uploaded or signed.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
out=${OUT:-$repo/out-engine-vulkan}
build=${BUILD:-$repo/engine/build-vulkan}
py=${PYTHON:-python3}
jobs=${JOBS:-$(nproc)}
cd "$repo"

command -v cmake >/dev/null || { echo "build_vulkan_linux.sh: cmake is not on PATH" >&2; exit 2; }
command -v glslc >/dev/null || [ -x "${VULKAN_SDK:-/nonexistent}/bin/glslc" ] || {
  echo "build_vulkan_linux.sh: glslc is not on PATH or in \$VULKAN_SDK/bin (install the Vulkan SDK)" >&2; exit 2; }

# No -G: CMake picks the box's default generator (Ninja is not installed everywhere; Makefiles work the same here)
cmake -S engine/vulkan -B "$build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_VULKAN_BUILD_TESTS=OFF
cmake --build "$build" --target strata_vulkan_gemma4_run -j "$jobs"
runner="$build/strata_vulkan_gemma4_run"
[ -x "$runner" ] || { echo "build_vulkan_linux.sh: $runner was not built" >&2; exit 1; }

ver=$("$runner" --version)
[ -n "$ver" ] || { echo "build_vulkan_linux.sh: $runner --version printed nothing" >&2; exit 1; }
commit=${COMMIT:-$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)}
[ -f "$repo/LICENSE" ] || { echo "build_vulkan_linux.sh: $repo/LICENSE is missing" >&2; exit 1; }

stage=$(mktemp -d "${TMPDIR:-/tmp}/strata-vulkan-stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
cp "$runner" "$stage/"
cp "$repo/LICENSE" "$stage/"
arch=vulkan-compute   # setup_vulkan.ARCH_TAG: portable SPIR-V, no card-specific code
cat > "$stage/BUILD.json" <<EOJ
{"version": "$ver", "source": "tools/packaging/build_vulkan_linux.sh", "backend": "vulkan",
 "archs": ["$arch"], "platform": "linux-x86_64", "build_id": "${commit}-vulkan"}
EOJ
notes="Vulkan compute, portable SPIR-V for Vulkan 1.1; the PC's Vulkan loader and driver are used, not bundled. \
No minimum driver version is enforced. Built and run on RADV with an RX 580 (W9)."

mkdir -p "$out"
"$py" tools/packaging/package_engine.py --src "$stage" --backend vulkan --version "$ver" --out "$out" \
    --entrypoint strata_vulkan_gemma4_run --arch "$arch" --platform linux-x86_64 --build-id "${commit}-vulkan" \
    --notes "$notes"
for d in "$out"/*/; do
  "$py" tools/packaging/package_engine.py --verify "$d"
  "$py" tools/packaging/binary_deps.py "$d"
  env -i "$d/strata_vulkan_gemma4_run" --version > /dev/null || {
    echo "build_vulkan_linux.sh: env -i $d/strata_vulkan_gemma4_run --version does not run" >&2; exit 1; }
done
echo "built: $out"
