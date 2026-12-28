#!/usr/bin/env bash
# Build the two FastNoise2 variants in a private directory and emit CSV on stdout.
set -euo pipefail
cd "$(dirname "$0")"
cpu=${1:-1}
runs=${2:-5}
if ! [[ "$cpu" =~ ^[0-9]+$ && "$runs" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: $0 [cpu-index] [positive-run-count]" >&2
    exit 2
fi
taskset -c "$cpu" true
if ! grep -qw avx2 /proc/cpuinfo || ! grep -qw fma /proc/cpuinfo; then
    echo "This comparison requires AVX2 and FMA." >&2
    exit 1
fi

export CARGO_TARGET_DIR="$PWD/target"
work="$CARGO_TARGET_DIR/comparison"
rev=903c1f2d2f9d53ddce94cd223f32727d9ab3aeaa
mkdir -p "$work"
if [[ ! -d "$work/upstream/.git" ]]; then
    git clone --depth 1 --branch v1.1.1 https://github.com/Auburn/FastNoise2.git "$work/upstream" >&2
fi
for variant in standard no-minmax; do
    src="$work/$variant"
    mkdir -p "$src"
    git -C "$work/upstream" archive "$rev" | tar -xf - -C "$src"
    sed -i 's/fastsimd_create_dispatch_library(FastSIMD_FastNoise /&FEATURE_SETS AVX2 /' "$src/src/CMakeLists.txt"
    if [[ "$variant" == no-minmax ]]; then
        sed -i 's/^#define FASTNOISE_CALC_MIN_MAX true/#define FASTNOISE_CALC_MIN_MAX false/' \
            "$src/include/FastNoise/Utility/Config.h"
    fi
    cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
        -DFASTNOISE2_TOOLS=OFF -DFASTNOISE2_TESTS=OFF -DFASTNOISE2_UTILITY=OFF \
        -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$src/build" >&2
    cmake --build "$src/build" --target FastNoise -j1 >&2
    FN2_LIB="$src/build/libFastNoise.a" cargo build --locked --release >&2
    cp "$CARGO_TARGET_DIR/release/hypernoise-bench" "$work/bench-$variant"
done

echo 'variant,run,side,step,hypernoise_mpx_s,fastnoise2_mpx_s'
for ((i=1; i<=runs; ++i)); do
    for variant in standard no-minmax; do
        taskset -c "$cpu" "$work/bench-$variant" --csv |
            sed "s/^/$variant,$i,/"
    done
done
