# 2D Perlin grid benchmark

The benchmark times `HyperNoise::gen_uniform_grid2d` and
`FastNoise::Perlin::GenUniformGrid2D` on a single thread. Both calls fill the
same preallocated `f32` buffer, one octave per sample. The grid side length,
origin and step match. Hash functions, gradients and coordinate rounding differ.

## Results

Throughput is in **millions of samples per second**. Each ratio divides the
HyperNoise median by the FastNoise2 median from the same series. FN2 denotes
FastNoise2 v1.1.1.

| Grid | Step | HyperNoise | FN2 | Ratio | HyperNoise¹ | FN2¹ | Ratio¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024² | 0.001 | 1864.4 | 201.7 | 9.24× | 1985.2 | 201.8 | 9.84× |
| 1024² | 0.020 | 1955.2 | 201.0 | 9.73× | 1995.5 | 195.5 | 10.21× |
| 1024² | 0.050 | 1568.4 | 197.7 | 7.93× | 1394.4 | 201.6 | 6.92× |
| 1024² | 0.125 | 1243.1 | 200.2 | 6.21× | 1204.2 | 193.3 | 6.23× |
| 1024² | 0.250 | 1080.9 | 201.8 | 5.36× | 1163.9 | 194.6 | 5.98× |
| 1024² | 0.333 | 1120.8 | 196.4 | 5.71× | 1119.1 | 196.5 | 5.70× |
| 1024² | 0.500 | 1197.1 | 194.8 | 6.15× | 1252.2 | 192.7 | 6.50× |
| 1024² | 0.999 | 1163.7 | 194.0 | 6.00× | 1178.8 | 184.7 | 6.38× |
| 1024² | 1.000 | 1365.7 | 200.1 | 6.83× | 1773.7 | 200.1 | 8.86× |
| 1024² | 1.310 | 1143.3 | 201.8 | 5.67× | 1165.8 | 195.6 | 5.96× |
| 1024² | 2.000 | 1611.2 | 201.6 | 7.99× | 1674.2 | 192.0 | 8.72× |
| 2048² | 0.020 | 1951.1 | 194.0 | 10.06× | 1588.3 | 192.1 | 8.27× |

¹ The second series disables FastNoise2's output min/max reduction. HyperNoise
was measured again alongside that build. Differences between the two HyperNoise
columns show run-to-run variation on the same machine.

[results.csv](results.csv) contains five per-run medians for each grid, step
and variant. To regenerate this table from the CSV, run
`python3 bench/summary.py` from the repository root.

## Measurement protocol

- **Machine** — AMD Athlon Silver 3050U, Linux x86-64, one thread pinned to
  logical CPU 1. Both implementations used AVX2 and FMA.
- **Rust** — rustc 1.100.1, Cargo release profile, fat LTO, one codegen unit.
- **C++** — GCC 16.2.1, CMake 3.31.10, Release, FastNoise2's default relaxed
  floating-point mode (`-ffast-math -mavx2 -mfma`). The build uses
  [FastNoise2 v1.1.1](https://github.com/Auburn/FastNoise2/tree/903c1f2d2f9d53ddce94cd223f32727d9ab3aeaa)
  with its pinned [FastSIMD revision](https://github.com/Auburn/FastSIMD/tree/16450dae9528727e500e7254f635a671f9c7ee2d).
- **Inputs** — origin `(3.125, -7.375)`, identical step on both axes.
  FastNoise2 uses seed 1337 and `SetScale(1.0f)` to avoid its default
  coordinate scaling. The fractional origin avoids an all-zero field
  at integer steps. HyperNoise has a fixed permutation.
- **Timing** — fill the buffer with NaNs, warm up each generator three times
  and check that all outputs are finite. Measure 25 calls at 1024² or 15 at
  2048² using `Instant`. Each timed call includes `black_box` on the buffer.
  Allocation, setup and validation are outside the timed interval.
- **Aggregation** — convert each median duration to throughput, round to one
  decimal place, then take the median of five runs. Each series has its own
  HyperNoise measurements.

HyperNoise's field repeats every 256 units. At steps 0.5, 1 and 2, the tested
grids contain exact repetitions after 512, 256 and 128 samples per axis,
respectively. The timed call includes copying those repeats. At step 0.02
the tested grids fit inside a single period. These measurements cover the
listed grids on this machine. They do not predict point sampling performance
or performance on other processors.

## Reproduce the comparison

Run from the repository root on x86-64 Linux with AVX2 and FMA. The scripts use
Bash, Git, tar, GNU sed, taskset, CMake, a C++17 compiler, current stable Rust
and Python 3.8 or later. The first build downloads FastNoise2 and FastSIMD
from GitHub.

```sh
bash bench/compare.sh 1 5 > bench/local.csv
python3 bench/summary.py bench/local.csv
```

The arguments select the logical CPU and the number of runs per variant.
Choose a CPU available to your process. The script builds both variants under
`bench/target/comparison/` from the pinned FastNoise2 source. It restricts
FastSIMD to AVX2 and sets `FASTNOISE_CALC_MIN_MAX` to `false` only for
`no-minmax`. Each run measures HyperNoise first, then FastNoise2 for each
case. The comparison stops if either implementation cannot use AVX2.

## Run the Rust benchmark separately

```sh
cargo run --manifest-path bench/Cargo.toml --release --locked -- --scalar
```

The optional `--scalar` column times HyperNoise's reference algorithm. The
compiler can use FMA and auto-vectorization. Without a local FastNoise2 build,
the binary reports `n/a` for FastNoise2. It checks
`bench/FastNoise2/build/libFastNoise.a` by default. To link another build,
set `FN2_LIB` to the absolute archive path when invoking Cargo.

To compare the portable grid implementation with point-by-point sampling
even on an AVX2 machine, run the following command. Compare the `HyperNoise`
and `Reference` columns. The feature only affects HyperNoise, so a linked
FastNoise2 build can still use SIMD.

```sh
cargo run --manifest-path bench/Cargo.toml --release --locked --features force-scalar -- --scalar
```
