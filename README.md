# HyperNoise

HyperNoise generates deterministic 2D Perlin noise in Rust. It samples individual
points and fills row-major `f32` grids in a caller-provided buffer. The library
has no external dependencies and requires Rust 1.70 or later.

On x86-64, HyperNoise detects AVX2 and FMA at runtime. Other CPUs use the
portable scalar implementation. Both paths use the same floating-point
evaluation order.

## Usage

With a local checkout next to your project, add this entry to `Cargo.toml`.

```toml
[dependencies]
hypernoise = { path = "../hypernoise" }
```

```rust
use hypernoise::HyperNoise;

fn main() {
    let noise = HyperNoise::new();
    let (width, height) = (512, 256);
    let mut grid = vec![0.0; width * height];

    noise.gen_uniform_grid2d(&mut grid, 1.25, -2.5, width, height, 0.02);
    assert_eq!(grid[0].to_bits(), noise.noise2d(1.25, -2.5).to_bits());

    // Use independent X and Y steps, with Y decreasing down the grid.
    noise.fill2d(&mut grid, 1.25, -2.5, 0.02, -0.04, width, height);
}
```

## Sampling behavior

- All instances share the same fixed permutation. There is no seed parameter.
  The field repeats every 256 units on each axis. Integer lattice points
  evaluate to zero, so use a fractional origin when sampling at integer steps.
- Keep both coordinates strictly between `-2^31` and `2^31`. Zero and negative
  steps are supported.
- The sample at column `i` and row `j` is stored at `grid[j * width + i]`.
  Zero-sized grids leave the buffer unchanged. An undersized buffer or an
  overflowing dimension product causes a panic before any writes.
- Grid generation evaluates X in groups of eight. For bitwise agreement with
  `noise2d`, use the same grouping. Floating-point rounding can change the
  result of evaluating `x_start + i as f32 * dx` directly.

```rust
let x = (x_start + (i & !7) as f32 * dx) + (i & 7) as f32 * dx;
let y = y_start + j as f32 * dy;
```

## Grid throughput

Millions of samples per second on one core of an AMD Athlon Silver 3050U.
Both libraries used AVX2 with FMA. Each entry is the median of five runs.

| Grid | Step | HyperNoise | FastNoise2 v1.1.1 | Ratio |
| --- | ---: | ---: | ---: | ---: |
| 1024² | 0.020 | 1955.2 | 201.0 | 9.73× |
| 1024² | 0.250 | 1080.9 | 201.8 | 5.36× |
| 1024² | 1.000 | 1365.7 | 200.1 | 6.83× |
| 1024² | 1.310 | 1143.3 | 201.8 | 5.67× |
| 2048² | 0.020 | 1951.1 | 194.0 | 10.06× |

The comparison measures single-octave grid generation. The implementations use
different hashes and gradients, so their outputs differ. HyperNoise can copy
exact repeats at some steps, including 1.0 here. FastNoise2 also computes
the output minimum and maximum by default.

[All 12 cases and reproduction instructions](bench/README.md) include a second
FastNoise2 build with min/max disabled and the [per-run medians](bench/results.csv).

## Development

```sh
cargo test --locked
cargo test --release --locked
cargo doc --no-deps
cargo run --release --example render -- preview.png
```

The example writes a 1024 × 1024 grayscale PNG. The tests compare the grid
and scalar paths bit for bit, including partial vectors, negative steps,
period boundaries and large coordinates.

## Implementation and license

The implementation uses a quintic fade curve, eight gradient directions and
the permutation from [Ken Perlin's reference implementation](https://cs.nyu.edu/~perlin/noise/).
The AVX2 path reuses X coordinates and interpolation weights across rows in
blocks of 1024 columns.

HyperNoise is distributed under the [MIT license](LICENSE).
