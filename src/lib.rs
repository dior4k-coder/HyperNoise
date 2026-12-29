//! Deterministic 2D Perlin noise for individual points and regular grids.
//!
//! [`HyperNoise`] uses a fixed permutation and eight gradient directions.
//! Coordinates must satisfy `|x|, |y| < 2^31`. The noise repeats every 256
//! units along each axis and is zero at integer lattice points.
//!
//! On x86-64, grid generation uses AVX2 and FMA when both are available.
//! The portable path follows the same floating-point evaluation order.
//! Enable the `force-scalar` feature to bypass runtime SIMD dispatch for testing.
//!
//! # Example
//!
//! ```
//! use hypernoise::HyperNoise;
//!
//! let noise = HyperNoise::new();
//! let mut grid = vec![0.0; 256 * 128];
//! noise.gen_uniform_grid2d(&mut grid, 1.25, -2.5, 256, 128, 0.02);
//! assert_eq!(grid[0].to_bits(), noise.noise2d(1.25, -2.5).to_bits());
//! ```

#![deny(rustdoc::broken_intra_doc_links)]

#[cfg(target_arch = "x86_64")]
mod avx2;
mod scalar;
mod tables;

pub use tables::{GX, GY, PERM};

/// A 2D noise generator with shared, immutable gradient tables.
///
/// All instances produce the same field. An instance caches the CPU feature
/// check and can be shared across threads.
pub struct HyperNoise {
    #[cfg(target_arch = "x86_64")]
    has_avx2: bool,
}

impl HyperNoise {
    /// Creates a generator and selects the implementation for this CPU.
    pub fn new() -> HyperNoise {
        HyperNoise {
            #[cfg(target_arch = "x86_64")]
            has_avx2: cpu_has_avx2_fma(),
        }
    }

    /// Samples the noise field at `(x, y)`.
    ///
    /// Both coordinates must have magnitude below `2^31`. The value is zero
    /// when both coordinates are integers.
    #[inline]
    pub fn noise2d(&self, x: f32, y: f32) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2 {
            // SAFETY: new() checked for AVX2 and FMA.
            return unsafe { avx2::point(x, y) };
        }
        tables::CORE.noise2d(x, y)
    }

    /// Writes a row-major grid to the first `width * height` elements of `out`.
    ///
    /// Both steps may be zero or negative. A zero width or height leaves the
    /// buffer unchanged. For bitwise agreement with [`Self::noise2d`], use
    /// this exact order of `f32` operations for column `i` and row `j`.
    ///
    /// ```text
    /// x = (x_start + (i & !7) as f32 * dx) + (i & 7) as f32 * dx
    /// y = y_start + j as f32 * dy
    /// out[j * width + i] = noise2d(x, y)
    /// ```
    ///
    /// # Panics
    ///
    /// Panics before writing if `width * height` overflows `usize` or exceeds
    /// the length of `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill2d(
        &self,
        out: &mut [f32],
        x_start: f32,
        y_start: f32,
        dx: f32,
        dy: f32,
        width: usize,
        height: usize,
    ) {
        let out = grid_buffer(out, width, height);
        if out.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2 {
            // SAFETY: new() checked CPU features and grid_buffer checked the dimensions.
            unsafe {
                return avx2::fill2d(out, x_start, y_start, dx, dy, width, height);
            }
        }
        tables::CORE.fill_grid(out, x_start, y_start, dx, dy, width);
    }

    /// Fills a grid using the scalar reference algorithm and the coordinate
    /// order of [`Self::fill2d`]. The compiler may use FMA and auto-vectorization.
    ///
    /// # Panics
    ///
    /// Panics if `width * height` overflows `usize` or exceeds the buffer length.
    #[allow(clippy::too_many_arguments)]
    pub fn core_scalar_fill(
        &self,
        out: &mut [f32],
        x_start: f32,
        y_start: f32,
        dx: f32,
        dy: f32,
        width: usize,
        height: usize,
    ) {
        let out = grid_buffer(out, width, height);
        if out.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.has_avx2 {
            // SAFETY: new() checked for AVX2 and FMA.
            return unsafe { avx2::scalar_fill(out, x_start, y_start, dx, dy, width) };
        }
        tables::CORE.fill2d(out, x_start, y_start, dx, dy, width);
    }

    /// Calls [`Self::fill2d`] with `frequency` as the step along both axes.
    ///
    /// # Panics
    ///
    /// Panics if `width * height` overflows `usize` or exceeds the buffer length.
    pub fn gen_uniform_grid2d(
        &self,
        out: &mut [f32],
        x_start: f32,
        y_start: f32,
        width: usize,
        height: usize,
        frequency: f32,
    ) {
        self.fill2d(out, x_start, y_start, frequency, frequency, width, height);
    }
}

fn grid_buffer(out: &mut [f32], width: usize, height: usize) -> &mut [f32] {
    let len = width
        .checked_mul(height)
        .expect("hypernoise: width * height overflow");
    assert!(out.len() >= len, "hypernoise: out.len() < width * height");
    &mut out[..len]
}

impl Default for HyperNoise {
    fn default() -> Self {
        HyperNoise::new()
    }
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx2_fma() -> bool {
    !cfg!(feature = "force-scalar")
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutation_table_is_valid() {
        // Every byte value must appear exactly once.
        let mut seen = [false; 256];
        for &v in PERM.iter() {
            seen[v as usize] = true;
        }
        assert!(
            seen.iter().all(|&s| s),
            "PERM must contain every byte exactly once"
        );
        assert_eq!(PERM.iter().map(|&v| v as u64).sum::<u64>(), 255 * 256 / 2);
    }

    #[test]
    fn portable_fallback_matches_dispatch() {
        let n = HyperNoise::new();
        let fallback = HyperNoise {
            #[cfg(target_arch = "x86_64")]
            has_avx2: false,
        };
        let mut a = [0.; 137 * 9];
        let mut b = a;
        for dx in [-0.02, 0.333, 1.31] {
            n.fill2d(&mut a, 3.25, -7.75, dx, 0.11, 137, 9);
            fallback.fill2d(&mut b, 3.25, -7.75, dx, 0.11, 137, 9);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        }
    }

    #[test]
    fn lattice_points_are_zero() {
        let n = HyperNoise::new();
        for x in -3i32..260 {
            for y in -3i32..260 {
                assert_eq!(
                    n.noise2d(x as f32, y as f32),
                    0.0,
                    "nonzero value at lattice point ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn value_range_is_bounded() {
        let n = HyperNoise::new();
        let mut max = 0.0f32;
        let mut sum = 0.0f64;
        let mut cnt = 0u64;
        for j in 0..512 {
            for i in 0..512 {
                let v = n.noise2d(i as f32 * 0.137, j as f32 * 0.173);
                max = max.max(v.abs());
                sum += v as f64;
                cnt += 1;
            }
        }
        assert!(max <= 1.0, "maximum absolute value {max} exceeds 1.0");
        let mean = sum / cnt as f64;
        assert!(mean.abs() < 0.05, "mean {mean} is too far from zero");
    }
}
