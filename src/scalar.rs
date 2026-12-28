//! Reference implementation for point sampling and the portable grid path.
//! Keep the order of operations and fused multiply-adds in sync with avx2.rs.

use crate::tables::{Core, PERM};

/// Perlin's quintic fade curve `6t^5 - 15t^4 + 10t^3`.
/// The first two derivatives vanish at both ends of the interval.
#[inline(always)]
pub fn fade(t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    let a = t.mul_add(6.0, -15.0); // 6t - 15, one rounding
    let b = t.mul_add(a, 10.0); // t*(6t-15) + 10
    t3 * b
}

impl Core {
    /// Samples a point with `|x|, |y| < 2^31`.
    #[inline(always)]
    pub fn noise2d(&self, x: f32, y: f32) -> f32 {
        let fx = x.floor();
        let fy = y.floor();
        let xr = x - fx;
        let yr = y - fy;

        let x0 = (fx as i32) & 255;
        let y0 = (fy as i32) & 255;

        // The gradient tables already include the outer permutation of p[p[y] + x].
        let h00 = PERM[y0 as usize] as usize + x0 as usize;
        let h01 = PERM[((y0 + 1) & 255) as usize] as usize + x0 as usize;
        let h10 = h00 + 1;
        let h11 = h01 + 1;
        let u = fade(xr);
        let v = fade(yr);
        let yr1 = yr - 1.0;

        // Interpolate the gradient components along Y first. The resulting
        // coefficients a and b are constant within a cell on this row.
        // Each corner contribution then takes one fused multiply-add.
        let a0 = v.mul_add(self.gx[h01] - self.gx[h00], self.gx[h00]);
        let c00 = self.gy[h00] * yr;
        let c01 = self.gy[h01] * yr1;
        let b0 = v.mul_add(c01 - c00, c00);
        let g0 = xr.mul_add(a0, b0);

        let a1 = v.mul_add(self.gx[h11] - self.gx[h10], self.gx[h10]);
        let c10 = self.gy[h10] * yr;
        let c11 = self.gy[h11] * yr1;
        let b1 = v.mul_add(c11 - c10, c10);
        let g1 = (xr - 1.0).mul_add(a1, b1);

        u.mul_add(g1 - g0, g0)
    }

    /// Fills a checked, nonempty grid using the same X grouping as the SIMD path.
    #[inline(always)]
    pub fn fill2d(
        &self,
        out: &mut [f32],
        x_start: f32,
        y_start: f32,
        dx: f32,
        dy: f32,
        width: usize,
    ) {
        for (row, line) in out.chunks_exact_mut(width).enumerate() {
            let y = y_start + row as f32 * dy;
            for (i, o) in line.iter_mut().enumerate() {
                // Evaluate X in groups of eight to match SIMD rounding.
                let tile = i & !7;
                let lane = i & 7;
                let base = x_start + tile as f32 * dx;
                *o = self.noise2d(base + lane as f32 * dx, y);
            }
        }
    }
}
