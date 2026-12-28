//! AVX2 and FMA grid generation. Each block reuses X coordinates and
//! interpolation weights across rows with the same rounding as noise2d.
use crate::scalar::fade;
use crate::tables::{CORE, PERM};
use std::arch::x86_64::*;

// A block holds 1024 samples. The 8 KiB of X data, indices, and row
// coefficients fit in L1. The exclusive end of a run must fit in u8.
const TILES: usize = 128;
const SMALL_STEP: f32 = 0.06;
const TINY_STEP: f32 = 0.01;

// These wrappers let LLVM emit scalar FMA instructions without requiring
// callers to compile the entire program with target-cpu=native.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn point(x: f32, y: f32) -> f32 {
    CORE.noise2d(x, y)
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn scalar_fill(out: &mut [f32], sx: f32, sy: f32, dx: f32, dy: f32, width: usize) {
    CORE.fill2d(out, sx, sy, dx, dy, width);
}

#[derive(Clone, Copy)]
struct Tile {
    xr: __m256,
    u: __m256,
}

#[target_feature(enable = "avx2,fma")]
unsafe fn lerp(a: __m256, b: __m256, t: __m256) -> __m256 {
    _mm256_fmadd_ps(t, _mm256_sub_ps(b, a), a)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn finish(t: &Tile, a0: __m256, b0: __m256, a1: __m256, b1: __m256) -> __m256 {
    let g0 = _mm256_fmadd_ps(t.xr, a0, b0);
    let g1 = _mm256_fmadd_ps(_mm256_sub_ps(t.xr, _mm256_set1_ps(1.)), a1, b1);
    lerp(g0, g1, t.u)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn steps(dx: f32) -> __m256 {
    _mm256_mul_ps(
        _mm256_set1_ps(dx),
        _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.),
    )
}

#[target_feature(enable = "avx2,fma")]
unsafe fn coords(x: __m256, fx: __m256) -> Tile {
    let xr = _mm256_sub_ps(x, fx);
    let a = _mm256_fmadd_ps(xr, _mm256_set1_ps(6.), _mm256_set1_ps(-15.));
    let b = _mm256_fmadd_ps(xr, a, _mm256_set1_ps(10.));
    let u = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(xr, xr), xr), b);
    Tile { xr, u }
}

// After interpolation along Y, each node stores (a, b) for g(xr) = xr*a + b.
// One 128-bit load reads two adjacent nodes. Round the 257 nodes, including
// the repeated node at the end of the period, up to a multiple of eight.
#[repr(C, align(32))]
struct Blends {
    ab: [[f32; 2]; 264],
}

#[target_feature(enable = "avx2,fma")]
unsafe fn blend_row(c: &mut Blends, origin: usize, count: usize, y: f32) {
    let fy = y.floor();
    let yr = y - fy;
    let y0 = (fy as i32 & 255) as usize;
    let p0 = PERM[y0] as usize;
    let p1 = PERM[(y0 + 1) & 255] as usize;
    let v = _mm256_set1_ps(fade(yr));
    // At most 256 left nodes and one right node. The last vector store
    // ends at index 263 and the last load at 255 + 255 + 7 = 517.
    debug_assert!(count <= 257);
    for k in (0..count).step_by(8) {
        let x = (origin + k) & 255;
        let gx = CORE.gx.as_ptr().add(x);
        let gy = CORE.gy.as_ptr().add(x);
        let a = lerp(_mm256_loadu_ps(gx.add(p0)), _mm256_loadu_ps(gx.add(p1)), v);
        let b0 = _mm256_mul_ps(_mm256_loadu_ps(gy.add(p0)), _mm256_set1_ps(yr));
        let b1 = _mm256_mul_ps(_mm256_loadu_ps(gy.add(p1)), _mm256_set1_ps(yr - 1.));
        let b = lerp(b0, b1, v);
        let lo = _mm256_unpacklo_ps(a, b);
        let hi = _mm256_unpackhi_ps(a, b);
        let dst = c.ab.as_mut_ptr().add(k).cast();
        _mm256_store_ps(dst, _mm256_permute2f128_ps::<0x20>(lo, hi));
        _mm256_store_ps(dst.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
    }
}

// Return a period in samples only when all coordinates are exact. Scale
// the start and step to integers and bound all intermediate values,
// including tile*dx and lane*dx, by the 24-bit precision of f32.
fn period(start: f32, step: f32, len: usize) -> usize {
    if step == 0. {
        return 1;
    }
    if len > 1 << 24 {
        return len;
    }
    if !start.is_finite() || !step.is_finite() {
        return len;
    }
    fn fract_bits(x: f32) -> u32 {
        if x == 0. {
            return 0;
        }
        let bits = x.abs().to_bits();
        let exp = bits >> 23;
        // The exponent bias is 127 and 23 fraction bits are stored explicitly.
        // Exclude subnormal values from the period optimization.
        if exp == 0 {
            return 149;
        }
        let tz = (bits | (1 << 23)).trailing_zeros();
        150u32.saturating_sub(exp + tz)
    }
    let bits = fract_bits(start).max(fract_bits(step));
    if bits > 24 {
        return len;
    }
    let scale = (1u32 << bits) as f64;
    let b = step.abs() as f64 * scale;
    if start.abs() as f64 * scale + (len - 1) as f64 * b > (1 << 24) as f64 {
        return len;
    }
    // The scaled lattice period is 2^(8+bits). Divide it by its greatest
    // common divisor with the scaled integer step b.
    let exponent = (8 + bits).saturating_sub((b as usize).trailing_zeros());
    (1usize << exponent).min(len)
}

fn repeat(out: &mut [f32], mut n: usize) {
    while n < out.len() {
        let take = n.min(out.len() - n);
        out.copy_within(..take, n);
        n += take;
    }
}

#[derive(Clone, Copy, Default)]
struct Run {
    // Exclusive end in full vectors. A vector spanning cells forms a run of one.
    end: u8,
    k: u8,
    single: bool,
}

#[target_feature(enable = "avx2,fma")]
unsafe fn store<const STREAM: bool>(dst: *mut f32, x: __m256) {
    if STREAM {
        _mm_stream_ps(dst, _mm256_castps256_ps128(x));
        _mm_stream_ps(dst.add(4), _mm256_extractf128_ps::<1>(x));
    } else {
        _mm256_storeu_ps(dst, x);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn runs_row<const STREAM: bool>(
    c: &Blends,
    runs: &[Run],
    tiles: &[Tile],
    indices: &[[u8; 8]],
    dst: *mut f32,
) {
    let mut i = 0;
    for run in runs {
        let k = run.k as usize;
        if run.single {
            let a0 = _mm256_set1_ps(c.ab[k][0]);
            let b0 = _mm256_set1_ps(c.ab[k][1]);
            let a1 = _mm256_set1_ps(c.ab[k + 1][0]);
            let b1 = _mm256_set1_ps(c.ab[k + 1][1]);
            while i < run.end as usize {
                let t = &tiles[i];
                store::<STREAM>(dst.add(i * 8), finish(t, a0, b0, a1, b1));
                i += 1;
            }
        } else {
            store::<STREAM>(dst.add(i * 8), sample_tile(&tiles[i], &c.ab, &indices[i]));
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sample_tile(t: &Tile, ab: &[[f32; 2]; 264], indices: &[u8; 8]) -> __m256 {
    let p = ab.as_ptr();
    // Each u8 index selects [a0,b0,a1,b1] up to and including node 256.
    // Transpose two 4x4 matrices independently in the halves of a YMM register.
    macro_rules! pair {
        ($i:expr) => {
            _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm_loadu_ps(p.add(indices[$i] as usize).cast())),
                _mm_loadu_ps(p.add(indices[$i + 4] as usize).cast()),
            )
        };
    }
    let x0 = pair!(0);
    let x1 = pair!(1);
    let x2 = pair!(2);
    let x3 = pair!(3);
    let lo = _mm256_unpacklo_ps(x0, x1);
    let hi = _mm256_unpackhi_ps(x0, x1);
    let lo2 = _mm256_unpacklo_ps(x2, x3);
    let hi2 = _mm256_unpackhi_ps(x2, x3);
    finish(
        t,
        _mm256_shuffle_ps::<0x44>(lo, lo2),
        _mm256_shuffle_ps::<0xee>(lo, lo2),
        _mm256_shuffle_ps::<0x44>(hi, hi2),
        _mm256_shuffle_ps::<0xee>(hi, hi2),
    )
}

#[target_feature(enable = "avx2,fma")]
unsafe fn single_row(out: &mut [f32], sx: f32, y: f32, dx: f32, c: &mut Blends) {
    let steps = steps(dx);
    let last = (sx + ((out.len() / 8 - 1) * 8) as f32 * dx + 7. * dx).floor();
    let first = sx.floor();
    let start = (first.min(last) as i32 & 255) as usize;
    let count = ((first as i32).abs_diff(last as i32).min(255) + 2) as usize;
    blend_row(c, start, count, y);
    let mut i = 0;
    while i < out.len() / 8 {
        let base = sx + (i * 8) as f32 * dx;
        let cell = base.floor();
        let k = (_mm_cvttss_si32(_mm_set_ss(cell)) as usize).wrapping_sub(start) & 255;
        // For small steps, several full vectors may share one cell.
        // Group both endpoint calculations exactly as in the vector loop.
        let end = (i + 16).min(out.len() / 8);
        if dx.abs() < TINY_STEP && cell == (sx + ((end - 1) * 8) as f32 * dx + 7. * dx).floor() {
            let a0 = _mm256_set1_ps(c.ab[k][0]);
            let b0 = _mm256_set1_ps(c.ab[k][1]);
            let a1 = _mm256_set1_ps(c.ab[k + 1][0]);
            let b1 = _mm256_set1_ps(c.ab[k + 1][1]);
            for j in i..end {
                let x = _mm256_add_ps(_mm256_set1_ps(sx + (j * 8) as f32 * dx), steps);
                let t = coords(x, _mm256_set1_ps(cell));
                _mm256_storeu_ps(out.as_mut_ptr().add(j * 8), finish(&t, a0, b0, a1, b1));
            }
            i = end;
            continue;
        }
        let x = _mm256_add_ps(_mm256_set1_ps(base), steps);
        // Lane positions are monotonic, so matching endpoint floors imply a single cell.
        let r = if cell == (base + 7. * dx).floor() {
            let t = coords(x, _mm256_set1_ps(cell));
            finish(
                &t,
                _mm256_set1_ps(c.ab[k][0]),
                _mm256_set1_ps(c.ab[k][1]),
                _mm256_set1_ps(c.ab[k + 1][0]),
                _mm256_set1_ps(c.ab[k + 1][1]),
            )
        } else {
            let fx = _mm256_floor_ps(x);
            let t = coords(x, fx);
            let xi = _mm256_cvttps_epi32(fx);
            let idx: [i32; 8] =
                std::mem::transmute(_mm256_sub_epi32(xi, _mm256_set1_epi32(start as i32)));
            sample_tile(&t, &c.ab, &idx.map(|j| j as u8))
        };
        _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), r);
        i += 1;
    }
    let base = sx + (out.len() & !7) as f32 * dx;
    for (j, v) in out
        .chunks_exact_mut(8)
        .into_remainder()
        .iter_mut()
        .enumerate()
    {
        *v = CORE.noise2d(base + j as f32 * dx, y);
    }
}

#[target_feature(enable = "avx2,fma")]
pub unsafe fn fill2d(
    out: &mut [f32],
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    width: usize,
    height: usize,
) {
    if out.len() < 8 {
        return scalar_fill(out, sx, sy, dx, dy, width);
    }
    let rows = period(sy, dy, height);
    let cols = period(sx, dx, width);
    if cols >= 8 && ((rows == 1 && dx.abs() < SMALL_STEP) || (rows <= 4 && dx.abs() < TINY_STEP)) {
        let mut c = Blends { ab: [[0.; 2]; 264] };
        for (i, line) in out[..rows * width].chunks_exact_mut(width).enumerate() {
            single_row(&mut line[..cols], sx, sy + i as f32 * dy, dx, &mut c);
        }
    } else if cols == width
        && rows == height
        && out.len() >= 1024 * 1024
        && width % 8 == 0
        && out.as_ptr() as usize % 16 == 0
    {
        // Both 128-bit stores are 16-byte aligned on every row.
        // Fence streaming writes before any subsequent access, even on unwind.
        struct Fence;
        impl Drop for Fence {
            fn drop(&mut self) {
                // SAFETY: SSE2 is part of the x86-64 baseline.
                unsafe { _mm_sfence() }
            }
        }
        let _fence = Fence;
        generate::<true>(out, sx, sy, dx, dy, width, (cols, rows));
    } else {
        generate::<false>(out, sx, sy, dx, dy, width, (cols, rows));
    }
    if cols < width {
        for line in out[..rows * width].chunks_exact_mut(width) {
            repeat(line, cols);
        }
    }
    repeat(out, rows * width);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn generate<const STREAM: bool>(
    out: &mut [f32],
    sx: f32,
    sy: f32,
    dx: f32,
    dy: f32,
    width: usize,
    (cols, rows): (usize, usize),
) {
    let steps = steps(dx);
    let mut tiles = [Tile {
        xr: _mm256_setzero_ps(),
        u: _mm256_setzero_ps(),
    }; TILES];
    let mut indices = [[0u8; 8]; TILES];
    let mut c = Blends { ab: [[0.; 2]; 264] };
    let mut runs = [Run::default(); TILES];
    // SAFETY: grid_buffer checked the total size. Full stores stay within
    // the row and the tail copies exactly len % 8 elements.
    let dst = out.as_mut_ptr();
    for block in (0..cols).step_by(TILES * 8) {
        let len = (cols - block).min(TILES * 8);
        let n = (len + 7) / 8;
        let tiles = &mut tiles[..n];
        let mut nr = 0;
        let small = dx.abs() < SMALL_STEP;
        // Start the table at the low end of the block. This keeps the number
        // of coefficients small for fine steps in either direction.
        let origin = if dx < 0. {
            sx + (block + (n - 1) * 8) as f32 * dx + 7. * dx
        } else {
            sx + block as f32 * dx
        };
        let origin = (origin.floor() as i32 & 255) as usize;
        let mut max_index = _mm256_setzero_si256();
        for (i, t) in tiles.iter_mut().enumerate() {
            let base = sx + (block + i * 8) as f32 * dx;
            let x = _mm256_add_ps(_mm256_set1_ps(base), steps);
            let fx = _mm256_floor_ps(x);
            *t = coords(x, fx);
            // Even with dx = 1, rounding can skip a cell. Use the actual lane floors.
            let xi = _mm256_cvttps_epi32(fx);
            let xi = _mm256_sub_epi32(xi, _mm256_set1_epi32(origin as i32));
            let x = _mm256_and_si256(xi, _mm256_set1_epi32(255));
            max_index = _mm256_max_epu32(max_index, x);
            let idx: [i32; 8] = std::mem::transmute(x);
            indices[i] = idx.map(|j| j as u8);
            if small && i < len / 8 {
                let k = indices[i][0];
                let single = indices[i] == [k; 8];
                if !single || nr == 0 || !runs[nr - 1].single || runs[nr - 1].k != k {
                    runs[nr] = Run { end: 0, k, single };
                    nr += 1;
                }
                runs[nr - 1].end = (i + 1) as u8;
            }
        }
        let max_idx: [i32; 8] = std::mem::transmute(max_index);
        let count = max_idx.into_iter().max().unwrap() as usize + 2;
        for row in 0..rows {
            let y = sy + row as f32 * dy;
            let outp = dst.add(row * width + block);
            let full = len / 8;
            blend_row(&mut c, origin, count, y);
            if small {
                runs_row::<STREAM>(&c, &runs[..nr], tiles, &indices, outp);
            } else {
                for i in 0..full {
                    store::<STREAM>(outp.add(i * 8), sample_tile(&tiles[i], &c.ab, &indices[i]));
                }
            }
            if len % 8 != 0 {
                let r = sample_tile(&tiles[full], &c.ab, &indices[full]);
                let tmp: [f32; 8] = std::mem::transmute(r);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), outp.add(full * 8), len % 8);
            }
        }
    }
}
