//! Check bitwise agreement between grid generation and point sampling.

use hypernoise::HyperNoise;

/// Match the two-stage X coordinate calculation used by both implementations.
#[inline]
fn coord_x(x_start: f32, dx: f32, i: usize) -> f32 {
    let tile = i & !7;
    let lane = i & 7;
    (x_start + tile as f32 * dx) + lane as f32 * dx
}

#[test]
fn simd_matches_scalar_bit_exact() {
    let n = HyperNoise::new();
    let sizes: &[(usize, usize)] = &[
        (1, 1),
        (7, 3),
        (8, 1),
        (9, 2),
        (8, 8),
        (63, 5),
        (64, 4),
        (129, 17),
        (300, 7),
    ];
    // Include zero, both directions, the small-step threshold, and large strides.
    let steps: &[f32] = &[
        0.0, 0.001, 0.01, 0.02, 0.04, 0.043, 0.05, 0.059, 0.06, 0.07, 0.125, 0.333, 0.5, 0.999,
        1.0, 1.0001, 2.7, 64.0, -0.01, -0.02, -0.5, -1.0, -1.5,
    ];
    // Include wraparound, negative positions, and the f32 precision limits.
    let starts: &[(f32, f32)] = &[
        (0.0, 0.0),
        (-17.3, 41.7),
        (1024.5, -0.001),
        (1e6, -1e5),
        (-0.5, 0.5),
        (254.3, -0.4),           // wrap from 255 to 0
        (-3.7, 255.6),           // cross zero from below
        (16777208.0, 0.0),       // 2^24 - 8
        (16777216.0, 0.0),       // 2^24
        (8388607.5, -8388607.5), // just below 2^23
    ];

    // Exercise fractional, zero, integer, negative, and large Y steps.
    let dys: &[f32] = &[0.02, 0.0, 1.0, -1.0, 2.7];

    let mut out = vec![0.0f32; 400 * 400];
    for &(w, h) in sizes {
        for &dx in steps {
            for &dy in dys {
                for &(sx, sy) in starts {
                    n.fill2d(&mut out, sx, sy, dx, dy, w, h);
                    for j in 0..h {
                        let y = sy + j as f32 * dy;
                        for i in 0..w {
                            let x = coord_x(sx, dx, i);
                            let expect = n.noise2d(x, y);
                            let got = out[j * w + i];
                            assert!(
                                got.to_bits() == expect.to_bits(),
                                "SIMD != scalar: ({sx},{sy}) dx={dx} dy={dy} w={w} h={h} i={i} j={j}: {got} vs {expect}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn check_grid(sx: f32, sy: f32, dx: f32, dy: f32, w: usize, h: usize) {
    let n = HyperNoise::new();
    let mut a = vec![f32::NAN; w * h + 2];
    let mut b = vec![0.; w * h];
    n.fill2d(&mut a[1..], sx, sy, dx, dy, w, h);
    n.core_scalar_fill(&mut b, sx, sy, dx, dy, w, h);
    assert!(a[0].is_nan() && a[w * h + 1].is_nan());
    for (i, &v) in b.iter().enumerate() {
        assert_eq!(
            a[i + 1].to_bits(),
            v.to_bits(),
            "i={i} start=({sx},{sy}) step=({dx},{dy}) w={w} h={h}"
        );
    }
}

#[test]
fn rounding_can_skip_a_cell_at_unit_step() {
    // (1 - 2^-24) + 1 rounds to 2. Assuming consecutive cells would select cell 1.
    check_grid(f32::from_bits(1.0f32.to_bits() - 1), 0.25, 1., 0.07, 17, 3);
}

#[test]
fn portable_grid_boundaries() {
    for w in [31, 32, 255, 256, 1025, 2049] {
        for h in [3, 4] {
            for dx in [-2.25, -0.02, 0., 0.125, 1.31, 257.] {
                check_grid(-255.75, 255.875, dx, -0.25, w, h);
            }
        }
    }
}

#[test]
fn blocks_periods_and_precision_limits() {
    for w in [127, 128, 129, 1023, 1024, 1025, 2055] {
        check_grid(-0.03125, 0.17, -0.001, 0.002, w, 4);
        check_grid(0.99999, 0.25, 0.009, -0.01, w, 1);
        for dx in [0.001, -0.02, 0.059, -0.06, 0.333, -1.31, 256., -512.] {
            check_grid(254.125, -7.375, dx, 0.11, w, 5);
            check_grid(-255.875, 3.625, dx, 0., w, 3);
        }
    }
    for (sx, sy, dx, dy) in [
        (3.125, -7.375, 0.5, -2.),
        (-1.25, 0.5, -64., 256.),
        (0., 0., 1., 1.),
        (8388607.5, 16777208., 1., 1.),
        (0.1, 0.01, 2., -2.),
        (f32::from_bits(1), -0., 0., 0.5),
    ] {
        check_grid(sx, sy, dx, dy, 529, 269);
    }
}

#[test]
fn large_aligned_and_unaligned_outputs() {
    let n = HyperNoise::new();
    let (w, h) = (2048, 512);
    let mut storage = vec![0.; w * h + 10];
    let offset = storage.as_ptr().align_offset(16) + 4;
    for (start, dx) in [(offset, 0.02), (offset, 1.31), (offset + 1, 0.02)] {
        storage.fill(f32::NAN);
        n.fill2d(&mut storage[start..], -3.7, 1.75, dx, 0.173, w, h);
        assert!(storage[start - 1].is_nan() && storage[start + w * h].is_nan());
        for (i, &actual) in storage[start..start + w * h].iter().enumerate() {
            let expected = n.noise2d(coord_x(-3.7, dx, i % w), 1.75 + (i / w) as f32 * 0.173);
            assert_eq!(actual.to_bits(), expected.to_bits(), "i={i}, dx={dx}");
        }
    }
}

#[test]
fn reference_values() {
    // Golden values from the original scalar implementation.
    let n = HyperNoise::new();
    for (x, y, bits) in [
        (0.99999994, 0.25, 0x3e16000c),
        (-0.3, 1.21, 0xbe607359),
        (253.289, -256.85, 0x3decc546),
        (12345.671, 32.01, 0x3e0ab540),
        (-1.3, -1.7, 0xbe87c306),
    ] {
        assert_eq!(n.noise2d(x, y).to_bits(), bits);
    }
}

#[test]
fn empty_and_overflowing_grids() {
    let n = HyperNoise::new();
    for fill in [HyperNoise::fill2d, HyperNoise::core_scalar_fill] {
        let mut a = [42.0];
        fill(&n, &mut a, 0., 0., 0., 0., 0, usize::MAX);
        fill(&n, &mut a, 0., 0., 0., 0., usize::MAX, 0);
        assert_eq!(a, [42.]);
        // In release builds this product would wrap to zero without checked_mul.
        let mut buf = [42., 42.];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fill(&n, &mut buf, 0., 0., 1., 1., 2, usize::MAX / 2 + 1);
        }));
        assert!(result.is_err());
        assert_eq!(buf, [42., 42.]);
    }
}

#[test]
fn periodicity_on_lattice() {
    // Check exact periodicity only where translation by 256 is exact in f32.
    // Arbitrary steps can lose low bits during translation.
    let n = HyperNoise::new();
    for &dx in &[0.25f32, 0.3125, 0.5, 1.0] {
        for j in 0..64i32 {
            for i in 0..64i32 {
                let x = i as f32 * dx;
                let y = j as f32 * dx;
                let v0 = n.noise2d(x, y);
                let v1 = n.noise2d(x + 256.0, y);
                let v2 = n.noise2d(x, y + 256.0);
                assert_eq!(v0.to_bits(), v1.to_bits(), "X periodicity failed");
                assert_eq!(v0.to_bits(), v2.to_bits(), "Y periodicity failed");
            }
        }
    }
    // Sample one cell at 1/256 spacing and translate it by a full period.
    for y in 0..256usize {
        let yf = y as f32 / 256.0;
        for x in 0..256usize {
            let xf = x as f32 / 256.0;
            let v0 = n.noise2d(xf, yf);
            assert_eq!(
                v0.to_bits(),
                n.noise2d(xf + 256.0, yf).to_bits(),
                "X period at ({xf},{yf})"
            );
            assert_eq!(
                v0.to_bits(),
                n.noise2d(xf, yf + 256.0).to_bits(),
                "Y period at ({xf},{yf})"
            );
        }
    }
}

#[test]
fn continuity() {
    // Small coordinate changes should give small changes in the output.
    let n = HyperNoise::new();
    let eps = 1e-3f32;
    let mut max_delta = 0.0f32;
    for j in 0..200 {
        for i in 0..200 {
            let x = i as f32 * 0.313;
            let y = j as f32 * 0.271;
            let d = (n.noise2d(x + eps, y) - n.noise2d(x, y))
                .abs()
                .max((n.noise2d(x, y + eps) - n.noise2d(x, y)).abs());
            max_delta = max_delta.max(d);
        }
    }
    assert!(
        max_delta < 0.05,
        "continuity check failed, max_delta = {max_delta}"
    );
}

#[test]
fn fill_matches_fastnoise_style_api() {
    // The convenience API uses the same step on both axes.
    let n = HyperNoise::new();
    let mut a = vec![0.0f32; 128 * 64];
    let mut b = vec![0.0f32; 128 * 64];
    n.gen_uniform_grid2d(&mut a, 10.0, -5.0, 128, 64, 0.05);
    n.fill2d(&mut b, 10.0, -5.0, 0.05, 0.05, 128, 64);
    assert_eq!(a, b);
}

#[test]
#[should_panic(expected = "out.len() < width * height")]
fn fill_panics_on_small_buffer() {
    let n = HyperNoise::new();
    let mut out = vec![0.0f32; 10];
    n.fill2d(&mut out, 0.0, 0.0, 0.1, 0.1, 100, 100);
}
