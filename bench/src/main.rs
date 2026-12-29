//! Single-threaded 2D Perlin grid throughput.

use std::time::Instant;

use hypernoise::HyperNoise;

#[cfg(has_fastnoise2)]
extern "C" {
    fn fn2_init() -> bool;
    fn fn2_gen(
        out: *mut f32,
        x_start: f32,
        y_start: f32,
        x_size: i32,
        y_size: i32,
        frequency: f32,
        seed: i32,
    );
    fn fn2_simd_level() -> i32;
    fn fn2_simd_name() -> *const std::os::raw::c_char;
}

#[cfg(has_fastnoise2)]
fn fn2_level_name() -> String {
    unsafe {
        let p = fn2_simd_name();
        if p.is_null() {
            return format!("level {}", fn2_simd_level());
        }
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

fn bench(mut f: impl FnMut(&mut [f32]), out: &mut [f32], reps: usize) -> f64 {
    out.fill(f32::NAN);
    for _ in 0..3 {
        f(std::hint::black_box(out));
    }
    assert!(out.iter().all(|v| v.is_finite()));
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        f(std::hint::black_box(out));
        std::hint::black_box(&*out);
        times.push(start.elapsed());
    }
    times.sort_unstable();
    out.len() as f64 / times[reps / 2].as_secs_f64() / 1e6
}

fn main() {
    let csv = std::env::args().any(|a| a == "--csv");
    let scalar = std::env::args().any(|a| a == "--scalar");
    let noise = HyperNoise::new();
    #[cfg(not(target_arch = "x86_64"))]
    let simd = false;
    #[cfg(target_arch = "x86_64")]
    let simd = !cfg!(feature = "force-scalar")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");

    #[cfg(has_fastnoise2)]
    let level = unsafe {
        assert!(fn2_init(), "No compatible FastNoise2 implementation");
        fn2_level_name()
    };
    #[cfg(not(has_fastnoise2))]
    let level = "unavailable".to_owned();
    if csv {
        assert!(
            simd && level == "AVX2",
            "CSV comparison requires both AVX2 implementations"
        );
    }
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpu
        .lines()
        .find_map(|line| line.strip_prefix("model name")?.split_once(':'))
        .map_or("unknown CPU", |(_, name)| name.trim());
    eprintln!("CPU: {model}");
    eprintln!(
        "HyperNoise: {}, FastNoise2: {level}",
        if simd { "AVX2+FMA" } else { "scalar" }
    );
    if !csv {
        println!("2D Perlin, one thread, median throughput in millions of samples/s");
        println!("Origin (3.125, -7.375), FastNoise2 scale 1, seed 1337");
        print!(" Grid      Step  HyperNoise  FastNoise2   Ratio");
        if scalar {
            print!("   Reference");
        }
        println!();
    }
    for (w, freq) in [
        (1024, 0.001),
        (1024, 0.02),
        (1024, 0.05),
        (1024, 0.125),
        (1024, 0.25),
        (1024, 0.333),
        (1024, 0.5),
        (1024, 0.999),
        (1024, 1.0),
        (1024, 1.31),
        (1024, 2.0),
        (2048, 0.02),
    ] {
        let (x, y) = (3.125, -7.375);
        let mut out = vec![0.0; w * w];
        let reps = if w > 1024 { 15 } else { 25 };
        let ours = bench(
            |o| noise.gen_uniform_grid2d(o, x, y, w, w, freq),
            &mut out,
            reps,
        );
        assert!(out.iter().any(|&v| v != 0.0));
        #[cfg(has_fastnoise2)]
        let theirs = {
            let rate = bench(
                |o| unsafe {
                    // The buffer holds w*w floats and both dimensions fit in i32.
                    fn2_gen(o.as_mut_ptr(), x, y, w as i32, w as i32, freq, 1337);
                },
                &mut out,
                reps,
            );
            assert!(out.iter().any(|&v| v != 0.0));
            Some(rate)
        };
        #[cfg(not(has_fastnoise2))]
        let theirs: Option<f64> = None;
        if let (true, Some(rate)) = (csv, theirs) {
            println!("{w},{freq:.3},{ours:.1},{rate:.1}");
            continue;
        }
        print!("{w:4}²   {freq:6.3}  {ours:10.1}");
        if let Some(rate) = theirs {
            print!("  {rate:10.1}   {:5.2}x", ours / rate);
        } else {
            print!("         n/a      n/a");
        }
        if scalar {
            let rate = bench(
                |o| noise.core_scalar_fill(o, x, y, freq, freq, w, w),
                &mut out,
                reps,
            );
            print!("   {rate:7.1}");
        }
        println!();
    }
}
