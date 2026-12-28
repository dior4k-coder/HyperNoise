//! Link the optional FastNoise2 C++ adapter when its static archive is available.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_fastnoise2)");
    println!("cargo:rerun-if-env-changed=FN2_LIB");

    let base = Path::new("FastNoise2");
    let lib: PathBuf = std::env::var("FN2_LIB")
        .map(PathBuf::from)
        .unwrap_or_else(|_| base.join("build").join("libFastNoise.a"));

    println!("cargo:rerun-if-changed=shim.cpp");
    println!("cargo:rerun-if-changed={}", lib.display());
    if !lib.exists() {
        assert!(
            std::env::var_os("FN2_LIB").is_none(),
            "FN2_LIB does not exist: {}",
            lib.display()
        );
        println!(
            "cargo:warning=FastNoise2 archive missing at {}. Running HyperNoise alone.",
            lib.display()
        );
        return;
    }
    let lib_dir = lib.canonicalize().unwrap().parent().unwrap().to_path_buf();
    let stem = lib.file_stem().unwrap().to_str().unwrap();
    let lib_stem = stem.strip_prefix("lib").unwrap_or(stem);
    let build_dir = if lib_dir.join("src/fastsimd").exists() {
        lib_dir.clone()
    } else {
        base.join("build")
    };

    let source_dir = build_dir.parent().unwrap_or(base);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("shim.cpp")
        .include(source_dir.join("include"))
        .include(base.join("include"))
        .include(base.join("FastSIMD-dep/include"))
        .include(build_dir.join("_deps/fastsimd-src/include"))
        .include(base.join("build/_deps/fastsimd-src/include"))
        .include(build_dir.join("src/fastsimd/FastSIMD_FastNoise/include"))
        .flag("-std=c++17")
        .flag("-O2")
        .flag("-Wno-unused-parameter")
        .compile("fn2shim");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static={}", lib_stem);
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-cfg=has_fastnoise2");
}
