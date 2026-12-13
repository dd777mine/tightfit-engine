//! Builds kernels/vision/vision_cpu.cpp on Linux with AVX2+FMA. Skipped on Windows (cargo check).
use std::{env, path::PathBuf, process::Command};

fn main() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../kernels/vision");
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rustc-check-cfg=cfg(vision_native)");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    let compiler = ["g++", "clang++"].into_iter().find(|c| Command::new(c).arg("--version").output().is_ok());
    let Some(cc) = compiler else { return };
    let src = dir.join("vision_cpu.cpp");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("vision_cpu.o");
    let lib = out.join("libtfvision.a");
    let mut key = std::fs::read(&src).unwrap();
    let stb = dir.join("stb_image.h");
    if stb.exists() {
        key.extend(std::fs::read(&stb).unwrap());
    }
    let stamp = obj.with_extension("src");
    if !(obj.exists() && std::fs::read(&stamp).is_ok_and(|s| s == key)) {
        let _ = std::fs::remove_file(&stamp);
        let st =
            Command::new(cc).args(["-O3", "-std=c++17", "-march=znver2", "-mavx2", "-mfma", "-mf16c", "-fPIC", "-Wall", "-Wno-unused-function", "-c"]).arg(&src).arg("-o").arg(&obj).status().unwrap();
        assert!(st.success(), "{cc} vision_cpu.cpp failed");
        std::fs::write(&stamp, key).unwrap();
    }
    let _ = std::fs::remove_file(&lib);
    assert!(Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().unwrap().success());
    println!("cargo:rustc-cfg=vision_native");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tfvision");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
