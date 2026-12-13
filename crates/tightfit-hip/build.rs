//! Builds kernels/hip/*.cpp with hipcc. Without hipcc (a machine without ROCm) the crate is only type-checked.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../kernels/hip");
    println!("cargo:rerun-if-changed={}", dir.display());
    println!("cargo:rustc-check-cfg=cfg(hip)");
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    if Command::new("hipcc").arg("--version").output().is_err() {
        stubs(&dir.join("../.."));
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mut objs = Vec::new();
    // Shared kernels lie in the root, model kernels in their own folders
    let all = |ext: &str| {
        let dirs = [dir.clone(), dir.join("qwen4")];
        let mut v: Vec<_> = dirs.iter().flat_map(|d| std::fs::read_dir(d).unwrap()).map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == ext)).collect();
        v.sort();
        v
    };
    let (files, heads) = (all("cpp"), all("h"));
    let mut jobs = Vec::new();
    for f in files {
        let o = out.join(f.file_stem().unwrap()).with_extension("o");
        // Rebuild only what changed: the stamp is the contents of the file and of all headers
        let mut key = std::fs::read(&f).unwrap();
        // Model headers do not affect the kernels in the root
        let own = f.parent().unwrap();
        heads.iter().filter(|h| h.parent().unwrap() == dir || h.parent().unwrap() == own).for_each(|h| key.extend(std::fs::read(h).unwrap()));
        let stamp = o.with_extension("src");
        if !(o.exists() && std::fs::read(&stamp).is_ok_and(|s| s == key)) {
            let _ = std::fs::remove_file(&stamp);
            let job = Command::new("hipcc").args(["-O3", "-std=c++17", "-fPIC", "-Wall", "-Werror=uninitialized", "--offload-arch=gfx90c", "-c"]).arg(&f).arg("-o").arg(&o).spawn().unwrap();
            jobs.push((job, f.clone(), stamp, key));
        }
        objs.push(o);
    }
    for (mut j, f, stamp, key) in jobs {
        assert!(j.wait().unwrap().success(), "hipcc: {}", f.display());
        std::fs::write(stamp, key).unwrap();
    }
    let lib = out.join("libtfhip.a");
    let _ = std::fs::remove_file(&lib);
    assert!(Command::new("ar").arg("crs").arg(&lib).args(&objs).status().unwrap().success());
    println!("cargo:rustc-cfg=hip");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tfhip");
    println!("cargo:rustc-link-search=native=/opt/rocm/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=hsa-runtime64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

/// Without hipcc (CI, a machine with no GPU) stubs are built instead of kernels so that host tests link.
/// Each returns an error; the list is taken from the `extern "C"` declarations in the crates
fn stubs(root: &std::path::Path) {
    let mut c = String::from("static const char *NO_GPU = \"[tightfit-engine] built without hipcc: no GPU support\";\n");
    let mut seen = std::collections::BTreeSet::new();
    for f in ["tightfit-hip/src/ffi.rs", "tightfit-hip/src/lib.rs", "tightfit-qwen4/src/ffi.rs", "tightfit-qwen4/src/vision.rs"] {
        let path = root.join("crates").join(f);
        println!("cargo:rerun-if-changed={}", path.display());
        let text = std::fs::read_to_string(&path).unwrap();
        let mut inside = false;
        let mut cpu = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with("extern \"C\" {") {
                // The block under cfg(vision_native) is implemented on the CPU and needs no stubs
                inside = !cpu;
                continue;
            }
            cpu = t == "#[cfg(vision_native)]";
            if inside && line.starts_with('}') {
                inside = false;
            }
            let Some(rest) = inside.then_some(t).and_then(|t| t.split_once("fn ")).map(|x| x.1) else { continue };
            let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            // Only kernels: other declarations in these blocks come from system libraries
            if (name.starts_with("tf_") || name.starts_with("q4_")) && seen.insert(name.clone()) {
                if name == "tf_error" || name == "tf_prof_report" {
                    c.push_str(&format!("const char *{name}(void) {{ return NO_GPU; }}\n"));
                } else {
                    c.push_str(&format!("int {name}(void) {{ return 1; }}\n"));
                }
            }
        }
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (src, obj, lib) = (out.join("stubs.c"), out.join("stubs.o"), out.join("libtfstubs.a"));
    std::fs::write(&src, c).unwrap();
    let _ = std::fs::remove_file(&lib);
    assert!(Command::new("cc").args(["-c", "-fPIC"]).arg(&src).arg("-o").arg(&obj).status().unwrap().success());
    assert!(Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().unwrap().success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=tfstubs");
}
