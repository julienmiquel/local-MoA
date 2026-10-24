use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap();
    let llama_include = repo_root.join("llama.cpp/include");
    let ggml_include = repo_root.join("llama.cpp/ggml/include");
    let llama_lib_dir = repo_root.join("llama.cpp/build/bin");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed=src/c_shim.c");
    println!("cargo:rerun-if-changed=build.rs");

    let c_shim_src = manifest_dir.join("src/c_shim.c");
    let c_shim_obj = out_dir.join("c_shim.o");
    let c_shim_lib = out_dir.join("libc_shim.a");

    let status = Command::new("clang")
        .args([
            "-O3",
            "-mcpu=native",
            "-ffast-math",
            "-fPIC",
            "-std=c11",
            "-I",
            llama_include.to_str().unwrap(),
            "-I",
            ggml_include.to_str().unwrap(),
            "-c",
            c_shim_src.to_str().unwrap(),
            "-o",
            c_shim_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute clang to compile c_shim.c");
    assert!(status.success(), "clang failed to compile c_shim.c");

    let ar_status = Command::new("ar")
        .args([
            "crs",
            c_shim_lib.to_str().unwrap(),
            c_shim_obj.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute ar for libc_shim.a");
    assert!(ar_status.success(), "ar failed to create libc_shim.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=c_shim");

    println!("cargo:rustc-link-search=native={}", llama_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=ggml-base");
    println!("cargo:rustc-link-lib=dylib=ggml-metal");
    println!("cargo:rustc-link-lib=dylib=ggml-cpu");
    println!("cargo:rustc-link-lib=dylib=ggml-blas");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", llama_lib_dir.display());
}
