use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap();
    let llama_root = env::var_os("LLAMA_CPP_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root.join("llama.cpp"));
    let llama_include = llama_root.join("include");
    let ggml_include = llama_root.join("ggml/include");
    let llama_lib_dir = env::var_os("LLAMA_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| llama_root.join("build/bin"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    println!("cargo:rerun-if-changed=src/c_shim.c");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_LIB_DIR");

    let c_shim_src = manifest_dir.join("src/c_shim.c");
    let c_shim_obj = out_dir.join("c_shim.o");
    let c_shim_lib = out_dir.join("libc_shim.a");

    let cc = env::var("CC").unwrap_or_else(|_| {
        if target_os == "macos" {
            "clang".to_string()
        } else {
            "cc".to_string()
        }
    });

    let mut cc_cmd = Command::new(&cc);
    cc_cmd.arg("-O3");
    if target_os == "macos" {
        cc_cmd.arg("-mcpu=native");
    }
    let status = cc_cmd
        .args([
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
        .expect("Failed to execute C compiler for c_shim.c");
    assert!(status.success(), "C compiler failed to compile c_shim.c");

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
    println!("cargo:rustc-link-lib=dylib=ggml-cpu");

    if target_os == "macos" {
        println!("cargo:rustc-link-lib=dylib=ggml-metal");
        println!("cargo:rustc-link-lib=dylib=ggml-blas");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", llama_lib_dir.display());
    } else {
        if llama_lib_dir.join("libggml-cuda.so").exists() {
            println!("cargo:rustc-link-lib=dylib=ggml-cuda");
        }
        if llama_lib_dir.join("libggml-blas.so").exists() {
            println!("cargo:rustc-link-lib=dylib=ggml-blas");
        }
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", llama_lib_dir.display());
    }
}
