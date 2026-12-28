use std::env;
use std::path::PathBuf;

fn collect_c(dir: &PathBuf, out: &mut Vec<PathBuf>) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("c") {
                out.push(p);
            }
        }
    }
}

fn main() {
    // Repo root relative to this crate (bindings/rust). For a published crate the C sources
    // are vendored under csrc/ — fall back to that if ../../src is absent.
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let mut root = manifest.join("../..");
    if !root.join("src").is_dir() {
        root = manifest.join("csrc"); // vendored layout (for crates.io)
    }
    let src = root.join("src");
    let include = root.join("include");

    let mut files = Vec::new();
    collect_c(&src, &mut files);
    collect_c(&src.join("kernels"), &mut files);
    collect_c(&src.join("tokenizer"), &mut files);

    let mut b = cc::Build::new();
    b.files(&files).include(&include).include(&src).opt_level(3).flag("-ffp-contract=off");

    // No -march flags: the engine picks the best instruction set at run time.
    b.compile("fte");

    // headers too: kernels_impl.h and unicode_tables.h hold real code
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed={}", include.display());

    // math + pthreads
    println!("cargo:rustc-link-lib=m");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=pthread");
    }
}
