// Compiles the FLINT driver (csrc/refs_flint.c) into a static library, or csrc/stub.c in its
// place where FLINT is not found (mf_have() then answers 0 and the FLINT rows are left out).
//
// Search paths: MB_INCLUDE and MB_LIBDIR (colon-separated, set by run.sh from pkg-config on
// Linux), then /opt/homebrew, /usr/local and /usr. Compiler: CC (default cc), at -O3 and
// -mcpu=native (aarch64) or -march=native (x86_64). MB_NO_FLINT=1 leaves FLINT out.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn split(var: &str) -> Vec<PathBuf> {
    env::var(var)
        .ok()
        .map(|s| s.split(':').filter(|p| !p.is_empty()).map(PathBuf::from).collect())
        .unwrap_or_default()
}

fn compile(compiler: &str, flags: &[String], src: &Path, obj: &Path) -> bool {
    let st = Command::new(compiler).args(flags).arg("-c").arg(src).arg("-o").arg(obj).status();
    matches!(st, Ok(s) if s.success())
}

fn main() {
    for f in ["csrc/refs_flint.c", "csrc/stub.c", "build.rs"] {
        println!("cargo:rerun-if-changed={f}");
    }
    for v in ["MB_INCLUDE", "MB_LIBDIR", "CC", "MB_NO_FLINT"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let tune = if arch == "aarch64" { "-mcpu=native" } else { "-march=native" };

    let mut inc = split("MB_INCLUDE");
    let mut lib = split("MB_LIBDIR");
    for p in ["/opt/homebrew", "/usr/local", "/usr"] {
        inc.push(PathBuf::from(p).join("include"));
        lib.push(PathBuf::from(p).join("lib"));
    }
    lib.push(PathBuf::from(format!("/usr/lib/{arch}-linux-gnu")));
    // The compiler's own directories are searched for the headers but not passed with -I.
    let system = [PathBuf::from("/usr/include"), PathBuf::from(format!("/usr/include/{arch}-linux-gnu"))];

    let base: Vec<String> = vec!["-O3".into(), tune.into(), "-fPIC".into()];
    let obj = out.join("refs.o");
    let mut real = false;
    if env::var("MB_NO_FLINT").is_ok() {
        println!("cargo:warning=MB_NO_FLINT is set: no FLINT references");
    } else {
        let h = inc.iter().find(|d| d.join("flint/fmpz_mpoly.h").exists());
        let l = lib.iter().find(|d| ["libflint.dylib", "libflint.so", "libflint.a"].iter().any(|n| d.join(n).exists()));
        match (h, l) {
            (Some(h), Some(l)) => {
                let mut f = base.clone();
                if !system.contains(h) {
                    f.push(format!("-I{}", h.display()));
                }
                if compile(&cc, &f, Path::new("csrc/refs_flint.c"), &obj) {
                    real = true;
                    println!("cargo:rustc-link-search=native={}", l.display());
                    if os == "macos" {
                        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", l.display());
                    }
                    println!("cargo:rustc-link-lib=dylib=flint");
                    println!("cargo:rustc-link-lib=dylib=gmp");
                } else {
                    println!("cargo:warning=FLINT found but refs_flint.c did not compile: no FLINT references");
                }
            }
            _ => println!("cargo:warning=FLINT not found: no FLINT references"),
        }
    }
    if !real {
        assert!(compile(&cc, &base, Path::new("csrc/stub.c"), &obj), "stub.c");
    }
    let a = out.join("libmprefs.a");
    let _ = std::fs::remove_file(&a);
    let st = Command::new("ar").arg("crs").arg(&a).arg(&obj).status().unwrap();
    assert!(st.success(), "ar");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=mprefs");
}
