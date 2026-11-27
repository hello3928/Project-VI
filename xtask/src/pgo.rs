//! Profile-guided optimization of `victory.exe`, built on the user's machine.
//!
//! `cargo xtask pgo instrument` builds an instrumented `victory.exe`; running
//! it (for example `translate --cache` over the user's shader pack) writes
//! `.profraw` files; `cargo xtask pgo build` merges them and rebuilds with
//! the profile. Profiles are derived from running the user's files, so they
//! live in the cache folder and never in the repository (rule #1).
//!
//! The flags go through `RUSTFLAGS` with an explicit `--target`, so they
//! reach only the target's crates, not build scripts or proc macros.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};

const TARGET: &str = "x86_64-pc-windows-msvc";

#[derive(clap::Subcommand)]
pub enum Pgo {
    /// Build an instrumented `victory.exe`; running it writes `.profraw`
    /// files into the profile folder.
    Instrument {
        /// Profile folder (default: the cache folder's `pgo`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Merge the `.profraw` files and build `victory.exe` with the profile.
    Build {
        /// Profile folder (default: the cache folder's `pgo`).
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

pub fn run(root: &Path, cmd: Pgo) -> Result<()> {
    match cmd {
        Pgo::Instrument { dir } => {
            let dir = profile_dir(root, dir)?;
            let raw = dir.join("raw");
            if raw.exists() {
                std::fs::remove_dir_all(&raw)
                    .with_context(|| format!("clearing old profiles in {}", raw.display()))?;
            }
            std::fs::create_dir_all(&raw)?;
            let flags = format!("-Cprofile-generate={}", raw.display());
            let exe = build(root, "pgo-instrumented", &flags)?;
            println!("instrumented {}", exe.display());
            println!("profiles     {}", raw.display());
            println!(
                "next: run it on a typical workload (for example `translate --cache` over \
                 your shader pack), then `cargo xtask pgo build`"
            );
            Ok(())
        }
        Pgo::Build { dir } => {
            let dir = profile_dir(root, dir)?;
            let raw = dir.join("raw");
            let files = profraws(&raw)?;
            ensure!(
                !files.is_empty(),
                "no .profraw files in {}: run the instrumented build first",
                raw.display()
            );
            let merged = dir.join("merged.profdata");
            let status = Command::new(profdata(root)?)
                .arg("merge")
                .arg("-o")
                .arg(&merged)
                .args(&files)
                .status()
                .context("running llvm-profdata")?;
            ensure!(status.success(), "llvm-profdata merge failed");
            println!(
                "merged       {} profiles into {}",
                files.len(),
                merged.display()
            );
            // A function changed since training is built without its
            // profile; say so instead of failing.
            let flags = format!(
                "-Cprofile-use={} -Cllvm-args=-pgo-warn-mismatch",
                merged.display()
            );
            let exe = build(root, "pgo", &flags)?;
            println!("optimized    {}", exe.display());
            Ok(())
        }
    }
}

/// `cargo build --release -p victory` into its own target folder, so the
/// plain release build is not rebuilt each time.
fn build(root: &Path, name: &str, flags: &str) -> Result<PathBuf> {
    let target_dir = target_dir(root).join(name);
    let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args([
            "build",
            "--release",
            "--locked",
            "-p",
            "victory",
            "--target",
            TARGET,
        ])
        .arg("--target-dir")
        .arg(&target_dir)
        .env("RUSTFLAGS", flags)
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .current_dir(root)
        .status()
        .context("running cargo build")?;
    ensure!(status.success(), "cargo build failed");
    Ok(target_dir.join(TARGET).join("release").join("victory.exe"))
}

fn target_dir(root: &Path) -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("target"), PathBuf::from)
}

/// The profile folder: `--dir`, else `VICTORY_CACHE_DIR/pgo`, else
/// `%LOCALAPPDATA%/victory/cache/pgo`. Refused inside the repository.
fn profile_dir(root: &Path, dir: Option<PathBuf>) -> Result<PathBuf> {
    let dir = match dir {
        Some(d) => d,
        None => std::env::var_os("VICTORY_CACHE_DIR")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("LOCALAPPDATA")
                    .map(|l| PathBuf::from(l).join("victory").join("cache"))
            })
            .context("no cache folder: set VICTORY_CACHE_DIR or pass --dir")?
            .join("pgo"),
    };
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let resolved = std::fs::canonicalize(&dir)?;
    if resolved.starts_with(std::fs::canonicalize(root)?) {
        bail!(
            "{} is inside the repository; profiles come from your files and must stay outside it",
            dir.display()
        );
    }
    // Without the `\\?\` prefix canonicalize adds: the path goes into
    // compiler flags and is printed for the user.
    Ok(resolved
        .to_str()
        .and_then(|s| s.strip_prefix(r"\\?\"))
        .filter(|s| !s.starts_with("UNC"))
        .map_or(resolved.clone(), PathBuf::from))
}

fn profraws(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "profraw") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

/// `llvm-profdata` from the toolchain's `llvm-tools` component, which must
/// match the compiler's LLVM.
fn profdata(root: &Path) -> Result<PathBuf> {
    let out = Command::new("rustc")
        .args(["--print", "sysroot"])
        .current_dir(root)
        .output()
        .context("running rustc --print sysroot")?;
    ensure!(out.status.success(), "rustc --print sysroot failed");
    let sysroot = PathBuf::from(String::from_utf8(out.stdout)?.trim());
    let exe = sysroot
        .join("lib/rustlib")
        .join(TARGET)
        .join("bin/llvm-profdata.exe");
    ensure!(
        exe.is_file(),
        "{} not found: run `rustup component add llvm-tools`",
        exe.display()
    );
    Ok(exe)
}
