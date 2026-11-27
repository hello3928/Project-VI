//! Profile-guided builds (`cargo xtask pgo`) trained on title runs.

/// Writes the profile counters of a build instrumented by `cargo xtask pgo
/// instrument` (built with `--cfg pvi_pgo`) and starts them over from zero;
/// in any other build it does nothing.
///
/// The profile runtime writes its counters at a normal exit only. A title
/// run ends with `TerminateProcess` (the console's end, a removed device,
/// the title's own call) or `std::process::exit`, and neither runs exit
/// handlers, so the callers call this right before. Each write is merged
/// into the profile file, so the counters start over after it: a later
/// write adds only what ran since, and nothing is counted twice.
pub fn write_pgo_profile() {
    #[cfg(pvi_pgo)]
    {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> i32;
            fn __llvm_profile_reset_counters();
        }
        // SAFETY: the profile runtime is linked into every instrumented
        // build; both functions take nothing and may run more than once.
        unsafe {
            if __llvm_profile_write_file() == 0 {
                __llvm_profile_reset_counters();
            }
        }
    }
}

/// Runs only in an instrumented test build:
/// `cargo test -p pvi-core --config "target.x86_64-pc-windows-msvc.rustflags = ['-Cprofile-generate=<dir>', '--cfg', 'pvi_pgo']"`
/// with `PVI_PGO_TEST_DIR=<dir>`.
#[cfg(all(test, pvi_pgo))]
mod tests {
    /// The profile is in its file once written, before the process ends.
    #[test]
    fn the_profile_is_written_before_the_process_ends() {
        let dir =
            std::env::var_os("PVI_PGO_TEST_DIR").expect("PVI_PGO_TEST_DIR: the profile folder");
        super::write_pgo_profile();
        let written = std::fs::read_dir(dir).unwrap().flatten().any(|e| {
            e.path().extension().is_some_and(|x| x == "profraw")
                && e.metadata().is_ok_and(|m| m.len() > 0)
        });
        assert!(written, "a profile written");
    }
}
