//! End to end: `pvi-next run --execute` runs the stand-in title
//! (`tests/fixtures/hle-probe` at the repository root: our own code, no
//! game data) until it ends, and exits with the title's code.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "test code: a failed step is a failed test"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// The stand-in title's code when every check passed.
const PASSED: i32 = 42;

/// `STATUS_NOT_IMPLEMENTED`, the code of a title stopped by the trap.
#[expect(clippy::cast_possible_wrap, reason = "an NTSTATUS is a bit pattern")]
const TRAPPED: i32 = 0xC000_0002_u32 as i32;

/// The longest a run may take before it is killed.
const RUN_DEADLINE: Duration = Duration::from_secs(120);

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

/// Builds the fixture into its own target folder (the outer cargo holds
/// the lock on ours) and returns that build's folder.
fn build_probe() -> PathBuf {
    let manifest = repository_root().join("tests/fixtures/hle-probe/Cargo.toml");
    let target = Path::new(env!("CARGO_TARGET_TMPDIR")).join("hle-probe");
    let status = Command::new(env!("CARGO"))
        .args(["build", "--quiet", "--manifest-path"])
        .arg(&manifest)
        .arg("--target-dir")
        .arg(&target)
        .status()
        .unwrap();
    assert!(status.success(), "building hle-probe failed");
    target.join("debug")
}

/// A title folder with the stand-in executable, the DLL it ships and a
/// copy of that DLL nothing imports, which it loads at run time.
fn title_folder(build: &Path) -> tempfile::TempDir {
    let folder = tempfile::tempdir().unwrap();
    for file in ["hle-probe-title.exe", "hle_probe.dll"] {
        std::fs::copy(build.join(file), folder.path().join(file)).unwrap();
    }
    let late = folder.path().join("hle_probe_late.dll");
    std::fs::copy(build.join("hle_probe.dll"), late).unwrap();
    folder
}

/// Runs `pvi-next run <title> --execute <extra> -- alpha "two words"`,
/// killed past [`RUN_DEADLINE`].
fn run_title(folder: &Path, extra: &[&str]) -> Output {
    let data = folder.join("data");
    let mut child = Command::new(env!("CARGO_BIN_EXE_pvi-next"))
        .arg("run")
        .arg(folder.join("hle-probe-title.exe"))
        .arg("--execute")
        .args(extra)
        .args(["--", "alpha", "two words"])
        .env("PVI_GAME_DIR", folder)
        .env("PVI_DATA_DIR", &data)
        .env("PVI_CACHE_DIR", folder.join("cache"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > RUN_DEADLINE {
            child.kill().unwrap();
            panic!("the title did not end within {RUN_DEADLINE:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    child.wait_with_output().unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn the_stand_in_title_runs_to_its_exit_code_and_everything_is_released() {
    let build = build_probe();
    let folder = title_folder(&build);
    let output = run_title(folder.path(), &[]);
    let (stdout, stderr) = (text(&output.stdout), text(&output.stderr));
    assert_eq!(output.status.code(), Some(PASSED), "{stdout}\n{stderr}");
    for line in [
        "alloc hooks    hle-probe-title.exe+",
        "probe: arguments [\"alpha\", \"two words\"]",
        "probe: at exit",
        "probe: late DLL attached 1, tls 8 here, 8 running, 8 after; freed true, gone true",
        "title ended    code 0x2a",
        "unresolved     hle_probe.dll: pvi-probe-missing.dll!PviProbeNotImplemented called 1 times",
        "unmapped       2 images",
        "counts         0 title handles open",
        "0 heap blocks (0 bytes), 0 at-exit functions, 0 crash reports",
    ] {
        assert!(
            stdout.contains(line),
            "missing {line:?} in\n{stdout}\n{stderr}"
        );
    }
    let crashes = folder.path().join("data/hle-probe-title/crashes.log");
    assert!(
        crashes.is_file(),
        "the crash log is made in the title's data"
    );
    let log = std::fs::read_to_string(&crashes).unwrap();
    assert!(!log.contains(" exception "), "and records no fault: {log}");
    assert!(
        log.contains(" s] reporting from ")
            && log.contains(" s] title ended with code 0x2a; teardown follows"),
        "only when reporting began and when the title ended: {log}"
    );
}

#[test]
fn under_the_trap_an_unresolved_call_ends_the_title_with_its_code() {
    let build = build_probe();
    let folder = title_folder(&build);
    let output = run_title(folder.path(), &["--unimplemented", "trap"]);
    let (stdout, stderr) = (text(&output.stdout), text(&output.stderr));
    assert_eq!(output.status.code(), Some(TRAPPED), "{stdout}\n{stderr}");
    assert!(
        !stdout.contains("probe: exit"),
        "the title stopped at the call"
    );
    assert!(stderr.contains("PviProbeNotImplemented"), "{stderr}");
    assert!(stdout.contains("unmapped       2 images"), "{stdout}");
}
