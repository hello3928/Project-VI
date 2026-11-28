//! Ctrl+C: the user's way to end a running title.
//!
//! The first Ctrl+C (or Ctrl+Break, or closing the console) ends the title
//! with `STATUS_CONTROL_C_EXIT`, through the runtime's exit signal, so the
//! runner tears down in order. A second one, while that is under way, is
//! left to Windows, which ends the process at once.

use anyhow::{Result, bail};
use windows_sys::Win32::System::Console::{
    CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, SetConsoleCtrlHandler,
};
use windows_sys::core::BOOL;

use crate::execute::INTERRUPTED_EXIT_CODE;

/// Installs the handler for the rest of the process.
///
/// # Errors
/// When Windows refuses it.
pub fn install() -> Result<()> {
    // SAFETY: `on_control` has the handler signature and lives as long as
    // the process.
    if unsafe { SetConsoleCtrlHandler(Some(on_control), 1) } == 0 {
        bail!(
            "SetConsoleCtrlHandler failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

/// Runs on a thread Windows makes for the event.
extern "system" fn on_control(event: u32) -> BOOL {
    if !matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT) {
        return 0;
    }
    let first = vi_hle::runtime()
        .exit_signal()
        .request(INTERRUPTED_EXIT_CODE);
    if first {
        eprintln!("pvi-next: interrupted, ending the title (again to end at once)");
    }
    // Handled the first time; the default handler ends the process after.
    i32::from(first)
}
