//! The package area (`XPackage`): the title's own installation, complete.
//!
//! **The console's contract.** A title asks for its package's identifier,
//! whether it runs packaged, and watches the installation of its chunks
//! (monitors, progress, availability by selector, installing more). It
//! may mount, enumerate and uninstall other packages (content, add-ons).
//!
//! **What we do.** The package is the folder of the title's executable
//! (`G:` to the title), fully installed: its identifier is the title id in
//! hex, every chunk is ready, progress is complete (the folder's size,
//! counted once with a bounded walk), and installing or uninstalling
//! chunks completes at once without touching the folder. No other package
//! is installed: mounting fails, enumerating finds none, uninstalling is
//! refused. A monitor is a fixed handle: closing it holds nothing.
//!
//! **What is unknown.** The console's answer for a selector the package's
//! layout lacks (an invalid-selector error); here every selector is
//! installed.

use std::path::{Path, PathBuf};

use crate::boundary::{TitleStr, guard};
use crate::com::{CBool, E_INVALIDARG, HRESULT, Methods, S_OK, c_bool, hresult, write_out};

use super::async_call::{AsyncBlock, bytes_of};
use super::gdk;
use super::object::{AreaObject, Interface, This, add_ref, missing, put, put_string, token};

/// The package provider.
pub(crate) const PROVIDER: u128 = 0xaf40_6016_e850_4aa8_a88d_2f3d_cb9d_ac7e;
/// The interface as Grand Theft Auto VI asks for it; its slots up to 0xd0
/// take the public API's arguments in order, 0x110 uninstalls a package,
/// 0x128/0x130 mount one, 0x138 enumerates packages.
pub(crate) const IID_2026: u128 = 0x0b9d_556e_ab70_43f4_baa0_9999_ac4c_b040;

/// The documented "could not resolve an identifier for the package".
pub(crate) const NO_PACKAGE: HRESULT = hresult(0x8924_5208);
/// `XPackageChunkAvailability::Ready`.
const READY: u32 = 0;
/// The most entries counted for the package's size.
pub(crate) const MAX_COUNTED_ENTRIES: usize = 1 << 16;

/// The installation monitor handle: one complete installation.
static MONITOR: u8 = 0;
/// Identities of our async calls, told apart by address.
static INSTALL: u8 = 0;
static MOUNT: u8 = 0;

fn identity(marker: &'static u8) -> usize {
    std::ptr::from_ref(marker) as usize
}

fn monitor() -> usize {
    identity(&MONITOR)
}

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("package", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 1] = [Interface::new(PROVIDER, IID_2026, &OBJECT)];

/// The package's identifier: the title id, eight hex digits.
pub(crate) fn identifier() -> String {
    format!("{:08X}", gdk().manifest().title_id)
}

/// Whether the title's identifier string names our package.
///
/// # Safety
///
/// `id` is null or a NUL-terminated string.
unsafe fn is_ours(id: *const u8) -> bool {
    // SAFETY: the caller's promise.
    let id = unsafe { TitleStr::narrow(id) };
    id.read()
        .ok()
        .flatten()
        .is_some_and(|id| id.eq_ignore_ascii_case(identifier().as_bytes()))
}

/// `S_OK` for our package, [`NO_PACKAGE`] for any other.
///
/// # Safety
///
/// As [`is_ours`].
unsafe fn ours_or_none(id: *const u8) -> HRESULT {
    // SAFETY: the caller's promise.
    if unsafe { is_ours(id) } {
        S_OK
    } else {
        NO_PACKAGE
    }
}

/// The bytes under `root`, walked with an explicit stack, at most
/// [`MAX_COUNTED_ENTRIES`] entries.
pub(crate) fn folder_bytes(root: &Path) -> u64 {
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    let (mut bytes, mut entries) = (0_u64, 0_usize);
    while let Some(folder) = stack.pop() {
        let Ok(listing) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in listing.flatten() {
            entries += 1;
            if entries > MAX_COUNTED_ENTRIES {
                return bytes;
            }
            match entry.metadata() {
                Ok(meta) if meta.is_dir() => stack.push(entry.path()),
                Ok(meta) => bytes = bytes.saturating_add(meta.len()),
                Err(_) => {}
            }
        }
    }
    bytes
}

extern "system" fn current_identifier(_: This, size: usize, buffer: *mut u8) -> HRESULT {
    guard(
        "XPackageGetCurrentProcessPackageIdentifier",
        E_INVALIDARG,
        || {
            // SAFETY: the title's buffer of `size` bytes.
            unsafe { put_string(identifier().as_bytes(), size, buffer, std::ptr::null_mut()) }
        },
    )
}

extern "system" fn is_packaged(_: This) -> CBool {
    c_bool(true)
}

extern "system" fn create_monitor(
    _: This,
    id: *const u8,
    _selector_count: u32,
    _selectors: usize,
    _interval_ms: u32,
    _queue: usize,
    out: *mut usize,
) -> HRESULT {
    guard("XPackageCreateInstallationMonitor", E_INVALIDARG, || {
        // SAFETY: the title's identifier string.
        if !unsafe { is_ours(id) } {
            return NO_PACKAGE;
        }
        // SAFETY: null or room for a handle.
        unsafe { put(out, monitor()) }
    })
}

extern "system" fn close_monitor(_: This, _: usize) {}

/// `XPackageInstallationProgress`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Progress {
    /// Bytes in the package.
    pub total_bytes: u64,
    /// Bytes installed.
    pub installed_bytes: u64,
    /// Bytes needed to launch.
    pub launch_bytes: u64,
    /// Whether the title can launch.
    pub launchable: u8,
    /// Whether installation is complete.
    pub completed: u8,
}

extern "system" fn progress(_: This, _: usize, out: *mut Progress) {
    guard("XPackageGetInstallationProgress", (), || {
        let bytes = gdk().package_bytes();
        let progress = Progress {
            total_bytes: bytes,
            installed_bytes: bytes,
            launch_bytes: bytes,
            launchable: 1,
            completed: 1,
        };
        // SAFETY: null or room for the progress.
        unsafe { write_out(out, progress) };
    });
}

/// The installation is complete: its progress never changes.
extern "system" fn register_progress(
    _: This,
    _monitor: usize,
    _context: usize,
    _callback: usize,
    out: *mut u64,
) -> HRESULT {
    // SAFETY: null or room for a token.
    guard(
        "XPackageRegisterInstallationProgressChanged",
        E_INVALIDARG,
        || unsafe { put(out, token()) },
    )
}

extern "system" fn unregister_progress(
    _: This,
    _monitor: usize,
    _token: u64,
    _wait: CBool,
) -> CBool {
    c_bool(true)
}

extern "system" fn find_availability(
    _: This,
    id: *const u8,
    _selector_count: u32,
    _selectors: usize,
    out: *mut u32,
) -> HRESULT {
    guard("XPackageFindChunkAvailability", E_INVALIDARG, || {
        // SAFETY: the title's identifier string.
        if !unsafe { is_ours(id) } {
            return NO_PACKAGE;
        }
        // SAFETY: null or room for the availability.
        unsafe { put(out, READY) }
    })
}

extern "system" fn change_order(_: This, id: *const u8, _count: u32, _selectors: usize) -> HRESULT {
    // SAFETY: the title's identifier string.
    guard("XPackageChangeChunkInstallOrder", E_INVALIDARG, || unsafe {
        ours_or_none(id)
    })
}

/// Everything is installed: done at once, the result is a monitor.
extern "system" fn install_chunks_async(
    _: This,
    id: *const u8,
    _count: u32,
    _selectors: usize,
    _interval_ms: u32,
    _suppress_confirmation: CBool,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XPackageInstallChunksAsync", E_INVALIDARG, || {
        // SAFETY: the title's identifier string.
        let result = if unsafe { is_ours(id) } {
            Ok(bytes_of(&monitor()))
        } else {
            Err(NO_PACKAGE)
        };
        gdk().tasks().finished(block, identity(&INSTALL), result)
    })
}

extern "system" fn install_chunks_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut usize,
) -> HRESULT {
    guard("XPackageInstallChunksResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, identity(&INSTALL), out)
    })
}

/// Nothing to download.
extern "system" fn estimate_download(
    _: This,
    id: *const u8,
    _count: u32,
    _selectors: usize,
    bytes: *mut u64,
    confirm: *mut CBool,
) -> HRESULT {
    guard("XPackageEstimateDownloadSize", E_INVALIDARG, || {
        // SAFETY: the title's identifier string.
        if !unsafe { is_ours(id) } {
            return NO_PACKAGE;
        }
        // SAFETY: null or room for a bool.
        unsafe { write_out(confirm, 0) };
        // SAFETY: null or room for a size.
        unsafe { put(bytes, 0) }
    })
}

/// Accepted; nothing is removed (the package folder is the user's).
extern "system" fn uninstall_chunks(
    _: This,
    id: *const u8,
    _count: u32,
    _selectors: usize,
) -> HRESULT {
    // SAFETY: the title's identifier string.
    guard("XPackageUninstallChunks", E_INVALIDARG, || unsafe {
        ours_or_none(id)
    })
}

/// Mount handles only come from mounting another package: there is none.
extern "system" fn mount_path(_: This, _: usize, _: usize, _: *mut u8) -> HRESULT {
    E_INVALIDARG
}

extern "system" fn close_mount(_: This, _: usize) {}

/// Only other packages are uninstalled this way, and none is installed.
extern "system" fn uninstall_package(_: This, _id: *const u8) -> CBool {
    tracing::info!("package uninstall refused: none is installed");
    c_bool(false)
}

extern "system" fn mount_async(_: This, _id: *const u8, block: *mut AsyncBlock) -> HRESULT {
    guard("XPackageMountWithUiAsync", E_INVALIDARG, || {
        tracing::info!("package mount: not installed");
        gdk()
            .tasks()
            .finished(block, identity(&MOUNT), Err(NO_PACKAGE))
    })
}

extern "system" fn mount_result(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XPackageMountWithUiResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, identity(&MOUNT), out)
    })
}

/// No package but ours is installed, and enumerating lists only others.
extern "system" fn enumerate(
    _: This,
    kind: u32,
    _scope: u32,
    _context: usize,
    _callback: usize,
) -> HRESULT {
    tracing::debug!(kind, "packages enumerated: none");
    S_OK
}

/// The area's method table.
static METHODS: Methods<40> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    current_identifier as *const (),    // 0x18
    is_packaged as *const (),           // 0x20
    create_monitor as *const (),        // 0x28
    close_monitor as *const (),         // 0x30
    progress as *const (),              // 0x38
    missing::<8> as *const (),          // 0x40 update a monitor
    register_progress as *const (),     // 0x48
    unregister_progress as *const (),   // 0x50
    missing::<11> as *const (),         // 0x58 user locale
    find_availability as *const (),     // 0x60
    missing::<13> as *const (),         // 0x68 enumerate chunk availability
    change_order as *const (),          // 0x70
    missing::<15> as *const (),         // 0x78 install chunks
    install_chunks_async as *const (),  // 0x80
    install_chunks_result as *const (), // 0x88
    estimate_download as *const (),     // 0x90
    uninstall_chunks as *const (),      // 0x98
    missing::<20> as *const (),         // 0xa0
    missing::<21> as *const (),         // 0xa8
    missing::<22> as *const (),         // 0xb0
    missing::<23> as *const (),         // 0xb8 mount (older)
    missing::<24> as *const (),         // 0xc0 mount path size
    mount_path as *const (),            // 0xc8
    close_mount as *const (),           // 0xd0
    missing::<27> as *const (),         // 0xd8
    missing::<28> as *const (),         // 0xe0 enumerate packages (older)
    missing::<29> as *const (),         // 0xe8
    missing::<30> as *const (),         // 0xf0
    missing::<31> as *const (),         // 0xf8
    missing::<32> as *const (),         // 0x100
    missing::<33> as *const (),         // 0x108
    uninstall_package as *const (),     // 0x110
    missing::<35> as *const (),         // 0x118
    missing::<36> as *const (),         // 0x120
    mount_async as *const (),           // 0x128
    mount_result as *const (),          // 0x130
    enumerate as *const (),             // 0x138
]);
