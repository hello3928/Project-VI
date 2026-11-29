//! The persistent local storage area (`XPersistentLocalStorage`).
//!
//! **The console's contract.** A title asks for the path of its persistent
//! local storage (a drive of its own; titles rely on it being a drive
//! root), how much of its quota is used and free, and may ask the user for
//! more space. A buffer too small for the path fails with `E_FAIL`.
//!
//! **What we do.** The path is the root of the virtual drive mounted over
//! the title's storage folder under the data directory
//! ([`crate::files::drives`]), never the host folder. The quota is the
//! manifest's (`PersistentLocalStorage/SizeMB`); what is used is counted
//! with a bounded walk of the folder on each query, and what is writable
//! now is the quota's rest, as far as the host disk allows. There is
//! nobody to ask for more space: the prompt succeeds when the quota has
//! room, else it is declined (`E_ABORT`).
//!
//! **What is unknown.** Whether the console counts storage in allocation
//! units; bytes are counted here.

use std::os::windows::ffi::OsStringExt;
use std::path::PathBuf;

use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

use crate::boundary::guard;
use crate::com::{E_ABORT, E_FAIL, E_INVALIDARG, HRESULT, Methods};

use super::async_call::AsyncBlock;
use super::object::{AreaObject, Interface, This, add_ref, missing, put, put_string};
use super::{NOT_SUPPORTED, gdk};

/// The provider.
pub(crate) const PROVIDER: u128 = 0xf4fa_f4d4_2d04_4fce_b3e0_474a_713a_3e84;
/// The interface as older titles ask for it.
pub(crate) const IID: u128 = 0xd294_11df_0794_4553_8b27_95fc_02d0_f75d;
/// The interface as Grand Theft Auto VI asks for it; it calls 0x20 (path)
/// and 0x28 (space) with the same arguments.
pub(crate) const IID_2026: u128 = 0x41a4_e10c_5a7e_41d9_8c37_37bd_e62a_07d6;

/// The identity of our prompts, by address.
static PROMPT: u8 = 0;

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("persistent local storage", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 2] = [
    Interface::new(PROVIDER, IID, &OBJECT),
    Interface::new(PROVIDER, IID_2026, &OBJECT),
];

/// `XPersistentLocalStorageSpaceInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpaceInfo {
    /// Writable now.
    pub available_free: u64,
    /// Left in the quota.
    pub total_free: u64,
    /// Used.
    pub used: u64,
    /// The quota.
    pub total: u64,
}

/// The path the title gets: `X:\`, the storage drive's root.
fn path() -> Option<String> {
    let letter = crate::runtime::runtime().drives().storage_drive()?;
    Some(format!("{letter}:\\"))
}

/// The host folder behind the storage drive.
pub(crate) fn host_folder() -> Option<PathBuf> {
    let drives = crate::runtime::runtime().drives();
    let root: Vec<u16> = path()?.encode_utf16().collect();
    let host = drives.translate(&root).ok()??;
    Some(PathBuf::from(std::ffi::OsString::from_wide(host.wide())))
}

/// What the host disk under `folder` has free (unlimited if unknown).
pub(crate) fn disk_free(folder: &std::path::Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = folder.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    let null = std::ptr::null_mut();
    // SAFETY: a NUL-terminated path and a local for the result.
    let known = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &raw mut free, null, null) } != 0;
    if known { free } else { u64::MAX }
}

/// The space the title has: `quota` bytes, `used` of them in use, on a
/// disk with `disk` bytes free.
pub(crate) fn space(quota: u64, used: u64, disk: u64) -> SpaceInfo {
    let free = quota.saturating_sub(used);
    SpaceInfo {
        available_free: free.min(disk),
        total_free: free,
        used,
        total: quota,
    }
}

/// The space the title has now; `None` before the drive is mounted.
fn space_now() -> Option<SpaceInfo> {
    let folder = host_folder()?;
    let quota = gdk().manifest().storage_bytes;
    let used = super::package::folder_bytes(&folder);
    Some(space(quota, used, disk_free(&folder)))
}

extern "system" fn path_size(_: This, out: *mut usize) -> HRESULT {
    guard(
        "XPersistentLocalStorageGetPathSize",
        E_INVALIDARG,
        || match path() {
            // SAFETY: null or room for a size.
            Some(path) => unsafe { put(out, path.len() + 1) },
            None => NOT_SUPPORTED,
        },
    )
}

extern "system" fn get_path(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    guard(
        "XPersistentLocalStorageGetPath",
        E_INVALIDARG,
        || match path() {
            Some(path) if size <= path.len() => E_FAIL,
            // SAFETY: the title's buffer of `size` bytes and its `used`.
            Some(path) => unsafe { put_string(path.as_bytes(), size, buffer, used) },
            None => NOT_SUPPORTED,
        },
    )
}

extern "system" fn space_info(_: This, out: *mut SpaceInfo) -> HRESULT {
    guard(
        "XPersistentLocalStorageGetSpaceInfo",
        E_INVALIDARG,
        || match space_now() {
            // SAFETY: null or room for the info.
            Some(space) => unsafe { put(out, space) },
            None => NOT_SUPPORTED,
        },
    )
}

/// Granted when the quota has room, else declined.
extern "system" fn prompt_for_space(_: This, bytes: u64, block: *mut AsyncBlock) -> HRESULT {
    guard(
        "XPersistentLocalStoragePromptUserForSpaceAsync",
        E_INVALIDARG,
        || {
            let room = space_now().is_some_and(|space| bytes <= space.total_free);
            let result = if room { Ok(Vec::new()) } else { Err(E_ABORT) };
            let identity = std::ptr::from_ref(&PROMPT) as usize;
            gdk().tasks().finished(block, identity, result)
        },
    )
}

extern "system" fn prompt_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard(
        "XPersistentLocalStoragePromptUserForSpaceResult",
        E_INVALIDARG,
        || {
            let none = std::ptr::null_mut();
            let identity = std::ptr::from_ref(&PROMPT) as usize;
            gdk().tasks().result(block, identity, 0, none, none.cast())
        },
    )
}

/// The area's method table.
static METHODS: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    path_size as *const (),        // 0x18
    get_path as *const (),         // 0x20
    space_info as *const (),       // 0x28
    prompt_for_space as *const (), // 0x30
    prompt_result as *const (),    // 0x38
]);
