//! The game save area (`XGameSave`): the user's saves, on the host.
//!
//! **The console's contract.** A title opens a provider for its user and
//! service configuration, then works with containers: named sets of
//! named blobs, with a display name. It enumerates containers and their
//! blobs through callbacks, reads blobs into one buffer (an array of
//! name, size and data pointer, followed by what they point at), and
//! changes a container with an update: blob writes and deletions,
//! submitted together and applied all or nothing. Most calls also come as
//! async calls whose results matching slots read.
//!
//! **What we do.** Saves live under the title's data folder, beside its
//! persistent local storage (`saves`, a folder per user and
//! configuration), never in the cache; [`super::saves`] keeps them, with
//! updates committed atomically. Offline there is no cloud copy, so
//! nothing ever needs a sync. Async calls complete at once. Providers,
//! containers and updates are boxes of ours the title holds until it
//! closes them, counted ([`open_handles`]). Errors are the documented
//! ones: an invalid container name, no access (a host failure), out of
//! local storage (the host disk), quota exceeded, an update too big, a
//! buffer too small, a blob not found. The slot layout is the one the old
//! runtime found (`crates/pvi-hle/src/modules/xgamesave.rs`).
//!
//! **What is unknown.** How the console orders containers and blobs in an
//! enumeration; here, by name.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::boundary::TitleStr;
use crate::com::{HRESULT, Methods, S_OK, hresult};

use super::object::{AreaObject, Interface, add_ref, missing};
use super::saves::{self, RoomError, Source, Version};

/// The game save provider.
pub(crate) const PROVIDER: u128 = 0x704c_3f58_e629_4cc2_b197_3051_1b99_6fe2;
/// The interface as Grand Theft Auto VI asks for it: every slot it calls
/// takes the public API's arguments in the same order as under the
/// provider's own id.
pub(crate) const IID_2026: u128 = 0x1bff_f3af_f14a_40a3_8e35_9ada_9065_93f9;

/// The documented errors.
pub(crate) const INVALID_CONTAINER_NAME: HRESULT = hresult(0x8083_0001);
/// The host refused a file operation.
pub(crate) const NO_ACCESS: HRESULT = hresult(0x8083_0002);
/// The host disk is full.
pub(crate) const OUT_OF_LOCAL_STORAGE: HRESULT = hresult(0x8083_0003);
/// One update writes more than it may.
pub(crate) const UPDATE_TOO_BIG: HRESULT = hresult(0x8083_0005);
/// The user's quota is full.
pub(crate) const QUOTA_EXCEEDED: HRESULT = hresult(0x8083_0006);
/// A buffer is too small for what is read.
pub(crate) const BUFFER_TOO_SMALL: HRESULT = hresult(0x8083_0007);
/// No such blob.
pub(crate) const BLOB_NOT_FOUND: HRESULT = hresult(0x8083_0008);

/// The folder beside persistent local storage that holds saves.
pub(crate) const SAVES_FOLDER: &str = "saves";

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("game save", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 2] = [
    Interface::new(PROVIDER, PROVIDER, &OBJECT),
    Interface::new(PROVIDER, IID_2026, &OBJECT),
];

/// Identities of our async calls, told apart by address.
static INIT: u8 = 0;
static QUOTA: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

fn identity(marker: &'static u8) -> usize {
    std::ptr::from_ref(marker) as usize
}

/// Providers, containers and updates the title holds.
static OPEN: AtomicUsize = AtomicUsize::new(0);

/// The handles the title has not closed.
#[cfg(test)]
pub(crate) fn open_handles() -> usize {
    OPEN.load(Ordering::Relaxed)
}

/// A provider: the folder of one user and configuration.
#[derive(Debug)]
pub(crate) struct Provider {
    root: PathBuf,
}

/// A container: its exact name and its folder.
#[derive(Debug)]
pub(crate) struct Container {
    name: String,
    dir: PathBuf,
}

/// An update: blob writes (`Some`) and deletions (`None`), in order.
#[derive(Debug)]
pub(crate) struct Update {
    name: String,
    dir: PathBuf,
    display: Option<String>,
    changes: Vec<(String, Option<Vec<u8>>)>,
}

/// `value` as a handle the title holds.
fn give<T>(value: T) -> usize {
    OPEN.fetch_add(1, Ordering::Relaxed);
    Box::into_raw(Box::new(value)) as usize
}

/// The handle `handle`, closed.
fn take<T>(handle: usize) {
    let raw = handle as *mut T;
    if !raw.is_null() {
        OPEN.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: a box of ours the title closes once.
        drop(unsafe { Box::from_raw(raw) });
    }
}

/// The value behind `handle`, if any.
fn get<'a, T>(handle: usize) -> Option<&'a T> {
    // SAFETY: handles are boxes of ours the title has not closed.
    unsafe { (handle as *const T).as_ref() }
}

/// A title string, if readable and UTF-8.
fn text(at: *const u8) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    let title = unsafe { TitleStr::narrow(at) };
    let bytes = title.read().ok().flatten()?;
    String::from_utf8(bytes.to_vec()).ok()
}

/// The folder saves live in: beside persistent local storage.
fn saves_root() -> Option<PathBuf> {
    let storage = super::local_storage::host_folder()?;
    Some(storage.parent()?.join(SAVES_FOLDER))
}

/// The provider of the only user and `config` (the service configuration
/// id; empty or none is `default`) under `saves`, its folder made.
pub(crate) fn open_provider(saves: &Path, config: Option<&str>) -> Result<Provider, HRESULT> {
    let config = config.filter(|c| !c.is_empty()).unwrap_or("default");
    let root = saves
        .join(format!("{:016X}", super::user::XUID))
        .join(saves::file_name(config));
    std::fs::create_dir_all(&root).map_err(|_| NO_ACCESS)?;
    Ok(Provider { root })
}

impl Provider {
    /// The quota left, or less where the host disk is fuller.
    pub(crate) fn remaining(&self) -> u64 {
        let _saves = saves::lock();
        saves::QUOTA_BYTES
            .saturating_sub(saves::used_bytes(&self.root))
            .min(super::local_storage::disk_free(&self.root))
    }

    /// Container `name` of this provider.
    pub(crate) fn container(&self, name: &str) -> Container {
        Container {
            name: name.to_owned(),
            dir: saves::container_dir(&self.root, name),
        }
    }
}

/// The documented error for a host failure in `dir`.
fn io_error(dir: &Path, error: &std::io::Error) -> HRESULT {
    tracing::warn!(dir = %dir.display(), %error, "game save");
    if error.kind() == std::io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    }
}

impl Update {
    /// The blobs of the version after this update over `current`: kept
    /// files and new bytes, by name.
    fn blobs<'a>(&'a self, current: Option<&'a Version>) -> Vec<(&'a str, Source<'a>)> {
        let mut blobs: Vec<(&str, Source<'_>)> = Vec::new();
        if let Some(version) = current {
            for (i, name) in version.blobs.iter().enumerate() {
                blobs.push((name.as_str(), Source::Kept(version.blob(i))));
            }
        }
        for (name, data) in &self.changes {
            blobs.retain(|(n, _)| n != name);
            if let Some(data) = data {
                blobs.push((name.as_str(), Source::Data(data)));
            }
        }
        blobs.sort_by(|a, b| a.0.cmp(b.0));
        blobs
    }

    /// Applies the update as one new version of the container.
    pub(crate) fn submit(&self) -> HRESULT {
        let _saves = saves::lock();
        let current = match saves::current(&self.dir) {
            Ok(version) => version,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return io_error(&self.dir, &e),
        };
        if current.as_ref().is_some_and(|v| v.name != self.name) {
            // Another container's name hashes alike: never mix the two.
            return NO_ACCESS;
        }
        self.commit(current.as_ref())
    }

    /// Writes the new version over `current`, if it fits.
    fn commit<'a>(&'a self, current: Option<&'a Version>) -> HRESULT {
        let blobs = self.blobs(current);
        if blobs.len() > saves::MAX_BLOBS {
            return UPDATE_TOO_BIG;
        }
        let written: usize = blobs
            .iter()
            .map(|(_, source)| match source {
                Source::Data(data) => data.len(),
                Source::Kept(_) => 0,
            })
            .sum();
        if written > saves::MAX_UPDATE_BYTES {
            return UPDATE_TOO_BIG;
        }
        if let Some(hr) = self.no_room(current, written) {
            return hr;
        }
        let display = self.display.as_deref();
        let display = display.or(current.map(|v| v.display.as_str()));
        let number = current.map_or(1, |v| v.highest + 1);
        let committed = saves::commit(&self.dir, number, &self.name, display.unwrap_or(""), &blobs);
        if let Err(e) = committed {
            return io_error(&self.dir, &e);
        }
        // The old version is garbage now; a crash here leaves it for later.
        if let Some(old) = current {
            let _ = std::fs::remove_dir_all(&old.dir);
        }
        S_OK
    }

    /// Why `written` bytes over `current` do not fit, if they do not.
    fn no_room(&self, current: Option<&Version>, written: usize) -> Option<HRESULT> {
        let replaced: u64 = current.map_or(0, |version| {
            let sizes = version.sizes();
            let changed = sizes
                .iter()
                .filter(|(n, _)| self.changes.iter().any(|(c, _)| c == n));
            changed.map(|(_, size)| size).sum()
        });
        let root = self.dir.parent().unwrap_or(&self.dir);
        let free = super::local_storage::disk_free(root);
        let written = u64::try_from(written).unwrap_or(u64::MAX);
        saves::no_room(written, replaced, saves::used_bytes(root), free).map(|why| match why {
            RoomError::Quota => QUOTA_EXCEEDED,
            RoomError::Disk => OUT_OF_LOCAL_STORAGE,
        })
    }
}

/// Reads the named blobs (every blob for `None`) of container `c`.
pub(crate) fn read(
    c: &Container,
    names: Option<Vec<String>>,
) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _saves = saves::lock();
    let version = saves::current_named(&c.dir, &c.name)
        .map_err(|e| io_error(&c.dir, &e))?
        .ok_or(BLOB_NOT_FOUND)?;
    let names = names.unwrap_or_else(|| version.blobs.clone());
    let mut out = Vec::with_capacity(names.len());
    for name in names.into_iter().take(saves::MAX_BLOBS) {
        let i = version
            .blobs
            .iter()
            .position(|b| *b == name)
            .ok_or(BLOB_NOT_FOUND)?;
        let data = std::fs::read(version.blob(i)).map_err(|e| io_error(&c.dir, &e))?;
        out.push((name, data));
    }
    Ok(out)
}

/// One `XGameSaveBlob`: name, size, data pointer.
pub(crate) const BLOB_BYTES: usize = 24;

/// Blobs as the title reads them: the blob array, then each name
/// (NUL-terminated) and its data, the pointers `base` plus their offset.
pub(crate) fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0_u8; blobs.len() * BLOB_BYTES];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB_BYTES..(i + 1) * BLOB_BYTES];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
        entry[8..12].copy_from_slice(&size.to_le_bytes());
        entry[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

/// The names the title passes: `count` strings, or every blob for null.
fn names(names: *const *const u8, count: u32) -> Option<Vec<String>> {
    if names.is_null() {
        return None;
    }
    let count = usize::try_from(count).unwrap_or(0).min(saves::MAX_BLOBS);
    // SAFETY: the title passes `count` string pointers.
    let names = unsafe { std::slice::from_raw_parts(names, count) };
    Some(names.iter().map(|&n| text(n).unwrap_or_default()).collect())
}

#[path = "game_save_slots.rs"]
pub(crate) mod slots;

/// The area's method table.
static METHODS: Methods<30> = Methods([
    missing::<0> as *const (),                // 0x00 QueryInterface
    add_ref as *const (),                     // 0x08 AddRef
    add_ref as *const (),                     // 0x10 Release
    slots::initialize as *const (),           // 0x18
    slots::initialize_async as *const (),     // 0x20
    slots::initialize_result as *const (),    // 0x28
    slots::close_provider as *const (),       // 0x30
    slots::quota as *const (),                // 0x38
    slots::quota_async as *const (),          // 0x40
    slots::quota_result as *const (),         // 0x48
    slots::delete as *const (),               // 0x50
    slots::delete_async as *const (),         // 0x58
    slots::delete_result as *const (),        // 0x60
    slots::container_info as *const (),       // 0x68
    slots::enumerate_containers as *const (), // 0x70
    slots::containers_by_prefix as *const (), // 0x78
    slots::create_container as *const (),     // 0x80
    slots::close_container as *const (),      // 0x88
    slots::enumerate_blobs as *const (),      // 0x90
    slots::blobs_by_prefix as *const (),      // 0x98
    slots::read_blobs as *const (),           // 0xa0
    slots::read_async as *const (),           // 0xa8
    slots::read_result as *const (),          // 0xb0
    slots::create_update as *const (),        // 0xb8
    slots::close_update as *const (),         // 0xc0
    slots::write_blob as *const (),           // 0xc8
    slots::delete_blob as *const (),          // 0xd0
    slots::submit as *const (),               // 0xd8
    slots::submit_async as *const (),         // 0xe0
    slots::submit_result as *const (),        // 0xe8
]);

#[cfg(test)]
#[path = "game_save_tests.rs"]
mod tests;
