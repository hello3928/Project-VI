//! The game save area's slots, as title code calls them: the object
//! first, then the public API's arguments. Handles are boxes of
//! [`super`]'s; strings are the title's, NUL-terminated.

use std::ffi::{CString, c_void};
use std::path::Path;

use crate::boundary::guard;
use crate::com::{CBool, E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, HRESULT, S_OK};

use super::super::async_call::{AsyncBlock, bytes_of};
use super::super::gdk;
use super::super::object::{This, put};
use super::super::saves;
use super::{
    BLOB_BYTES, BUFFER_TOO_SMALL, Container, DELETE, INIT, INVALID_CONTAINER_NAME, NO_ACCESS,
    Provider, QUOTA, READ, SUBMIT, UPDATE_TOO_BIG, Update, get, give, identity, io_error, layout,
    names, open_provider, read, saves_root, take, text,
};

/// `XGameSaveContainerInfo`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ContainerInfo {
    pub name: *const u8,
    pub display_name: *const u8,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: CBool,
}

/// `XGameSaveBlobInfo`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct BlobInfo {
    pub name: *const u8,
    pub size: u32,
}

/// A container enumeration's callback: false stops it.
type ContainerCallback = unsafe extern "system" fn(*const ContainerInfo, *mut c_void) -> CBool;
/// A blob enumeration's callback: false stops it.
type BlobCallback = unsafe extern "system" fn(*const BlobInfo, *mut c_void) -> CBool;

/// `text` as a C string, any NUL taken out.
fn c_string(text: &str) -> CString {
    CString::new(text.replace('\0', "")).unwrap_or_default()
}

/// The provider for the title's call, under the saves folder.
fn provider_for(config: *const u8) -> Result<Provider, HRESULT> {
    let root = saves_root().ok_or(NO_ACCESS)?;
    let _saves = saves::lock();
    open_provider(&root, text(config).as_deref())
}

pub(super) extern "system" fn initialize(
    _: This,
    _user: usize,
    config: *const u8,
    _sync_on_demand: CBool,
    out: *mut usize,
) -> HRESULT {
    guard("XGameSaveInitializeProvider", E_INVALIDARG, || {
        match provider_for(config) {
            // SAFETY: null or room for a handle.
            Ok(provider) => unsafe { put(out, give(provider)) },
            Err(hr) => hr,
        }
    })
}

pub(super) extern "system" fn initialize_async(
    _: This,
    _user: usize,
    config: *const u8,
    _sync_on_demand: CBool,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XGameSaveInitializeProviderAsync", E_INVALIDARG, || {
        tracing::info!(
            config = text(config).unwrap_or_default(),
            "game saves opened"
        );
        let result = provider_for(config).map(|p| bytes_of(&give(p)));
        gdk().tasks().finished(block, identity(&INIT), result)
    })
}

pub(super) extern "system" fn initialize_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut usize,
) -> HRESULT {
    guard("XGameSaveInitializeProviderResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, identity(&INIT), out)
    })
}

pub(super) extern "system" fn close_provider(_: This, provider: usize) {
    guard("XGameSaveCloseProvider", (), || take::<Provider>(provider));
}

pub(super) extern "system" fn quota(_: This, provider: usize, out: *mut i64) -> HRESULT {
    guard("XGameSaveGetRemainingQuota", E_INVALIDARG, || {
        let Some(provider) = get::<Provider>(provider) else {
            return E_INVALIDARG;
        };
        let left = i64::try_from(provider.remaining()).unwrap_or(i64::MAX);
        // SAFETY: null or room for the quota.
        unsafe { put(out, left) }
    })
}

pub(super) extern "system" fn quota_async(
    _: This,
    provider: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XGameSaveGetRemainingQuotaAsync", E_INVALIDARG, || {
        let result = get::<Provider>(provider)
            .ok_or(E_INVALIDARG)
            .map(|p| bytes_of(&i64::try_from(p.remaining()).unwrap_or(i64::MAX)));
        gdk().tasks().finished(block, identity(&QUOTA), result)
    })
}

pub(super) extern "system" fn quota_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut i64,
) -> HRESULT {
    guard("XGameSaveGetRemainingQuotaResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, identity(&QUOTA), out)
    })
}

/// Deletes container `name` of `provider`.
fn delete_named(provider: usize, name: *const u8) -> HRESULT {
    match (get::<Provider>(provider), text(name)) {
        (Some(p), Some(name)) if saves::valid_container(&name) => {
            saves::delete(&p.root, &name).map_or_else(|e| io_error(&p.root, &e), |()| S_OK)
        }
        (Some(_), Some(_)) => INVALID_CONTAINER_NAME,
        _ => E_INVALIDARG,
    }
}

pub(super) extern "system" fn delete(_: This, provider: usize, name: *const u8) -> HRESULT {
    guard("XGameSaveDeleteContainer", E_INVALIDARG, || {
        delete_named(provider, name)
    })
}

pub(super) extern "system" fn delete_async(
    _: This,
    provider: usize,
    name: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XGameSaveDeleteContainerAsync", E_INVALIDARG, || {
        let hr = delete_named(provider, name);
        let result = if hr < 0 { Err(hr) } else { Ok(Vec::new()) };
        gdk().tasks().finished(block, identity(&DELETE), result)
    })
}

pub(super) extern "system" fn delete_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard("XGameSaveDeleteContainerResult", E_INVALIDARG, || {
        let none = std::ptr::null_mut();
        gdk()
            .tasks()
            .result(block, identity(&DELETE), 0, none, none.cast())
    })
}

/// What a container enumeration reports of one container.
struct Reported {
    name: CString,
    display: CString,
    blobs: u32,
    bytes: u64,
    modified: i64,
}

/// The containers under `root` whose names pass `keep`, read under the
/// saves lock.
fn reported(root: &Path, keep: &dyn Fn(&str) -> bool) -> Vec<Reported> {
    let _saves = saves::lock();
    saves::containers(root)
        .into_iter()
        .filter(|(name, _)| keep(name))
        .filter_map(|(name, dir)| saves::current_named(&dir, &name).ok().flatten())
        .map(|version| Reported {
            name: c_string(&version.name),
            display: c_string(&version.display),
            blobs: u32::try_from(version.blobs.len()).unwrap_or(u32::MAX),
            bytes: version.total(),
            modified: version.modified(),
        })
        .collect()
}

/// Calls `callback` with each container under `root` that passes `keep`,
/// until it returns false; never under our lock, as it may call us.
fn report(
    root: &Path,
    keep: &dyn Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerCallback,
) {
    for container in &reported(root, keep) {
        let info = ContainerInfo {
            name: container.name.as_ptr().cast(),
            display_name: container.display.as_ptr().cast(),
            blob_count: container.blobs,
            total_size: container.bytes,
            last_modified: container.modified,
            needs_sync: 0,
        };
        // SAFETY: the title's callback with its context, as documented.
        if unsafe { callback(&raw const info, context) } == 0 {
            break;
        }
    }
}

/// A missing container is no error: the callback just does not run.
pub(super) extern "system" fn container_info(
    _: This,
    provider: usize,
    name: *const u8,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    guard("XGameSaveGetContainerInfo", E_INVALIDARG, || {
        let (Some(p), Some(name), Some(callback)) =
            (get::<Provider>(provider), text(name), callback)
        else {
            return E_INVALIDARG;
        };
        if !saves::valid_container(&name) {
            return INVALID_CONTAINER_NAME;
        }
        report(&p.root, &|n| n == name, context, callback);
        S_OK
    })
}

pub(super) extern "system" fn enumerate_containers(
    _: This,
    provider: usize,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    guard("XGameSaveEnumerateContainerInfo", E_INVALIDARG, || {
        let (Some(p), Some(callback)) = (get::<Provider>(provider), callback) else {
            return E_INVALIDARG;
        };
        report(&p.root, &|_| true, context, callback);
        S_OK
    })
}

pub(super) extern "system" fn containers_by_prefix(
    _: This,
    provider: usize,
    prefix: *const u8,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    guard(
        "XGameSaveEnumerateContainerInfoByName",
        E_INVALIDARG,
        || {
            let (Some(p), Some(callback)) = (get::<Provider>(provider), callback) else {
                return E_INVALIDARG;
            };
            let prefix = text(prefix).unwrap_or_default();
            report(&p.root, &|n| n.starts_with(&prefix), context, callback);
            S_OK
        },
    )
}

/// The container exists once an update to it is submitted.
pub(super) extern "system" fn create_container(
    _: This,
    provider: usize,
    name: *const u8,
    out: *mut usize,
) -> HRESULT {
    guard("XGameSaveCreateContainer", E_INVALIDARG, || {
        let (Some(p), Some(name)) = (get::<Provider>(provider), text(name)) else {
            return E_INVALIDARG;
        };
        if !saves::valid_container(&name) {
            return INVALID_CONTAINER_NAME;
        }
        // SAFETY: null or room for a handle.
        unsafe { put(out, give(p.container(&name))) }
    })
}

pub(super) extern "system" fn close_container(_: This, container: usize) {
    guard("XGameSaveCloseContainer", (), || {
        take::<Container>(container);
    });
}

/// Calls `callback` with each blob of `container` whose name starts with
/// `prefix`, until it returns false.
fn report_blobs(
    container: usize,
    prefix: &str,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    let (Some(c), Some(callback)) = (get::<Container>(container), callback) else {
        return E_INVALIDARG;
    };
    let blobs = {
        let _saves = saves::lock();
        let version = saves::current_named(&c.dir, &c.name).ok().flatten();
        version.map(|v| v.sizes()).unwrap_or_default()
    };
    for (name, size) in blobs.iter().filter(|(n, _)| n.starts_with(prefix)) {
        let name = c_string(name);
        let info = BlobInfo {
            name: name.as_ptr().cast(),
            size: u32::try_from(*size).unwrap_or(u32::MAX),
        };
        // SAFETY: the title's callback with its context, as documented.
        if unsafe { callback(&raw const info, context) } == 0 {
            break;
        }
    }
    S_OK
}

pub(super) extern "system" fn enumerate_blobs(
    _: This,
    container: usize,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    guard("XGameSaveEnumerateBlobInfo", E_INVALIDARG, || {
        report_blobs(container, "", context, callback)
    })
}

pub(super) extern "system" fn blobs_by_prefix(
    _: This,
    container: usize,
    prefix: *const u8,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    guard("XGameSaveEnumerateBlobInfoByName", E_INVALIDARG, || {
        let prefix = text(prefix).unwrap_or_default();
        report_blobs(container, &prefix, context, callback)
    })
}

pub(super) extern "system" fn read_blobs(
    _: This,
    container: usize,
    blob_names: *const *const u8,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> HRESULT {
    guard("XGameSaveReadBlobData", E_INVALIDARG, || {
        let Some(c) = get::<Container>(container) else {
            return E_INVALIDARG;
        };
        // SAFETY: null or the title's count.
        let wanted = unsafe { count.as_ref() }.copied().unwrap_or(0);
        let blobs = match read(c, names(blob_names, wanted)) {
            Ok(blobs) => blobs,
            Err(hr) => return hr,
        };
        let bytes = layout(&blobs, out as usize);
        if out.is_null() || size < bytes.len() {
            return BUFFER_TOO_SMALL;
        }
        // SAFETY: the title's buffer holds `size` bytes, checked above.
        unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        // SAFETY: null or room for the count.
        unsafe { put(count, u32::try_from(blobs.len()).unwrap_or(u32::MAX)) }
    })
}

/// Read at once; the result holds the layout with pointers relative to
/// the title's buffer, fixed up when the title takes it.
pub(super) extern "system" fn read_async(
    _: This,
    container: usize,
    blob_names: *const *const u8,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XGameSaveReadBlobDataAsync", E_INVALIDARG, || {
        let result = match get::<Container>(container) {
            Some(c) => read(c, names(blob_names, count)).map(|blobs| layout(&blobs, 0)),
            None => Err(E_INVALIDARG),
        };
        gdk().tasks().finished(block, identity(&READ), result)
    })
}

pub(super) extern "system" fn read_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> HRESULT {
    guard("XGameSaveReadBlobDataResult", E_INVALIDARG, || {
        let mut used = 0;
        let tasks = gdk().tasks();
        let hr = tasks.result(block, identity(&READ), size, out.cast(), &raw mut used);
        // The documented error for a small buffer; the result stays for a
        // retry with a larger one.
        if hr == E_NOT_SUFFICIENT_BUFFER {
            return BUFFER_TOO_SMALL;
        }
        if hr < 0 {
            return hr;
        }
        // SAFETY: the title's buffer now holds the `used` bytes written.
        let blobs = unsafe { relocate(out, used) };
        // SAFETY: null or room for the count.
        unsafe { put(count, blobs) }
    })
}

/// Adds `out`'s address to each pointer of the blob array at its start,
/// written relative to 0; the count of blobs, which the first name's
/// offset gives (it follows the array).
///
/// # Safety
///
/// `out` holds `used` bytes of a [`layout`] made with base 0.
unsafe fn relocate(out: *mut u8, used: usize) -> u32 {
    if out.is_null() || used < BLOB_BYTES {
        return 0;
    }
    // SAFETY: the caller's promise: `used` bytes the title's buffer holds.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out, used) };
    let word = |bytes: &[u8], at: usize| {
        let mut raw = [0_u8; 8];
        raw.copy_from_slice(&bytes[at..at + 8]);
        usize::from_le_bytes(raw)
    };
    let blobs = (word(bytes, 0) / BLOB_BYTES).min(saves::MAX_BLOBS);
    let base = out as usize;
    for i in 0..blobs {
        for field in [0, 16] {
            let at = i * BLOB_BYTES + field;
            let moved = word(bytes, at) + base;
            bytes[at..at + 8].copy_from_slice(&moved.to_le_bytes());
        }
    }
    u32::try_from(blobs).unwrap_or(u32::MAX)
}

pub(super) extern "system" fn create_update(
    _: This,
    container: usize,
    display: *const u8,
    out: *mut usize,
) -> HRESULT {
    guard("XGameSaveCreateUpdate", E_INVALIDARG, || {
        let Some(c) = get::<Container>(container) else {
            return E_INVALIDARG;
        };
        let update = Update {
            name: c.name.clone(),
            dir: c.dir.clone(),
            display: text(display),
            changes: Vec::new(),
        };
        // SAFETY: null or room for a handle.
        unsafe { put(out, give(update)) }
    })
}

pub(super) extern "system" fn close_update(_: This, update: usize) {
    guard("XGameSaveCloseUpdate", (), || take::<Update>(update));
}

/// The update behind `handle`, to change.
fn update_mut<'a>(handle: usize) -> Option<&'a mut Update> {
    // SAFETY: a box of ours the title has not closed and does not use from
    // two threads at once.
    unsafe { (handle as *mut Update).as_mut() }
}

pub(super) extern "system" fn write_blob(
    _: This,
    update: usize,
    name: *const u8,
    data: *const u8,
    size: usize,
) -> HRESULT {
    guard("XGameSaveSubmitBlobWrite", E_INVALIDARG, || {
        let (Some(update), Some(name)) = (update_mut(update), text(name)) else {
            return E_INVALIDARG;
        };
        if name.is_empty() || (data.is_null() && size > 0) {
            return E_INVALIDARG;
        }
        if size > saves::MAX_UPDATE_BYTES || update.changes.len() >= saves::MAX_BLOBS {
            return UPDATE_TOO_BIG;
        }
        let bytes = if size == 0 {
            Vec::new()
        } else {
            // SAFETY: the title passes `size` bytes at `data`.
            unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
        };
        update.changes.push((name, Some(bytes)));
        S_OK
    })
}

pub(super) extern "system" fn delete_blob(_: This, update: usize, name: *const u8) -> HRESULT {
    guard("XGameSaveSubmitBlobDelete", E_INVALIDARG, || {
        match (update_mut(update), text(name)) {
            (Some(update), Some(name)) if !name.is_empty() => {
                if update.changes.len() >= saves::MAX_BLOBS {
                    return UPDATE_TOO_BIG;
                }
                update.changes.push((name, None));
                S_OK
            }
            _ => E_INVALIDARG,
        }
    })
}

/// Submits the update behind `update`.
fn submit_now(update: usize) -> HRESULT {
    let hr = get::<Update>(update).map_or(E_INVALIDARG, Update::submit);
    if hr < 0 {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr.cast_unsigned()),
            "a game save update failed"
        );
    }
    hr
}

pub(super) extern "system" fn submit(_: This, update: usize) -> HRESULT {
    guard("XGameSaveSubmitUpdate", E_INVALIDARG, || submit_now(update))
}

pub(super) extern "system" fn submit_async(
    _: This,
    update: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XGameSaveSubmitUpdateAsync", E_INVALIDARG, || {
        let hr = submit_now(update);
        let result = if hr < 0 { Err(hr) } else { Ok(Vec::new()) };
        gdk().tasks().finished(block, identity(&SUBMIT), result)
    })
}

pub(super) extern "system" fn submit_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard("XGameSaveSubmitUpdateResult", E_INVALIDARG, || {
        let none = std::ptr::null_mut();
        gdk()
            .tasks()
            .result(block, identity(&SUBMIT), 0, none, none.cast())
    })
}
