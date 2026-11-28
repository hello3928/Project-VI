//! The device and its fences called through their tables, as the title's
//! code calls them, on the real GPU (WARP when there is none; skipped when
//! neither makes a device).

use std::sync::{Mutex, MutexGuard, PoisonError};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device5, ID3D12Device11, ID3D12Fence};

use super::*;
use crate::xbox::live_objects;
use crate::xbox::object::{E_NOINTERFACE, E_NOTIMPL, slot};

/// One test at a time: they share the process's one device.
static SERIAL: Mutex<()> = Mutex::new(());

type Query = extern "system" fn(This, *const GUID, *mut This) -> Hresult;
type Count = extern "system" fn(This) -> u32;
type Status = extern "system" fn(This) -> Hresult;
type Create = extern "system" fn(This, u64, u32, *const GUID, *mut This) -> Hresult;
type Value = extern "system" fn(This) -> u64;
type Signal = extern "system" fn(This, u64) -> Hresult;

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A device as `iid`, or `None` (skip) when no adapter makes one.
fn create_as(iid: &GUID) -> Option<This> {
    let version = CHECKED_VERSION;
    let mut device = core::ptr::null_mut();
    match create_device(core::ptr::null(), &raw const version, iid, &raw mut device) {
        S_OK => Some(device),
        hr => {
            eprintln!("skipped: no device ({hr:#x})");
            None
        }
    }
}

fn release_all(this: This, references: u32) {
    for _ in 0..references {
        // SAFETY: the device's own release slot.
        let release = unsafe { slot::<Count>(this, 0x10) };
        release(this);
    }
}

#[test]
fn the_device_answers_at_its_levels_and_logs_what_it_lacks() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = create_as(&ID3D12Device11::IID) else {
        return;
    };
    let out_of_line = device.cast::<u8>().wrapping_add(0x18);
    // SAFETY: the device is 0x58 bytes and more.
    assert_ne!(unsafe { out_of_line.read() }, 0, "calls come to the table");
    // SAFETY: slots of the live device's table, with their signatures.
    let query = unsafe { slot::<Query>(device, 0) };
    // SAFETY: as above.
    let nodes = unsafe { slot::<Count>(device, 0x38) };
    // SAFETY: as above.
    let removed = unsafe { slot::<Status>(device, 0x128) };
    // SAFETY: as above; an unwritten slot.
    let missing = unsafe { slot::<Status>(device, 0xf0) };
    assert_eq!(nodes(device), 1);
    assert_eq!(removed(device), S_OK);
    assert_eq!(missing(device), E_NOTIMPL);
    let mut same = core::ptr::null_mut();
    assert_eq!(query(device, &ID3D12Device5::IID, &raw mut same), S_OK);
    assert_eq!(same, device);
    let mut none = device;
    assert_eq!(
        query(device, &ID3D12Fence::IID, &raw mut none),
        E_NOINTERFACE
    );
    assert!(none.is_null());
    release_all(device, 2);
    assert_eq!(live_objects(), before, "the last release destroyed it");
    assert_eq!(*device_slot(), 0);
}

#[test]
fn a_second_creation_returns_the_live_device() {
    let _serial = serial();
    let Some(first) = create_as(&ID3D12Device::IID) else {
        return;
    };
    let second = create_as(&ID3D12Device11::IID).unwrap();
    assert_eq!(first, second);
    let version = CHECKED_VERSION;
    let asked = create_device(
        core::ptr::null(),
        &raw const version,
        &ID3D12Device::IID,
        core::ptr::null_mut(),
    );
    assert_eq!(asked, S_FALSE, "asked only whether it would succeed");
    let mut out = core::ptr::null_mut();
    let wrong = create_device(
        core::ptr::null(),
        &raw const version,
        &ID3D12Fence::IID,
        &raw mut out,
    );
    assert_eq!(wrong, E_NOINTERFACE);
    release_all(first, 2);
    assert_eq!(*device_slot(), 0);
}

#[test]
fn a_fence_keeps_its_device_and_both_are_destroyed_by_their_last_release() {
    let _serial = serial();
    let before = live_objects();
    let Some(device) = create_as(&ID3D12Device::IID) else {
        return;
    };
    // SAFETY: the device's CreateFence slot.
    let create = unsafe { slot::<Create>(device, 0x120) };
    let mut fence = core::ptr::null_mut();
    assert_eq!(
        create(device, 5, 0, &ID3D12Fence::IID, &raw mut fence),
        S_OK
    );
    // SAFETY: slots of the live fence's table, with their signatures.
    let value = unsafe { slot::<Value>(fence, 0x40) };
    // SAFETY: as above.
    let signal = unsafe { slot::<Signal>(fence, 0x50) };
    // SAFETY: as above.
    let get_device = unsafe { slot::<Query>(fence, 0x38) };
    assert_eq!(value(fence), 5);
    assert_eq!(signal(fence, 9), S_OK);
    assert_eq!(value(fence), 9);
    let mirrored = fence.cast::<u64>().wrapping_add(2);
    // SAFETY: the fence is a live object; 0x10 is its value.
    assert_eq!(unsafe { mirrored.read() }, 9);
    let mut parent = core::ptr::null_mut();
    assert_eq!(
        get_device(fence, &ID3D12Device11::IID, &raw mut parent),
        S_OK
    );
    assert_eq!(parent, device);
    assert_eq!(live_objects(), before + 2);
    // The title lets go of the device first: the fence keeps it.
    release_all(device, 2);
    assert_ne!(*device_slot(), 0, "the fence holds the device");
    release_all(fence, 1);
    assert_eq!(live_objects(), before, "both destroyed");
    assert_eq!(*device_slot(), 0);
}

#[test]
fn virtual_memory_configuration_reports_user_space() {
    let mut config = VirtualMemory {
        flags: 0,
        page_table_pages: 7,
        preserved_bytes: 0,
        lowest: 0,
        highest: 0,
    };
    assert_eq!(configure_virtual_memory(&raw mut config), S_OK);
    assert!(0 < config.lowest && config.lowest < config.highest);
    let local = 0u8;
    let at = u64::try_from((&raw const local).addr()).unwrap();
    assert!((config.lowest..=config.highest).contains(&at));
    assert_eq!(
        configure_virtual_memory(core::ptr::null_mut()),
        E_INVALIDARG
    );
}
