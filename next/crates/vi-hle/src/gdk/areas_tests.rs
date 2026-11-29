//! The runtime areas, called through their objects' slots as title code
//! calls them.

use std::ffi::c_void;

use windows_sys::core::GUID;

use super::async_call::AsyncBlock;
use super::object::{AreaObject, This, method};
use super::{
    display, features, gdk, local_storage, network, package, query_api_impl, store, system,
    task_api, user,
};
use crate::com::{E_ABORT, E_FAIL, E_NOT_SUFFICIENT_BUFFER, E_NOTIMPL, HRESULT, S_OK};

/// The object `QueryApiImpl` serves for the pair.
fn query(provider: u128, interface: u128) -> &'static AreaObject {
    let (provider, interface) = (GUID::from_u128(provider), GUID::from_u128(interface));
    let mut out: *mut c_void = std::ptr::null_mut();
    // SAFETY: our GUIDs and a local.
    let hr = unsafe { query_api_impl(&raw const provider, &raw const interface, &raw mut out) };
    assert_eq!(hr, S_OK);
    // SAFETY: the address of one of our static objects.
    unsafe { &*out.cast::<AreaObject>() }
}

/// Slot `offset` of `object`, typed `F`.
fn slot<F: Copy>(object: &AreaObject, offset: usize) -> F {
    // SAFETY: the tests name slots the tables have, with their signatures.
    unsafe { method::<F>(object, offset) }
}

type Begin = extern "system" fn(This, *mut AsyncBlock) -> HRESULT;
type Status = extern "system" fn(This, *mut AsyncBlock, u8) -> HRESULT;

/// The status of `block`'s call, waited for.
fn wait(block: &mut AsyncBlock) -> HRESULT {
    let tasks = query(task_api::PROVIDER, task_api::PROVIDER);
    slot::<Status>(tasks, 0x18)(tasks, block, 1)
}

#[test]
fn the_task_queue_area_runs_callbacks_through_its_slots() {
    type Create = extern "system" fn(This, u32, u32, *mut usize) -> HRESULT;
    type Submit = extern "system" fn(
        This,
        usize,
        u32,
        *mut c_void,
        Option<super::queue::Callback>,
    ) -> HRESULT;
    type Dispatch = extern "system" fn(This, usize, u32, u32) -> u8;
    type Close = extern "system" fn(This, usize);
    type Missing = extern "system" fn(This) -> HRESULT;
    let area = query(task_api::PROVIDER, task_api::PROVIDER);
    let mut queue = 0;
    assert_eq!(slot::<Create>(area, 0x60)(area, 0, 0, &raw mut queue), S_OK);
    let probe = super::queue::tests::Probe::default();
    let submit = slot::<Submit>(area, 0x90);
    assert_eq!(
        submit(
            area,
            queue,
            0,
            probe.context(),
            Some(super::queue::tests::record)
        ),
        S_OK
    );
    assert_eq!(slot::<Dispatch>(area, 0x80)(area, queue, 0, 0), 1);
    assert_eq!(probe.ran(), 1);
    slot::<Close>(area, 0x88)(area, queue);
    assert!(gdk().tasks().queues().get(queue).is_err());
    assert_eq!(slot::<Missing>(area, 0x40)(area), E_NOTIMPL);
}

#[test]
fn the_local_user_is_added_signed_in_and_named() {
    type Add = extern "system" fn(This, u32, *mut AsyncBlock) -> HRESULT;
    type AddResult = extern "system" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;
    type GetId = extern "system" fn(This, usize, *mut u64) -> HRESULT;
    type Gamertag = extern "system" fn(This, usize, u32, usize, *mut u8, *mut usize) -> HRESULT;
    type Find = extern "system" fn(This, u64, *mut usize) -> HRESULT;
    // Grand Theft Auto VI asks with the provider's id as the interface.
    let area = query(user::PROVIDER, user::PROVIDER);
    let mut block = AsyncBlock::on(0);
    assert_eq!(slot::<Add>(area, 0x38)(area, 1, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), S_OK);
    let mut handle = 0;
    assert_eq!(
        slot::<AddResult>(area, 0x40)(area, &raw mut block, &raw mut handle),
        S_OK
    );
    assert_ne!(handle, 0);
    assert!(!gdk().tasks().is_filed(&raw mut block));
    let mut xuid = 0;
    assert_eq!(slot::<GetId>(area, 0x58)(area, handle, &raw mut xuid), S_OK);
    assert_eq!(xuid, user::XUID);
    let mut found = 0;
    assert_eq!(
        slot::<Find>(area, 0x60)(area, user::XUID, &raw mut found),
        S_OK
    );
    assert_eq!(found, handle);
    assert_eq!(
        slot::<Find>(area, 0x60)(area, 5, &raw mut found),
        user::USER_NOT_FOUND
    );
    let gamertag = query(user::PROVIDER, user::GAMERTAG_IID);
    let (mut name, mut used) = ([0xFF_u8; 16], 0);
    let get = slot::<Gamertag>(gamertag, 0x18);
    assert_eq!(
        get(gamertag, handle, 0, 16, name.as_mut_ptr(), &raw mut used),
        S_OK
    );
    assert_eq!(&name[..used], b"Player\0");
    assert_eq!(
        get(gamertag, handle, 2, 16, name.as_mut_ptr(), &raw mut used),
        S_OK
    );
    assert_eq!(&name[..used], b"\0", "no modern suffix");
    let short = get(gamertag, handle, 0, 2, name.as_mut_ptr(), &raw mut used);
    assert_eq!(short, E_NOT_SUFFICIENT_BUFFER);
}

#[test]
fn privileges_are_granted_and_tokens_fail_offline() {
    type Check = extern "system" fn(This, usize, u32, u32, *mut u8, *mut u32) -> HRESULT;
    type Age = extern "system" fn(This, usize, *mut u32) -> HRESULT;
    type Token = extern "system" fn(
        This,
        usize,
        u32,
        *const u8,
        *const u8,
        usize,
        *const c_void,
        usize,
        *const c_void,
        *mut AsyncBlock,
    ) -> HRESULT;
    let area = query(user::PROVIDER, user::IID);
    let (mut has, mut reason) = (0_u8, 9_u32);
    assert_eq!(
        slot::<Check>(area, 0xa0)(area, 1, 0, 254, &raw mut has, &raw mut reason),
        S_OK
    );
    assert_eq!((has, reason), (1, 0));
    let mut age = 0;
    assert_eq!(slot::<Age>(area, 0x98)(area, 1, &raw mut age), S_OK);
    assert_eq!(age, 3, "adult");
    let mut block = AsyncBlock::on(0);
    let (none, text) = (std::ptr::null(), std::ptr::null());
    let url = c"https://example.invalid/".as_ptr().cast();
    let hr = slot::<Token>(area, 0xb8)(area, 1, 0, text, url, 0, none, 0, none, &raw mut block);
    assert_eq!(hr, S_OK);
    assert_eq!(wait(&mut block), user::FAILED_TO_GET_TOKEN);
    assert!(!gdk().tasks().is_filed(&raw mut block));
}

#[test]
fn networking_is_initialised_and_reaches_nothing() {
    type Hint = extern "system" fn(This, *mut network::ConnectivityHint) -> HRESULT;
    type PortResult = extern "system" fn(This, *mut AsyncBlock, *mut u16) -> HRESULT;
    type Url = extern "system" fn(This, *const u8, *mut AsyncBlock) -> HRESULT;
    let area = query(network::PROVIDER, network::IID_2026);
    let mut hint = network::ConnectivityHint {
        initialized: 0,
        ..network::OFFLINE
    };
    assert_eq!(slot::<Hint>(area, 0x78)(area, &raw mut hint), S_OK);
    assert_eq!(hint, network::OFFLINE);
    assert_eq!(size_of::<network::ConnectivityHint>(), 16);
    let mut block = AsyncBlock::on(0);
    assert_eq!(slot::<Begin>(area, 0x20)(area, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), S_OK);
    let mut port = 0;
    assert_eq!(
        slot::<PortResult>(area, 0x28)(area, &raw mut block, &raw mut port),
        S_OK
    );
    assert_eq!(port, network::UDP_PORT);
    let mut block = AsyncBlock::on(0);
    let url = c"https://example.invalid/".as_ptr().cast();
    assert_eq!(slot::<Url>(area, 0x40)(area, url, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), network::UNREACHABLE);
    assert!(!gdk().tasks().is_filed(&raw mut block));
}

#[test]
fn the_package_is_ours_complete_and_alone() {
    type Identifier = extern "system" fn(This, usize, *mut u8) -> HRESULT;
    type Availability = extern "system" fn(This, *const u8, u32, usize, *mut u32) -> HRESULT;
    type Mount = extern "system" fn(This, *const u8, *mut AsyncBlock) -> HRESULT;
    let area = query(package::PROVIDER, package::IID_2026);
    let mut id = [0_u8; 33];
    assert_eq!(
        slot::<Identifier>(area, 0x18)(area, id.len(), id.as_mut_ptr()),
        S_OK
    );
    let len = id.iter().position(|&b| b == 0).unwrap();
    assert_eq!(&id[..len], package::identifier().as_bytes());
    assert_eq!(len, 8);
    let mut ready = 9;
    let find = slot::<Availability>(area, 0x60);
    assert_eq!(find(area, id.as_ptr(), 0, 0, &raw mut ready), S_OK);
    assert_eq!(ready, 0);
    let other = c"FFFFFFFF".as_ptr().cast();
    if package::identifier() != "FFFFFFFF" {
        assert_eq!(find(area, other, 0, 0, &raw mut ready), package::NO_PACKAGE);
    }
    let mut block = AsyncBlock::on(0);
    assert_eq!(
        slot::<Mount>(area, 0x128)(area, other, &raw mut block),
        S_OK
    );
    assert_eq!(wait(&mut block), package::NO_PACKAGE);
}

#[test]
fn the_package_size_counts_every_file_below_the_folder() {
    let folder = tempfile::tempdir().unwrap();
    std::fs::write(folder.path().join("a.bin"), [0_u8; 100]).unwrap();
    std::fs::create_dir(folder.path().join("sub")).unwrap();
    std::fs::write(folder.path().join("sub").join("b.bin"), [0_u8; 23]).unwrap();
    assert_eq!(package::folder_bytes(folder.path()), 123);
}

#[test]
fn storage_space_is_the_quota_less_what_is_used_within_the_disk() {
    let space = local_storage::space(1000, 100, u64::MAX);
    assert_eq!(
        (
            space.used,
            space.total_free,
            space.available_free,
            space.total
        ),
        (100, 900, 900, 1000)
    );
    let tight = local_storage::space(1000, 100, 50);
    assert_eq!(tight.available_free, 50);
    assert_eq!(local_storage::space(10, 20, 0).total_free, 0);
}

#[test]
fn storage_paths_are_a_drive_root_once_mounted() {
    type Size = extern "system" fn(This, *mut usize) -> HRESULT;
    type Get = extern "system" fn(This, usize, *mut u8, *mut usize) -> HRESULT;
    type Prompt = extern "system" fn(This, u64, *mut AsyncBlock) -> HRESULT;
    let area = query(local_storage::PROVIDER, local_storage::IID_2026);
    let Some(letter) = crate::runtime::runtime().drives().storage_drive() else {
        // No drive mounted in this process: the path calls fail.
        let mut size = 0;
        assert_eq!(
            slot::<Size>(area, 0x18)(area, &raw mut size),
            super::NOT_SUPPORTED
        );
        let mut block = AsyncBlock::on(0);
        assert_eq!(slot::<Prompt>(area, 0x30)(area, 1, &raw mut block), S_OK);
        assert_eq!(wait(&mut block), E_ABORT);
        return;
    };
    let mut size = 0;
    assert_eq!(slot::<Size>(area, 0x18)(area, &raw mut size), S_OK);
    assert_eq!(size, 4);
    let (mut path, mut used) = ([0_u8; 4], 0);
    assert_eq!(
        slot::<Get>(area, 0x20)(area, 3, path.as_mut_ptr(), &raw mut used),
        E_FAIL
    );
    assert_eq!(
        slot::<Get>(area, 0x20)(area, 4, path.as_mut_ptr(), &raw mut used),
        S_OK
    );
    assert_eq!(char::from(path[0]), letter);
}

#[test]
fn hdr_stays_off() {
    type Hdr = extern "system" fn(This, u32, *mut c_void) -> u32;
    let area = query(display::HDR_PROVIDER, display::HDR_IID);
    let hdr = slot::<Hdr>(area, 0x20)(area, 0, std::ptr::null_mut());
    assert_eq!(hdr, display::HDR_DISABLED);
}

#[test]
fn the_system_area_reports_a_retail_console_and_the_title_id() {
    type Getter = extern "system" fn(This, usize, *mut u8, *mut usize) -> HRESULT;
    type TitleId = extern "system" fn(This, *mut u32) -> HRESULT;
    let area = query(system::PROVIDER, system::IID_2026);
    let mut buffer = [0xffu8; 64];
    let mut used = 0;
    let sandbox = slot::<Getter>(area, 0x20);
    assert_eq!(
        sandbox(area, buffer.len(), buffer.as_mut_ptr(), &raw mut used),
        S_OK
    );
    assert_eq!((&buffer[..used], used), (&b"RETAIL\0"[..], 7));
    // Too small a buffer is refused and nothing is written.
    let mut small = [0xffu8; 4];
    assert_eq!(
        sandbox(area, small.len(), small.as_mut_ptr(), &raw mut used),
        E_NOT_SUFFICIENT_BUFFER
    );
    assert_eq!(small, [0xff; 4]);
    for (offset, len) in [(0x18, 39), (0x28, 45)] {
        let getter = slot::<Getter>(area, offset);
        assert_eq!(
            getter(area, buffer.len(), buffer.as_mut_ptr(), &raw mut used),
            S_OK
        );
        assert_eq!((used, buffer[used - 1]), (len, 0), "slot {offset:#x}");
    }
    let title = query(system::TITLE_PROVIDER, system::TITLE_IID);
    let mut id = 1;
    assert_eq!(slot::<TitleId>(title, 0x18)(title, &raw mut id), S_OK);
    assert_eq!(id, gdk().manifest().title_id);
}

#[test]
fn the_game_is_licensed_full_and_active() {
    type Context = extern "system" fn(This, usize, *mut usize) -> HRESULT;
    type Begin = extern "system" fn(This, usize, *mut AsyncBlock) -> HRESULT;
    type Result = extern "system" fn(This, *mut AsyncBlock, *mut store::GameLicense) -> HRESULT;
    let area = query(store::PROVIDER, store::IID_2026);
    let mut context = 0;
    assert_eq!(slot::<Context>(area, 0x18)(area, 0, &raw mut context), S_OK);
    assert_ne!(context, 0);
    let mut block = AsyncBlock::on(0);
    assert_eq!(
        slot::<Begin>(area, 0xe0)(area, context, &raw mut block),
        S_OK
    );
    assert_eq!(wait(&mut block), S_OK);
    let mut license = std::mem::MaybeUninit::<store::GameLicense>::zeroed();
    let result = slot::<Result>(area, 0xe8);
    assert_eq!(result(area, &raw mut block, license.as_mut_ptr()), S_OK);
    // SAFETY: written by the call.
    let license = unsafe { license.assume_init() };
    assert_eq!((license.is_active, license.is_trial), (1, 0));
    assert_eq!(license.expiration, 0);
    let sku_len = license.sku_store_id.iter().position(|&b| b == 0).unwrap();
    assert!(license.sku_store_id[..sku_len].ends_with(b"/0010"));
    assert!(!gdk().tasks().is_filed(&raw mut block));
}

#[test]
fn only_the_games_own_package_is_licensed() {
    type Acquire = extern "system" fn(This, usize, *const u8, *mut AsyncBlock) -> HRESULT;
    type Result = extern "system" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;
    type Valid = extern "system" fn(This, usize) -> u8;
    let area = query(store::PROVIDER, store::DURABLES_IID);
    let licensed = |offset: usize, id: &[u8]| {
        let mut block = AsyncBlock::on(0);
        let begin = slot::<Acquire>(area, offset);
        assert_eq!(begin(area, 1, id.as_ptr(), &raw mut block), S_OK);
        assert_eq!(wait(&mut block), S_OK);
        let mut license = 0;
        let result = slot::<Result>(area, offset + 8);
        assert_eq!(result(area, &raw mut block, &raw mut license), S_OK);
        slot::<Valid>(area, 0xb0)(area, license)
    };
    let ours = format!("{}\0", package::identifier());
    assert_eq!(licensed(0xa0, ours.as_bytes()), 1);
    assert_eq!(licensed(0xa0, b"0000ABCD-other\0"), 0);
    assert_eq!(licensed(0x238, b"9DURABLE\0"), 0, "no durables owned");
}

#[test]
fn entitlements_are_empty_and_the_store_service_is_offline() {
    type Query = extern "system" fn(This, usize, u32, u32, *mut AsyncBlock) -> HRESULT;
    type Result = extern "system" fn(This, *mut AsyncBlock, *mut usize) -> HRESULT;
    type More = extern "system" fn(This, usize) -> u8;
    type Begin = extern "system" fn(This, usize, *mut AsyncBlock) -> HRESULT;
    type Count = extern "system" fn(This, *mut AsyncBlock, *mut u32) -> HRESULT;
    let area = query(store::PROVIDER, store::IID_2026);
    let mut block = AsyncBlock::on(0);
    let entitled = slot::<Query>(area, 0x48);
    assert_eq!(entitled(area, 1, 0xff, 25, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), S_OK);
    let mut handle = 0;
    let result = slot::<Result>(area, 0x50);
    assert_eq!(result(area, &raw mut block, &raw mut handle), S_OK);
    assert_eq!(slot::<More>(area, 0x80)(area, handle), 0);
    let mut block = AsyncBlock::on(0);
    let catalog = slot::<Query>(area, 0x28);
    assert_eq!(catalog(area, 1, 0xff, 25, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), store::NETWORK_ERROR);
    let result = slot::<Result>(area, 0x30);
    assert_eq!(
        result(area, &raw mut block, &raw mut handle),
        store::NETWORK_ERROR
    );
    let mut block = AsyncBlock::on(0);
    assert_eq!(slot::<Begin>(area, 0x1b8)(area, 1, &raw mut block), S_OK);
    assert_eq!(wait(&mut block), store::NETWORK_ERROR);
    let mut count = 7;
    let updates = slot::<Count>(area, 0x1c0);
    assert_eq!(
        updates(area, &raw mut block, &raw mut count),
        store::NETWORK_ERROR
    );
    assert_eq!(count, 7, "a failed call writes nothing");
}

#[test]
fn the_games_store_id_names_its_package_and_no_other_does() {
    type Identify = extern "system" fn(This, *const u8, usize, *mut u8) -> HRESULT;
    let area = query(store::PROVIDER, store::IID_2026);
    let identify = slot::<Identify>(area, 0x208);
    let mut buffer = [0_u8; 64];
    let other = b"9NOTINSTALLED\0";
    let hr = identify(area, other.as_ptr(), buffer.len(), buffer.as_mut_ptr());
    assert_eq!(hr, crate::com::E_INVALIDARG);
    let store_id = &gdk().manifest().store_id;
    if store_id.is_empty() {
        // No manifest beside the test binary: no store id to name.
        return;
    }
    let id = format!("{store_id}\0");
    let hr = identify(area, id.as_ptr(), buffer.len(), buffer.as_mut_ptr());
    assert_eq!(hr, S_OK);
    let len = buffer.iter().position(|&b| b == 0).unwrap();
    assert_eq!(&buffer[..len], package::identifier().as_bytes());
}

#[test]
fn the_served_areas_are_the_features_available() {
    type Available = extern "system" fn(This, u32) -> u8;
    let area = query(features::PROVIDER, features::PROVIDER);
    let available = slot::<Available>(area, 0x18);
    // Task queues, users, game saves and the store are served.
    for feature in [16, 18, 7, 14] {
        assert_eq!(available(area, feature), 1, "feature {feature}");
    }
    // Accessibility, speech, threads and streaming are not.
    for feature in [0, 13, 17, 21, 99] {
        assert_eq!(available(area, feature), 0, "feature {feature}");
    }
}
