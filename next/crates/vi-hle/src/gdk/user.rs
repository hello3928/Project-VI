//! The user area (`XUser`): one local user, signed in, offline.
//!
//! **The console's contract.** A title adds its user (`XUserAddAsync`,
//! usually silently), then reads the user's ids, gamertag, age group and
//! privileges through a user handle, which it duplicates and closes. Tokens
//! for web services come from the service. Change events report sign-ins,
//! sign-outs and devices joining a user.
//!
//! **What we do.** There is one user, never a guest, an adult with every
//! privilege, called [`GAMERTAG`]; its handle is a fixed value, so
//! duplicating and closing it hold nothing. Adding the user completes at
//! once. Tokens fail as the service would offline
//! ([`FAILED_TO_GET_TOKEN`]). Events never fire. No input device belongs
//! to the user.
//!
//! **What is unknown.** Slots no title seen calls (maximum users, gamer
//! pictures, the UTF-16 token calls, resolving issues with UI); they fail
//! as missing.

use std::ffi::c_void;

use crate::boundary::guard;
use crate::com::{CBool, E_INVALIDARG, HRESULT, Methods, hresult, write_out};

use super::async_call::{AsyncBlock, Tasks, bytes_of};
use super::gdk;
use super::object::{
    AreaObject, Interface, This, add_ref, missing, put, put_string, register_never,
    unregister_never,
};

/// The user provider.
pub(crate) const PROVIDER: u128 = 0x01ac_d177_91f9_4763_a38e_ccbb_55ce_32e0;
/// Its main interface.
pub(crate) const IID: u128 = 0xeb9b_f948_18dc_4d82_bbcc_40e0_a809_c4c0;
/// The interface a title asks for to read a gamertag.
pub(crate) const GAMERTAG_IID: u128 = 0xcef4_fac0_7676_4a94_a119_4c43_f9eb_5b74;
/// The user's devices.
pub(crate) const DEVICE_PROVIDER: u128 = 0x7d82_4997_10dc_45ab_86b7_2737_767c_0bf1;
/// Its interface.
pub(crate) const DEVICE_IID: u128 = 0x0cc6_a956_e7e1_4fdf_9341_9d5d_a649_ebc8;

/// The documented "no such user" result.
pub(crate) const USER_NOT_FOUND: HRESULT = hresult(0x8924_5104);
/// "Failed to get a token": tokens come from the service.
pub(crate) const FAILED_TO_GET_TOKEN: HRESULT = hresult(0x8924_5111);

/// The user's Xbox user id.
pub(crate) const XUID: u64 = 0x0009_0000_0000_0001;
/// The user's local id.
pub(crate) const LOCAL_ID: u64 = 1;
/// The user's gamertag.
pub(crate) const GAMERTAG: &[u8] = b"Player";
/// `XUserAgeGroup::Adult`.
const ADULT: u32 = 3;
/// `XUserState::SignedIn`.
const SIGNED_IN: u32 = 0;
/// `XUserGamertagComponent::ModernSuffix`, which our user has none of.
const MODERN_SUFFIX: u32 = 2;

/// The user's handle: an address of ours, never dereferenced.
static USER: u8 = 0;
/// Identities of our async calls, told apart by address.
static ADD: u8 = 0;
static RESOLVE: u8 = 0;
static TOKEN: u8 = 0;

/// The user's handle.
fn user() -> usize {
    std::ptr::from_ref(&USER) as usize
}

fn identity(marker: &'static u8) -> usize {
    std::ptr::from_ref(marker) as usize
}

/// The user area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("user", &METHODS);
/// The gamertag interface's object.
pub(crate) static GAMERTAG_OBJECT: AreaObject = AreaObject::new("user gamertag", &GAMERTAG_METHODS);
/// The device interface's object.
pub(crate) static DEVICE_OBJECT: AreaObject = AreaObject::new("user devices", &DEVICE_METHODS);

/// What the area serves. Grand Theft Auto VI asks with the provider's id
/// as the interface; it calls the same slots with the same arguments.
pub(crate) const INTERFACES: [Interface; 4] = [
    Interface::new(PROVIDER, IID, &OBJECT),
    Interface::new(PROVIDER, PROVIDER, &OBJECT),
    Interface::new(PROVIDER, GAMERTAG_IID, &GAMERTAG_OBJECT),
    Interface::new(DEVICE_PROVIDER, DEVICE_IID, &DEVICE_OBJECT),
];

/// Writes the user's handle to `out` when `found`, else "no such user".
fn found(found: bool, out: *mut usize) -> HRESULT {
    if !found {
        return USER_NOT_FOUND;
    }
    // SAFETY: null or room for a handle, as the title passes.
    unsafe { put(out, user()) }
}

extern "system" fn duplicate(_: This, _: usize, out: *mut usize) -> HRESULT {
    guard("XUserDuplicateHandle", E_INVALIDARG, || found(true, out))
}

extern "system" fn close(_: This, _: usize) {}

extern "system" fn compare(_: This, a: usize, b: usize) -> i32 {
    i32::from(a != b)
}

extern "system" fn add_async(_: This, options: u32, block: *mut AsyncBlock) -> HRESULT {
    guard("XUserAddAsync", E_INVALIDARG, || {
        tracing::info!(options, "XUserAddAsync: the local user");
        let result = Ok(bytes_of(&user()));
        gdk().tasks().finished(block, identity(&ADD), result)
    })
}

extern "system" fn add_result(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XUserAddResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, identity(&ADD), out)
    })
}

extern "system" fn get_local_id(_: This, _: usize, out: *mut u64) -> HRESULT {
    // SAFETY: null or room for an id.
    guard("XUserGetLocalId", E_INVALIDARG, || unsafe {
        put(out, LOCAL_ID)
    })
}

extern "system" fn find_by_local_id(_: This, id: u64, out: *mut usize) -> HRESULT {
    guard("XUserFindUserByLocalId", E_INVALIDARG, || {
        found(id == LOCAL_ID, out)
    })
}

extern "system" fn get_id(_: This, _: usize, out: *mut u64) -> HRESULT {
    // SAFETY: null or room for an id.
    guard("XUserGetId", E_INVALIDARG, || unsafe { put(out, XUID) })
}

extern "system" fn find_by_id(_: This, id: u64, out: *mut usize) -> HRESULT {
    guard("XUserFindUserById", E_INVALIDARG, || found(id == XUID, out))
}

extern "system" fn get_is_guest(_: This, _: usize, out: *mut CBool) -> HRESULT {
    // SAFETY: null or room for a bool.
    guard("XUserGetIsGuest", E_INVALIDARG, || unsafe { put(out, 0) })
}

extern "system" fn get_state(_: This, _: usize, out: *mut u32) -> HRESULT {
    // SAFETY: null or room for a state.
    guard("XUserGetState", E_INVALIDARG, || unsafe {
        put(out, SIGNED_IN)
    })
}

/// The gamertag component asked for: our user has no suffix, so the
/// modern suffix is empty and every other component is the name.
extern "system" fn get_gamertag(
    _: This,
    _: usize,
    component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    guard("XUserGetGamertag", E_INVALIDARG, || {
        let text: &[u8] = if component == MODERN_SUFFIX {
            b""
        } else {
            GAMERTAG
        };
        // SAFETY: the title's buffer of `size` bytes and its `used`.
        unsafe { put_string(text, size, buffer, used) }
    })
}

extern "system" fn get_age_group(_: This, _: usize, out: *mut u32) -> HRESULT {
    // SAFETY: null or room for an age group.
    guard("XUserGetAgeGroup", E_INVALIDARG, || unsafe {
        put(out, ADULT)
    })
}

/// Every privilege is granted; no deny reason.
extern "system" fn check_privilege(
    _: This,
    _: usize,
    _options: u32,
    _privilege: u32,
    has: *mut CBool,
    reason: *mut u32,
) -> HRESULT {
    guard("XUserCheckPrivilege", E_INVALIDARG, || {
        // SAFETY: null or room for a reason.
        unsafe { write_out(reason, 0) };
        // SAFETY: null or room for a bool.
        unsafe { put(has, 1) }
    })
}

/// Nothing to resolve: every privilege is granted.
extern "system" fn resolve_privilege_async(
    _: This,
    _: usize,
    _options: u32,
    _privilege: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XUserResolvePrivilegeWithUiAsync", E_INVALIDARG, || {
        gdk()
            .tasks()
            .finished(block, identity(&RESOLVE), Ok(Vec::new()))
    })
}

extern "system" fn resolve_privilege_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard("XUserResolvePrivilegeWithUiResult", E_INVALIDARG, || {
        let none = std::ptr::null_mut();
        gdk()
            .tasks()
            .result(block, identity(&RESOLVE), 0, none, none.cast())
    })
}

/// Tokens and signatures come from the service: offline, they fail.
extern "system" fn token_async(
    _: This,
    _: usize,
    _options: u32,
    _method: *const u8,
    _url: *const u8,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XUserGetTokenAndSignatureAsync", E_INVALIDARG, || {
        tracing::debug!("XUserGetTokenAndSignatureAsync: offline");
        let result = Err(FAILED_TO_GET_TOKEN);
        gdk().tasks().finished(block, identity(&TOKEN), result)
    })
}

extern "system" fn token_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XUserGetTokenAndSignatureResultSize", E_INVALIDARG, || {
        Tasks::result_size(block, out)
    })
}

extern "system" fn token_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    buffer: *mut c_void,
    _data: *mut *const c_void,
    used: *mut usize,
) -> HRESULT {
    guard("XUserGetTokenAndSignatureResult", E_INVALIDARG, || {
        gdk()
            .tasks()
            .result(block, identity(&TOKEN), size, buffer, used)
    })
}

/// No input device belongs to the user.
extern "system" fn find_for_device(_: This, _device: *const c_void, _: *mut usize) -> HRESULT {
    USER_NOT_FOUND
}

/// The user area's method table.
static METHODS: Methods<35> = Methods([
    missing::<0> as *const (),             // 0x00 QueryInterface
    add_ref as *const (),                  // 0x08 AddRef
    add_ref as *const (),                  // 0x10 Release
    duplicate as *const (),                // 0x18
    close as *const (),                    // 0x20
    compare as *const (),                  // 0x28
    missing::<6> as *const (),             // 0x30 maximum users
    add_async as *const (),                // 0x38
    add_result as *const (),               // 0x40
    get_local_id as *const (),             // 0x48
    find_by_local_id as *const (),         // 0x50
    get_id as *const (),                   // 0x58
    find_by_id as *const (),               // 0x60
    get_is_guest as *const (),             // 0x68
    get_state as *const (),                // 0x70
    get_gamertag as *const (),             // 0x78
    missing::<16> as *const (),            // 0x80 gamer picture
    missing::<17> as *const (),            // 0x88
    missing::<18> as *const (),            // 0x90
    get_age_group as *const (),            // 0x98
    check_privilege as *const (),          // 0xa0
    resolve_privilege_async as *const (),  // 0xa8
    resolve_privilege_result as *const (), // 0xb0
    token_async as *const (),              // 0xb8
    token_size as *const (),               // 0xc0
    token_result as *const (),             // 0xc8
    missing::<26> as *const (),            // 0xd0 token, UTF-16
    missing::<27> as *const (),            // 0xd8
    missing::<28> as *const (),            // 0xe0
    missing::<29> as *const (),            // 0xe8 resolve an issue with UI
    missing::<30> as *const (),            // 0xf0
    missing::<31> as *const (),            // 0xf8
    missing::<32> as *const (),            // 0x100
    register_never as *const (),           // 0x108 user changed
    unregister_never as *const (),         // 0x110
]);

/// The gamertag interface's method table.
static GAMERTAG_METHODS: Methods<4> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    get_gamertag as *const (), // 0x18
]);

/// The device interface's method table.
static DEVICE_METHODS: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    find_for_device as *const (),  // 0x18
    register_never as *const (),   // 0x20 a device joined a user
    unregister_never as *const (), // 0x28
]);
