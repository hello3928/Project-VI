//! The store area (`XStore`): the game's own licence, offline.
//!
//! **The console's contract.** A title opens a store context for its
//! user, then asks for its game licence, the licences of packages and
//! durables, the products the user is entitled to, and the store's
//! catalog, purchase and update pages. Each is an async call whose result
//! a matching slot reads. Licence-changed events report a licence lost or
//! gained.
//!
//! **What we do.** As an offline console with the game installed: the
//! game's licence is local, full and active, never a trial, for the SKU
//! `<store id>/0010` (the store's first SKU; the store id is the
//! manifest's). The game's own package ([`super::package::identifier`]) is
//! licensed; no other package or durable is. The user is entitled to no
//! products: queries are empty, one page long. What needs the store
//! service (the catalog, consumables, store ids for services, purchase,
//! product, redeem and update pages, downloads) completes with the
//! documented network error ([`NETWORK_ERROR`]). Contexts, queries and
//! licences are fixed handles: closing them holds nothing. Licence events
//! never fire. The slots and their order are as the old runtime found
//! them (`crates/pvi-hle/src/modules/xstore.rs`).
//!
//! **What is unknown.** The slots no title seen calls (products by id,
//! the game's and a package's product, "can acquire" checks, add-on
//! licences, licence tokens, rate and review); they fail as missing.

use std::ffi::c_void;

use crate::boundary::{TitleStr, guard};
use crate::com::{CBool, E_ILLEGAL_METHOD_CALL, E_INVALIDARG, HRESULT, Methods, S_OK, hresult};

use super::async_call::{AsyncBlock, bytes_of};
use super::gdk;
use super::object::{AreaObject, Interface, This, add_ref, missing, put, put_string, token};

/// The store provider.
pub(crate) const PROVIDER: u128 = 0x0dd1_12ac_7c24_448c_b92b_3960_fb5b_d30c;
/// The interface as Grand Theft Auto VI asks for it: the public API's
/// arguments in its 2020 order.
pub(crate) const IID_2026: u128 = 0xb09d_803c_2414_4a05_82c6_66df_dc9e_9a44;
/// The same table with durables' licences (0x238, 0x240).
pub(crate) const DURABLES_IID: u128 = 0x2d42_fea5_e71d_4b76_97cd_c50a_fbb3_ae5d;

/// The documented "failed to communicate with the store network".
pub(crate) const NETWORK_ERROR: HRESULT = hresult(0x8924_5301);

/// Fixed handles, told apart by address: a context, an empty product
/// query, and a valid and an invalid licence.
static CONTEXT: u8 = 0;
static QUERY: u8 = 0;
static VALID: u8 = 0;
static INVALID: u8 = 0;
/// Identities of our async calls, one per result shape.
static OFFLINE: u8 = 0;
static QUERY_CALL: u8 = 0;
static LICENSE_CALL: u8 = 0;
static GAME_LICENSE: u8 = 0;

fn handle(marker: &'static u8) -> usize {
    std::ptr::from_ref(marker) as usize
}

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("store", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 2] = [
    Interface::new(PROVIDER, IID_2026, &OBJECT),
    Interface::new(PROVIDER, DURABLES_IID, &OBJECT),
];

/// `XStoreGameLicense`, as the public API lays it out.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct GameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: CBool,
    pub is_trial_owned_by_this_user: CBool,
    pub is_disc_license: CBool,
    pub is_trial: CBool,
    pub trial_seconds_remaining: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration: i64,
}

const _: () = assert!(size_of::<GameLicense>() == 104);

/// The game's licence: full, active, without expiry.
pub(crate) fn game_license() -> GameLicense {
    let mut sku = [0_u8; 18];
    let id = format!("{}/0010", gdk().manifest().store_id);
    let len = id.len().min(sku.len() - 1);
    sku[..len].copy_from_slice(&id.as_bytes()[..len]);
    GameLicense {
        sku_store_id: sku,
        is_active: 1,
        is_trial_owned_by_this_user: 0,
        is_disc_license: 0,
        is_trial: 0,
        trial_seconds_remaining: 0,
        trial_unique_id: [0; 64],
        expiration: 0,
    }
}

/// A call that needs the store service: the network error.
fn offline(block: *mut AsyncBlock, what: &'static str) -> HRESULT {
    tracing::info!(what, "store call: offline");
    gdk()
        .tasks()
        .finished(block, handle(&OFFLINE), Err(NETWORK_ERROR))
}

/// The result slot of a call that failed: its status.
extern "system" fn status(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard("XStore result", E_INVALIDARG, || {
        gdk().tasks().status(block, false)
    })
}

/// A result slot with a value out: the call's status.
extern "system" fn status_out(_: This, block: *mut AsyncBlock, _out: *mut c_void) -> HRESULT {
    status(std::ptr::null(), block)
}

/// A result slot with a buffer out: the call's status.
extern "system" fn status_buffer(
    _: This,
    block: *mut AsyncBlock,
    _size: usize,
    _out: *mut c_void,
) -> HRESULT {
    status(std::ptr::null(), block)
}

extern "system" fn create_context(_: This, _user: usize, out: *mut usize) -> HRESULT {
    // SAFETY: null or room for a handle, as the title passes.
    guard("XStoreCreateContext", E_INVALIDARG, || unsafe {
        put(out, handle(&CONTEXT))
    })
}

extern "system" fn close(_: This, _: usize) {}

extern "system" fn associated_products_async(
    _: This,
    _: usize,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreQueryAssociatedProductsAsync", E_INVALIDARG, || {
        offline(block, "associated products")
    })
}

/// The user owns no add-ons: an empty query.
extern "system" fn entitled_products_async(
    _: This,
    _: usize,
    _kinds: u32,
    _per_page: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreQueryEntitledProductsAsync", E_INVALIDARG, || {
        let query = Ok(bytes_of(&handle(&QUERY)));
        gdk().tasks().finished(block, handle(&QUERY_CALL), query)
    })
}

extern "system" fn query_result(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XStore query result", E_INVALIDARG, || {
        gdk().tasks().result_of(block, handle(&QUERY_CALL), out)
    })
}

/// A query is empty, so the callback never runs.
extern "system" fn enumerate_products(_: This, _: usize, _: usize, _: usize) -> HRESULT {
    S_OK
}

extern "system" fn has_more_pages(_: This, _: usize) -> CBool {
    0
}

/// There is no next page to ask for.
extern "system" fn next_page_async(_: This, _: usize, block: *mut AsyncBlock) -> HRESULT {
    guard("XStoreProductsQueryNextPageAsync", E_INVALIDARG, || {
        let refused = Err(E_ILLEGAL_METHOD_CALL);
        gdk().tasks().finished(block, handle(&QUERY_CALL), refused)
    })
}

/// A licence call over: valid when `owned`.
fn license_for(owned: bool, block: *mut AsyncBlock) -> HRESULT {
    let license = handle(if owned { &VALID } else { &INVALID });
    let result = Ok(bytes_of(&license));
    gdk().tasks().finished(block, handle(&LICENSE_CALL), result)
}

/// Only the game's own package is installed, so only its licence is valid.
extern "system" fn license_for_package_async(
    _: This,
    _: usize,
    package: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreAcquireLicenseForPackageAsync", E_INVALIDARG, || {
        // SAFETY: the title passes a NUL-terminated identifier or null.
        let text = unsafe { TitleStr::narrow(package) };
        let id = text.read().ok().flatten();
        let ours = super::package::identifier();
        let owned = id.is_some_and(|id| id.eq_ignore_ascii_case(ours.as_bytes()));
        license_for(owned, block)
    })
}

/// The user owns no durables: their licences are not valid.
extern "system" fn license_for_durables_async(
    _: This,
    _: usize,
    _store_id: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreAcquireLicenseForDurablesAsync", E_INVALIDARG, || {
        license_for(false, block)
    })
}

extern "system" fn license_result(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XStore licence result", E_INVALIDARG, || {
        gdk().tasks().result_of(block, handle(&LICENSE_CALL), out)
    })
}

extern "system" fn is_license_valid(_: This, license: usize) -> CBool {
    u8::from(license == handle(&VALID))
}

extern "system" fn game_license_async(_: This, _: usize, block: *mut AsyncBlock) -> HRESULT {
    guard("XStoreQueryGameLicenseAsync", E_INVALIDARG, || {
        tracing::info!("XStoreQueryGameLicenseAsync: full, active");
        let license = Ok(bytes_of(&game_license()));
        gdk()
            .tasks()
            .finished(block, handle(&GAME_LICENSE), license)
    })
}

extern "system" fn game_license_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut GameLicense,
) -> HRESULT {
    guard("XStoreQueryGameLicenseResult", E_INVALIDARG, || {
        gdk().tasks().result_of(block, handle(&GAME_LICENSE), out)
    })
}

/// A call of the shape (context, store id, block) that needs the service.
extern "system" fn by_store_id_offline(
    _: This,
    _: usize,
    _store_id: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStore call", E_INVALIDARG, || {
        offline(block, "a store id call")
    })
}

extern "system" fn report_fulfillment_async(
    _: This,
    _: usize,
    _store_id: *const u8,
    _quantity: u32,
    _tracking_id: *const c_void,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard(
        "XStoreReportConsumableFulfillmentAsync",
        E_INVALIDARG,
        || offline(block, "consumable fulfillment"),
    )
}

/// Store ids for services: collections and purchases alike.
extern "system" fn user_id_async(
    _: This,
    _: usize,
    _ticket: *const u8,
    _publisher_user_id: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreGetUserStoreIdAsync", E_INVALIDARG, || {
        offline(block, "user store id")
    })
}

extern "system" fn purchase_ui_async(
    _: This,
    _: usize,
    _store_id: *const u8,
    _name: *const u8,
    _json: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreShowPurchaseUIAsync", E_INVALIDARG, || {
        offline(block, "purchase page")
    })
}

extern "system" fn redeem_ui_async(
    _: This,
    _: usize,
    _token: *const u8,
    _allowed: usize,
    _allowed_count: usize,
    _disallow_csv: CBool,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard("XStoreShowRedeemTokenUIAsync", E_INVALIDARG, || {
        offline(block, "redeem page")
    })
}

/// A call of the shape (context, block) that needs the service.
extern "system" fn context_offline(_: This, _: usize, block: *mut AsyncBlock) -> HRESULT {
    guard("XStore call", E_INVALIDARG, || {
        offline(block, "update check")
    })
}

/// Downloads and installs, of updates or of packages by store id.
extern "system" fn install_async(
    _: This,
    _: usize,
    _ids: usize,
    _count: usize,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard(
        "XStoreDownloadAndInstallPackagesAsync",
        E_INVALIDARG,
        || offline(block, "package download"),
    )
}

/// The game's own store id names its package; any other id is an invalid
/// argument, as documented.
extern "system" fn package_identifier(
    _: This,
    store_id: *const u8,
    size: usize,
    buffer: *mut u8,
) -> HRESULT {
    guard("XStoreQueryPackageIdentifier", E_INVALIDARG, || {
        // SAFETY: the title passes a NUL-terminated store id or null.
        let text = unsafe { TitleStr::narrow(store_id) };
        let id = text.read().ok().flatten();
        let ours = &gdk().manifest().store_id;
        if ours.is_empty() || id != Some(ours.as_bytes()) {
            return E_INVALIDARG;
        }
        let package = super::package::identifier();
        // SAFETY: the title's buffer of `size` bytes.
        unsafe { put_string(package.as_bytes(), size, buffer, std::ptr::null_mut()) }
    })
}

/// Licences never change offline: a token for a callback never called.
extern "system" fn register(
    _: This,
    _: usize,
    _queue: usize,
    _context: usize,
    _callback: usize,
    out: *mut u64,
) -> HRESULT {
    // SAFETY: null or room for a token.
    guard("XStore event registration", E_INVALIDARG, || unsafe {
        put(out, token())
    })
}

extern "system" fn unregister(_: This, _: usize, _token: u64, _wait: CBool) -> CBool {
    1
}

/// The area's method table.
static METHODS: Methods<77> = Methods([
    missing::<0> as *const (),               // 0x00 QueryInterface
    add_ref as *const (),                    // 0x08 AddRef
    add_ref as *const (),                    // 0x10 Release
    create_context as *const (),             // 0x18
    close as *const (),                      // 0x20
    associated_products_async as *const (),  // 0x28
    query_result as *const (),               // 0x30
    missing::<7> as *const (),               // 0x38 products by id
    missing::<8> as *const (),               // 0x40
    entitled_products_async as *const (),    // 0x48
    query_result as *const (),               // 0x50
    missing::<11> as *const (),              // 0x58 the game's product
    missing::<12> as *const (),              // 0x60
    missing::<13> as *const (),              // 0x68 a package's product
    missing::<14> as *const (),              // 0x70
    enumerate_products as *const (),         // 0x78
    has_more_pages as *const (),             // 0x80
    next_page_async as *const (),            // 0x88
    query_result as *const (),               // 0x90
    close as *const (),                      // 0x98 a product query
    license_for_package_async as *const (),  // 0xa0
    license_result as *const (),             // 0xa8
    is_license_valid as *const (),           // 0xb0
    close as *const (),                      // 0xb8 a licence
    missing::<24> as *const (),              // 0xc0 can acquire, store id
    missing::<25> as *const (),              // 0xc8
    missing::<26> as *const (),              // 0xd0 can acquire, package
    missing::<27> as *const (),              // 0xd8
    game_license_async as *const (),         // 0xe0
    game_license_result as *const (),        // 0xe8
    missing::<30> as *const (),              // 0xf0 add-on licences
    missing::<31> as *const (),              // 0xf8
    missing::<32> as *const (),              // 0x100
    by_store_id_offline as *const (),        // 0x108 consumable balance
    status_out as *const (),                 // 0x110
    report_fulfillment_async as *const (),   // 0x118
    status_out as *const (),                 // 0x120
    user_id_async as *const (),              // 0x128 collections id
    status_out as *const (),                 // 0x130
    status_buffer as *const (),              // 0x138
    user_id_async as *const (),              // 0x140 purchase id
    status_out as *const (),                 // 0x148
    status_buffer as *const (),              // 0x150
    missing::<43> as *const (),              // 0x158 licence token
    missing::<44> as *const (),              // 0x160
    missing::<45> as *const (),              // 0x168
    missing::<46> as *const (),              // 0x170
    missing::<47> as *const (),              // 0x178
    missing::<48> as *const (),              // 0x180
    purchase_ui_async as *const (),          // 0x188
    status as *const (),                     // 0x190
    missing::<51> as *const (),              // 0x198 rate and review
    missing::<52> as *const (),              // 0x1a0
    redeem_ui_async as *const (),            // 0x1a8
    status as *const (),                     // 0x1b0
    context_offline as *const (),            // 0x1b8 update check
    status_out as *const (),                 // 0x1c0
    status_buffer as *const (),              // 0x1c8
    missing::<58> as *const (),              // 0x1d0 download updates
    missing::<59> as *const (),              // 0x1d8
    install_async as *const (),              // 0x1e0 install updates
    status as *const (),                     // 0x1e8
    install_async as *const (),              // 0x1f0 packages by store id
    status_out as *const (),                 // 0x1f8
    status_buffer as *const (),              // 0x200
    package_identifier as *const (),         // 0x208
    register as *const (),                   // 0x210 game licence changed
    unregister as *const (),                 // 0x218
    register as *const (),                   // 0x220 package licence lost
    unregister as *const (),                 // 0x228
    missing::<70> as *const (),              // 0x230
    license_for_durables_async as *const (), // 0x238
    license_result as *const (),             // 0x240
    missing::<73> as *const (),              // 0x248 associated products page
    missing::<74> as *const (),              // 0x250
    by_store_id_offline as *const (),        // 0x258 product page
    status as *const (),                     // 0x260
]);
