//! The feature area (`XGameRuntimeIsFeatureAvailable`): which runtime
//! areas this runtime has.
//!
//! **The console's contract.** A title asks whether a runtime feature is
//! there, by its number in the public `XGameRuntimeFeature` list, before
//! it uses the area; the interface id is the provider's own.
//!
//! **What we do.** A feature is available when its area is served here
//! ([`super`]'s list): async calls and providers, display, the game (its
//! title id), game saves, networking, packages, persistent local storage,
//! the store, the system, task queues, users and error reports. The rest
//! (accessibility, app capture, invites, game UI, the launcher, speech,
//! threads, game events, streaming) are not, as their areas fail when
//! asked for. The feature numbers are the public list's, as the old
//! runtime used them (`crates/pvi-hle/src/modules/xgame.rs`).

use crate::com::{CBool, Methods};

use super::object::{AreaObject, Interface, This, add_ref, missing};

/// The provider, which is also the interface id.
pub(crate) const PROVIDER: u128 = 0x8836_fe87_edb9_4fe3_8dad_05f0_d2cd_5b40;

/// `XGameRuntimeFeature` numbers of the areas served: async calls (2) and
/// providers (3), display (4), game (5), game saves (7), networking (10),
/// packages (11), persistent local storage (12), store (14), system (15),
/// task queues (16), users (18), error reports (19).
pub(crate) const AVAILABLE: [u32; 13] = [2, 3, 4, 5, 7, 10, 11, 12, 14, 15, 16, 18, 19];

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("features", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 1] = [Interface::new(PROVIDER, PROVIDER, &OBJECT)];

/// `XGameRuntimeIsFeatureAvailable(feature)`.
extern "system" fn is_available(_: This, feature: u32) -> CBool {
    let available = AVAILABLE.contains(&feature);
    tracing::debug!(feature, available, "XGameRuntimeIsFeatureAvailable");
    u8::from(available)
}

/// The area's method table.
static METHODS: Methods<4> = Methods([
    missing::<0> as *const (), // 0x00 QueryInterface
    add_ref as *const (),      // 0x08 AddRef
    add_ref as *const (),      // 0x10 Release
    is_available as *const (), // 0x18
]);
