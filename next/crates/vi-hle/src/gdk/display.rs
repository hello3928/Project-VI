//! The display area: HDR output (`XDisplayTryEnableHdrMode`).
//!
//! **The console's contract.** A title asks to turn HDR output on with a
//! preference and receives the mode it got (`XDisplayHdrModeResult`:
//! unknown 0, enabled 1, disabled 2) and, when enabled, the display's
//! luminance in the info it passes.
//!
//! **What we do.** The host presents in SDR, so HDR is disabled and the
//! title renders SDR; the info is left as the title passed it.
//!
//! **What is unknown.** The slot at 0x18 (the older form of the call); no
//! title seen calls it.

use std::ffi::c_void;

use crate::com::Methods;

use super::object::{AreaObject, Interface, This, add_ref, missing};

/// The HDR provider.
pub(crate) const HDR_PROVIDER: u128 = 0x03f0_fe74_fdd9_4e5c_b630_f933_9c47_acc5;
/// Its interface.
pub(crate) const HDR_IID: u128 = 0x35f0_7670_706e_4bfb_9476_0907_98c5_ebf3;

/// `XDisplayHdrModeResult::Disabled`.
pub(crate) const HDR_DISABLED: u32 = 2;

/// The HDR object.
pub(crate) static HDR_OBJECT: AreaObject = AreaObject::new("hdr", &HDR_METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 1] = [Interface::new(HDR_PROVIDER, HDR_IID, &HDR_OBJECT)];

/// HDR stays off: the host presents SDR.
extern "system" fn try_enable_hdr(_: This, preference: u32, _info: *mut c_void) -> u32 {
    tracing::info!(preference, "HDR mode: disabled (SDR presentation)");
    HDR_DISABLED
}

/// The HDR object's method table.
static HDR_METHODS: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);
