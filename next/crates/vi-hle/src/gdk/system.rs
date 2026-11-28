//! The system area: the console's identity and its Xbox Live sandbox
//! (`XSystemGetConsoleId`, `XSystemGetXboxLiveSandboxId`,
//! `XSystemGetAppSpecificDeviceId`), and the title's own id
//! (`XGameGetXboxTitleId`).
//!
//! **The console's contract.** Each getter takes a buffer and its size and
//! writes a NUL-terminated string and the bytes it used (the console id is
//! 39 bytes, the device id 45); `XGameGetXboxTitleId` writes the title id.
//! A retail console's sandbox is `RETAIL`. Grand Theft Auto VI reads the
//! sandbox while it starts and stops at a breakpoint (fatal without a
//! debugger) when the call fails or the sandbox is not one it knows.
//!
//! **What we do.** One offline retail console: the sandbox is `RETAIL`, the
//! console and device ids are fixed values of our own, and the title id is
//! the manifest's. The system interface is the one Grand Theft Auto VI asks
//! for, whose slots 0x18, 0x20 and 0x28 are the three getters in that
//! order (as the old runtime found it, `crates/pvi-hle/src/modules/
//! xsystem.rs`); the title-id interface's 0x18 is the title id.
//!
//! **What is unknown.** The title-id interface's 0x20 (`XLaunchNewGame`)
//! is not served: it logs and fails.

use super::gdk;
use super::object::{AreaObject, Interface, This, add_ref, missing, put, put_string};
use crate::boundary::guard;
use crate::com::{E_INVALIDARG, HRESULT, Methods};

/// The system provider.
pub(crate) const PROVIDER: u128 = 0xe349_bd1a_fc20_4e40_b99c_4178_cc6b_409f;
/// Its interface as Grand Theft Auto VI asks for it.
pub(crate) const IID_2026: u128 = 0x1861_cf2e_e18b_4834_a9f5_b4a4_e6ef_b4cf;

/// The title-id provider.
pub(crate) const TITLE_PROVIDER: u128 = 0x973a_344e_24bf_4d0f_8457_56c5_3489_2b29;
/// Its interface.
pub(crate) const TITLE_IID: u128 = 0x2549_f142_6419_4a06_97b5_931a_ab7c_2f34;

/// A retail console's sandbox.
pub(crate) const SANDBOX: &str = "RETAIL";
/// The console id: 38 characters (39 bytes with the NUL).
pub(crate) const CONSOLE_ID: &str = "00000000000000000000000000000000000001";
/// The device id this title sees: base64 of 32 bytes of our own, 44
/// characters (45 bytes with the NUL).
pub(crate) const DEVICE_ID: &str = "UHJvamVjdCBWSSBvZmZsaW5lIGRldmljZSwgaWQgMDE=";

/// The system object.
pub(crate) static SYSTEM_OBJECT: AreaObject = AreaObject::new("system", &SYSTEM_METHODS);
/// The title-id object.
pub(crate) static TITLE_OBJECT: AreaObject = AreaObject::new("title", &TITLE_METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 2] = [
    Interface::new(PROVIDER, IID_2026, &SYSTEM_OBJECT),
    Interface::new(TITLE_PROVIDER, TITLE_IID, &TITLE_OBJECT),
];

/// Writes `text` for a getter of `size`-byte `buffer`.
fn string(text: &str, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    guard("XSystem getter", E_INVALIDARG, || {
        // SAFETY: the title passes a buffer of `size` bytes (or null) and
        // room for the count (or null), as the API documents.
        unsafe { put_string(text.as_bytes(), size, buffer, used) }
    })
}

/// `XSystemGetConsoleId(size, buffer, used)`.
extern "system" fn console_id(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    string(CONSOLE_ID, size, buffer, used)
}

/// `XSystemGetXboxLiveSandboxId(size, buffer, used)`.
extern "system" fn sandbox_id(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    string(SANDBOX, size, buffer, used)
}

/// `XSystemGetAppSpecificDeviceId(size, buffer, used)`.
extern "system" fn device_id(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    string(DEVICE_ID, size, buffer, used)
}

/// `XGameGetXboxTitleId(out)`.
extern "system" fn title_id(_: This, out: *mut u32) -> HRESULT {
    guard("XGameGetXboxTitleId", E_INVALIDARG, || {
        // SAFETY: the title passes room for the id, or null.
        unsafe { put(out, gdk().manifest().title_id) }
    })
}

/// The system object's method table.
static SYSTEM_METHODS: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    console_id as *const (), // 0x18
    sandbox_id as *const (), // 0x20
    device_id as *const (),  // 0x28
]);

/// The title-id object's method table.
static TITLE_METHODS: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    title_id as *const (), // 0x18
    missing::<4> as *const (),
]);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ids_have_the_lengths_the_api_documents() {
        assert_eq!(CONSOLE_ID.len() + 1, 39);
        assert_eq!(DEVICE_ID.len() + 1, 45);
    }
}
