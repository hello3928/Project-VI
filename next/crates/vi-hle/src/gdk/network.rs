//! The networking area (`XNetworking`), as an offline console answers it.
//!
//! **The console's contract.** A title waits for the network stack to be
//! initialised (the connectivity hint's `initialized`) before anything
//! else, reads the preferred local UDP multiplayer port, fetches the
//! security information of the services it calls (an allow list that comes
//! from the service) and verifies server certificates against it. Change
//! events report a new port or a new hint.
//!
//! **What we do.** The stack is initialised and reaches nothing: the hint
//! says no connectivity and never changes, the port is the documented
//! default, and the security information cannot be fetched
//! ([`UNREACHABLE`]), so no certificate passes. Events never fire. Nothing
//! here opens a socket.
//!
//! **What is unknown.** The meaning of the hint's interface type values;
//! 0 is reported.

use crate::boundary::guard;
use crate::com::{E_INVALIDARG, HRESULT, Methods, hresult};

use super::async_call::{AsyncBlock, Tasks, bytes_of};
use super::gdk;
use super::object::{
    AreaObject, Interface, This, add_ref, missing, put, register_never, unregister_never,
};

/// The networking provider.
pub(crate) const PROVIDER: u128 = 0x37e5_6907_2f10_41e8_b72f_36ed_b185_331a;
/// The interface as Grand Theft Auto VI asks for it: the slots it calls
/// (0x18-0x88) take the same arguments as under the provider's own id.
pub(crate) const IID_2026: u128 = 0xbf23_46b2_39af_4658_b5ea_4471_3c7e_83b3;

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)`: what needs the service.
pub(crate) const UNREACHABLE: HRESULT = hresult(0x8007_04CF);

/// The documented default preferred local UDP multiplayer port.
pub(crate) const UDP_PORT: u16 = 3074;

/// `XNetworkingConnectivityHint`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConnectivityHint {
    /// `XNetworkingConnectivityLevelHint`.
    pub level: u32,
    /// `XNetworkingConnectivityCostHint`.
    pub cost: u32,
    /// The interface type.
    pub interface_type: u32,
    /// Whether the stack is initialised.
    pub initialized: u8,
    /// Approaching the data limit.
    pub approaching_data_limit: u8,
    /// Over the data limit.
    pub over_data_limit: u8,
    /// Roaming.
    pub roaming: u8,
}

/// Initialised, no connectivity (level 1), cost unknown (0).
pub(crate) const OFFLINE: ConnectivityHint = ConnectivityHint {
    level: 1,
    cost: 0,
    interface_type: 0,
    initialized: 1,
    approaching_data_limit: 0,
    over_data_limit: 0,
    roaming: 0,
};

/// Identities of our async calls, told apart by address.
static PORT: u8 = 0;
static SECURITY: u8 = 0;

fn identity(marker: &'static u8) -> usize {
    std::ptr::from_ref(marker) as usize
}

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("networking", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 2] = [
    Interface::new(PROVIDER, PROVIDER, &OBJECT),
    Interface::new(PROVIDER, IID_2026, &OBJECT),
];

extern "system" fn udp_port(_: This, out: *mut u16) -> HRESULT {
    // SAFETY: null or room for a port.
    guard(
        "XNetworkingQueryPreferredLocalUdpMultiplayerPort",
        E_INVALIDARG,
        || unsafe { put(out, UDP_PORT) },
    )
}

extern "system" fn udp_port_async(_: This, block: *mut AsyncBlock) -> HRESULT {
    guard(
        "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsync",
        E_INVALIDARG,
        || {
            gdk()
                .tasks()
                .finished(block, identity(&PORT), Ok(bytes_of(&UDP_PORT)))
        },
    )
}

extern "system" fn udp_port_result(_: This, block: *mut AsyncBlock, out: *mut u16) -> HRESULT {
    guard(
        "XNetworkingQueryPreferredLocalUdpMultiplayerPortAsyncResult",
        E_INVALIDARG,
        || gdk().tasks().result_of(block, identity(&PORT), out),
    )
}

/// The allow list comes from the service: unreachable offline.
extern "system" fn security_info_async(
    _: This,
    _url: *const u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    guard(
        "XNetworkingQuerySecurityInformationForUrlAsync",
        E_INVALIDARG,
        || {
            tracing::debug!("security information for a URL: offline");
            gdk()
                .tasks()
                .finished(block, identity(&SECURITY), Err(UNREACHABLE))
        },
    )
}

extern "system" fn security_info_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard(
        "XNetworkingQuerySecurityInformationResultSize",
        E_INVALIDARG,
        || Tasks::result_size(block, out),
    )
}

extern "system" fn security_info_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    _info: *mut usize,
) -> HRESULT {
    guard(
        "XNetworkingQuerySecurityInformationResult",
        E_INVALIDARG,
        || {
            let tasks = gdk().tasks();
            tasks.result(block, identity(&SECURITY), size, buffer.cast(), used)
        },
    )
}

/// No security information exists offline, so no certificate passes.
extern "system" fn verify_certificate(_: This, _request: usize, _info: usize) -> HRESULT {
    UNREACHABLE
}

extern "system" fn connectivity_hint(_: This, out: *mut ConnectivityHint) -> HRESULT {
    // SAFETY: null or room for a hint.
    guard("XNetworkingGetConnectivityHint", E_INVALIDARG, || unsafe {
        put(out, OFFLINE)
    })
}

/// The area's method table.
static METHODS: Methods<18> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    udp_port as *const (),             // 0x18
    udp_port_async as *const (),       // 0x20
    udp_port_result as *const (),      // 0x28
    register_never as *const (),       // 0x30 port changed
    unregister_never as *const (),     // 0x38
    security_info_async as *const (),  // 0x40
    security_info_size as *const (),   // 0x48
    security_info_result as *const (), // 0x50
    security_info_async as *const (),  // 0x58 the same, UTF-16 URL
    security_info_size as *const (),   // 0x60
    security_info_result as *const (), // 0x68
    verify_certificate as *const (),   // 0x70
    connectivity_hint as *const (),    // 0x78
    register_never as *const (),       // 0x80 hint changed
    unregister_never as *const (),     // 0x88
]);
