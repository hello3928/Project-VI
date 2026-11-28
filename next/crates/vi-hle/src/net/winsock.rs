//! Winsock, offline: what leaves the machine's loopback is refused.
//!
//! The calls that choose where a socket goes are ours: `bind` narrows a
//! bind to all interfaces to loopback and refuses any other address with
//! `WSAEADDRNOTAVAIL`, so nothing on the network can connect in;
//! `connect` and `sendto` reach loopback only and fail with
//! `WSAENETUNREACH` elsewhere; `getaddrinfo` and `gethostbyname` resolve
//! `localhost` and numeric addresses (the host converts them, with no
//! resolver) and fail with `WSAHOST_NOT_FOUND` for any other name;
//! `gethostname` is `localhost`. The other functions the title imports
//! make, use and close sockets that can only reach loopback, or convert
//! values, and are the host's own.
//!
//! Winsock imports by ordinal; the numbers are the fixed ones of Winsock
//! 1.1 and 2 ([`ORDINALS`]).

use std::ffi::c_void;
use std::net::{Ipv4Addr, Ipv6Addr};

use vi_core::RateLimited;

use crate::boundary::{TitleStr, guard, set_last_error};
use crate::host;

/// `SOCKET_ERROR`.
pub const SOCKET_ERROR: i32 = -1;
/// The network is unreachable.
pub const WSAENETUNREACH: u32 = 10051;
/// The address is not this machine's.
pub const WSAEADDRNOTAVAIL: u32 = 10049;
/// A bad pointer or a buffer too small.
pub const WSAEFAULT: u32 = 10014;
/// The address family is not supported.
pub const WSAEAFNOSUPPORT: u32 = 10047;
/// No such host.
pub const WSAHOST_NOT_FOUND: u32 = 11001;
const AF_INET: u16 = 2;
const AF_INET6: u16 = 23;
/// `AI_NUMERICHOST`: convert, never resolve.
const AI_NUMERICHOST: i32 = 0x4;
/// The name `gethostname` returns.
const HOST_NAME: &[u8] = b"localhost\0";

/// The Winsock ordinals the title imports, and the names they stand for.
pub const ORDINALS: &[(u16, &str)] = &[
    (1, "accept"),
    (2, "bind"),
    (3, "closesocket"),
    (4, "connect"),
    (6, "getsockname"),
    (7, "getsockopt"),
    (9, "htons"),
    (10, "ioctlsocket"),
    (11, "inet_addr"),
    (13, "listen"),
    (16, "recv"),
    (17, "recvfrom"),
    (18, "select"),
    (19, "send"),
    (20, "sendto"),
    (21, "setsockopt"),
    (22, "shutdown"),
    (23, "socket"),
    (52, "gethostbyname"),
    (57, "gethostname"),
    (111, "WSAGetLastError"),
    (115, "WSAStartup"),
    (151, "__WSAFDIsSet"),
];

static REFUSED_CONNECT: RateLimited =
    RateLimited::new("offline: a connect or send past loopback was refused");
static REFUSED_BIND: RateLimited =
    RateLimited::new("offline: a bind to a network address was refused");
static REFUSED_LOOKUP: RateLimited = RateLimited::new("offline: a host name lookup was refused");

/// Where a socket address points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// The machine's loopback.
    Loopback,
    /// All interfaces (`0.0.0.0`, `::`).
    Unspecified,
    /// Anywhere else.
    Network,
}

/// Where the IPv4 or IPv6 `sockaddr` `bytes` points; `None` for another
/// family or a short address.
#[must_use]
pub fn reach(bytes: &[u8]) -> Option<Reach> {
    let family = u16::from_le_bytes([*bytes.first()?, *bytes.get(1)?]);
    let ip: std::net::IpAddr = match family {
        AF_INET => Ipv4Addr::from(<[u8; 4]>::try_from(bytes.get(4..8)?).ok()?).into(),
        AF_INET6 => Ipv6Addr::from(<[u8; 16]>::try_from(bytes.get(8..24)?).ok()?).into(),
        _ => return None,
    };
    let ip = ip.to_canonical();
    Some(if ip.is_loopback() {
        Reach::Loopback
    } else if ip.is_unspecified() {
        Reach::Unspecified
    } else {
        Reach::Network
    })
}

/// The longest `sockaddr` read: `SOCKADDR_IN6`.
const MAX_SOCKADDR: usize = 28;

/// The title's `sockaddr` of `len` bytes, copied; `None` if it is null or
/// its length is out of range.
///
/// # Safety
///
/// `name` is null or readable for `len` bytes.
unsafe fn sockaddr(name: *const u8, len: i32) -> Option<([u8; MAX_SOCKADDR], usize)> {
    let len = usize::try_from(len)
        .ok()
        .filter(|len| (4..=MAX_SOCKADDR).contains(len))?;
    if name.is_null() {
        return None;
    }
    let mut copy = [0; MAX_SOCKADDR];
    // SAFETY: the caller's promise.
    unsafe { std::ptr::copy_nonoverlapping(name, copy.as_mut_ptr(), len) };
    Some((copy, len))
}

/// `copy` pointed at loopback, keeping its family and port.
fn to_loopback(copy: &mut [u8; MAX_SOCKADDR]) {
    if u16::from_le_bytes([copy[0], copy[1]]) == AF_INET {
        copy[4..8].copy_from_slice(&Ipv4Addr::LOCALHOST.octets());
    } else {
        copy[8..24].copy_from_slice(&Ipv6Addr::LOCALHOST.octets());
    }
}

type AddressCall = unsafe extern "system" fn(usize, *const u8, i32) -> i32;

/// Calls the host's `name` (`bind` or `connect`) with `address`.
fn host_address_call(name: &str, socket: usize, address: &[u8]) -> i32 {
    // SAFETY: `bind` and `connect` have this signature.
    let Some(call) = (unsafe { host::function::<AddressCall>("ws2_32.dll", name) }) else {
        return fail(WSAENETUNREACH);
    };
    let len = i32::try_from(address.len()).unwrap_or(0);
    // SAFETY: the title's socket and an address of ours.
    unsafe { call(socket, address.as_ptr(), len) }
}

fn fail(code: u32) -> i32 {
    set_last_error(code);
    SOCKET_ERROR
}

/// `bind(socket, name, len)`.
///
/// # Safety
///
/// `name` is null or readable for `len` bytes.
pub(crate) unsafe extern "system" fn bind(socket: usize, name: *const u8, len: i32) -> i32 {
    guard("bind", SOCKET_ERROR, || {
        // SAFETY: the export's contract.
        let Some((mut copy, len)) = (unsafe { sockaddr(name, len) }) else {
            return fail(WSAEFAULT);
        };
        match reach(&copy[..len]) {
            Some(Reach::Loopback) => host_address_call("bind", socket, &copy[..len]),
            Some(Reach::Unspecified) => {
                to_loopback(&mut copy);
                host_address_call("bind", socket, &copy[..len])
            }
            Some(Reach::Network) => {
                REFUSED_BIND.hit();
                fail(WSAEADDRNOTAVAIL)
            }
            None => fail(WSAEAFNOSUPPORT),
        }
    })
}

/// `connect(socket, name, len)`.
///
/// # Safety
///
/// `name` is null or readable for `len` bytes.
pub(crate) unsafe extern "system" fn connect(socket: usize, name: *const u8, len: i32) -> i32 {
    guard("connect", SOCKET_ERROR, || {
        // SAFETY: the export's contract.
        let Some((copy, len)) = (unsafe { sockaddr(name, len) }) else {
            return fail(WSAEFAULT);
        };
        match reach(&copy[..len]) {
            Some(Reach::Loopback) => host_address_call("connect", socket, &copy[..len]),
            Some(_) => {
                REFUSED_CONNECT.hit();
                fail(WSAENETUNREACH)
            }
            None => fail(WSAEAFNOSUPPORT),
        }
    })
}

type SendTo = unsafe extern "system" fn(usize, *const u8, i32, i32, *const u8, i32) -> i32;

/// `sendto(socket, buffer, len, flags, to, to_len)`.
///
/// # Safety
///
/// `buffer` is readable for `len` bytes; `to` null or readable for
/// `to_len` bytes.
pub(crate) unsafe extern "system" fn sendto(
    socket: usize,
    buffer: *const u8,
    len: i32,
    flags: i32,
    to: *const u8,
    to_len: i32,
) -> i32 {
    guard("sendto", SOCKET_ERROR, || {
        if !to.is_null() {
            // SAFETY: the export's contract.
            let target = unsafe { sockaddr(to, to_len) };
            if target.is_none_or(|(copy, len)| reach(&copy[..len]) != Some(Reach::Loopback)) {
                REFUSED_CONNECT.hit();
                return fail(WSAENETUNREACH);
            }
        }
        // SAFETY: `sendto` has this signature.
        let Some(host_sendto) = (unsafe { host::function::<SendTo>("ws2_32.dll", "sendto") })
        else {
            return fail(WSAENETUNREACH);
        };
        // SAFETY: the title's arguments; the destination, if any, is
        // loopback (a connected socket's peer was vetted by `connect`).
        unsafe { host_sendto(socket, buffer, len, flags, to, to_len) }
    })
}

/// `gethostname(name, len)`: `localhost`.
///
/// # Safety
///
/// `name` is null or writable for `len` bytes.
pub(crate) unsafe extern "system" fn gethostname(name: *mut u8, len: i32) -> i32 {
    guard("gethostname", SOCKET_ERROR, || {
        let room = usize::try_from(len).unwrap_or(0);
        if name.is_null() || room < HOST_NAME.len() {
            return fail(WSAEFAULT);
        }
        // SAFETY: the export's contract; the name fits.
        unsafe { std::ptr::copy_nonoverlapping(HOST_NAME.as_ptr(), name, HOST_NAME.len()) };
        0
    })
}

/// What a lookup of a host name may ask the host to convert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<'a> {
    /// No name: the host's own passive or loopback addresses.
    None,
    /// A numeric address, or `localhost` as one; NUL-terminated.
    Numeric(&'a [u8]),
    /// A name only a resolver knows.
    Refused,
}

/// What the name `node` (without its terminator) may be looked up as;
/// `ipv6` picks `::1` for `localhost`.
#[must_use]
pub fn lookup(node: Option<&[u8]>, ipv6: bool) -> Lookup<'static> {
    let Some(node) = node else {
        return Lookup::None;
    };
    let name = std::str::from_utf8(node).unwrap_or("");
    let bare = name.trim_end_matches('.');
    if bare.eq_ignore_ascii_case("localhost") {
        return Lookup::Numeric(if ipv6 { b"::1\0" } else { b"127.0.0.1\0" });
    }
    if name.parse::<std::net::IpAddr>().is_ok() {
        // The title's own terminated string is passed on.
        return Lookup::Numeric(&[]);
    }
    Lookup::Refused
}

/// `ADDRINFOA`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct AddrInfo {
    flags: i32,
    family: i32,
    socktype: i32,
    protocol: i32,
    addrlen: usize,
    canonname: *mut u8,
    addr: *mut c_void,
    next: *mut AddrInfo,
}

type GetAddrInfo =
    unsafe extern "system" fn(*const u8, *const u8, *const AddrInfo, *mut *mut AddrInfo) -> i32;

/// `getaddrinfo(node, service, hints, result)`.
///
/// # Safety
///
/// `node` and `service` are null or NUL-terminated; `hints` null or
/// readable; `result` writable.
pub(crate) unsafe extern "system" fn getaddrinfo(
    node: *const u8,
    service: *const u8,
    hints: *const c_void,
    result: *mut *mut c_void,
) -> i32 {
    // The error code doubles as the failure value.
    let not_found = i32::try_from(WSAHOST_NOT_FOUND).unwrap_or(SOCKET_ERROR);
    guard("getaddrinfo", not_found, || {
        // SAFETY: the export's contract.
        let mut asked =
            unsafe { crate::com::read_in(hints.cast::<AddrInfo>()) }.unwrap_or(AddrInfo {
                flags: 0,
                family: 0,
                socktype: 0,
                protocol: 0,
                addrlen: 0,
                canonname: std::ptr::null_mut(),
                addr: std::ptr::null_mut(),
                next: std::ptr::null_mut(),
            });
        // SAFETY: the export's contract.
        let node_text = unsafe { TitleStr::narrow(node) };
        let name = node_text.read().ok().flatten();
        let node = match lookup(name, asked.family == i32::from(AF_INET6)) {
            Lookup::Refused => {
                REFUSED_LOOKUP.hit();
                // SAFETY: the export's contract.
                unsafe { crate::com::write_out(result, std::ptr::null_mut()) };
                set_last_error(WSAHOST_NOT_FOUND);
                return not_found;
            }
            Lookup::None => std::ptr::null(),
            Lookup::Numeric([]) => node,
            Lookup::Numeric(literal) => literal.as_ptr(),
        };
        asked.flags |= AI_NUMERICHOST;
        // SAFETY: `getaddrinfo` has this signature.
        let Some(host) = (unsafe { host::function::<GetAddrInfo>("ws2_32.dll", "getaddrinfo") })
        else {
            return not_found;
        };
        // SAFETY: a numeric or null node the host converts without a
        // resolver, the title's service and result, our hints.
        unsafe { host(node, service, &raw const asked, result.cast()) }
    })
}

type GetHostByName = unsafe extern "system" fn(*const u8) -> *mut c_void;

/// `gethostbyname(name)`.
///
/// # Safety
///
/// `name` is null or NUL-terminated.
pub(crate) unsafe extern "system" fn gethostbyname(name: *const u8) -> *mut c_void {
    guard("gethostbyname", std::ptr::null_mut(), || {
        // SAFETY: the export's contract.
        let name_text = unsafe { TitleStr::narrow(name) };
        let text = name_text.read().ok().flatten();
        // `gethostbyname` converts IPv4 literals only; others it resolves.
        let ipv6 = text
            .and_then(|t| std::str::from_utf8(t).ok())
            .is_some_and(|t| t.parse::<Ipv6Addr>().is_ok());
        let found = if ipv6 {
            Lookup::Refused
        } else {
            lookup(text, false)
        };
        let numeric = match found {
            Lookup::Numeric([]) => name,
            Lookup::Numeric(literal) => literal.as_ptr(),
            Lookup::None | Lookup::Refused => {
                REFUSED_LOOKUP.hit();
                set_last_error(WSAHOST_NOT_FOUND);
                return std::ptr::null_mut();
            }
        };
        // SAFETY: `gethostbyname` has this signature.
        let Some(host) =
            (unsafe { host::function::<GetHostByName>("ws2_32.dll", "gethostbyname") })
        else {
            return std::ptr::null_mut();
        };
        // SAFETY: a numeric address, converted with no resolver.
        unsafe { host(numeric) }
    })
}

#[cfg(test)]
#[path = "winsock_tests.rs"]
mod tests;
