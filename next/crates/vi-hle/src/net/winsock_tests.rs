use super::*;
use crate::boundary::last_error;
use crate::registry::{Symbol, TABLE};

fn v4(ip: [u8; 4], port: u16) -> [u8; 16] {
    let mut address = [0; 16];
    address[..2].copy_from_slice(&AF_INET.to_le_bytes());
    address[2..4].copy_from_slice(&port.to_be_bytes());
    address[4..8].copy_from_slice(&ip);
    address
}

fn v6(ip: Ipv6Addr) -> [u8; 28] {
    let mut address = [0; 28];
    address[..2].copy_from_slice(&AF_INET6.to_le_bytes());
    address[8..24].copy_from_slice(&ip.octets());
    address
}

type Socket = unsafe extern "system" fn(i32, i32, i32) -> usize;
type Close = unsafe extern "system" fn(usize) -> i32;
type Startup = unsafe extern "system" fn(u16, *mut u8) -> i32;
type GetSockName = unsafe extern "system" fn(usize, *mut u8, *mut i32) -> i32;

/// A host UDP socket, closed when dropped.
struct Udp(usize);

impl Udp {
    fn new() -> Self {
        let mut data = [0_u8; 512];
        // SAFETY: the host's functions with their signatures.
        let startup = unsafe { host::function::<Startup>("ws2_32.dll", "WSAStartup") }.unwrap();
        // SAFETY: version 2.2 and room for WSADATA.
        assert_eq!(unsafe { startup(0x0202, data.as_mut_ptr()) }, 0);
        // SAFETY: as above.
        let socket = unsafe { host::function::<Socket>("ws2_32.dll", "socket") }.unwrap();
        // SAFETY: AF_INET, SOCK_DGRAM, UDP.
        let raw = unsafe { socket(2, 2, 17) };
        assert_ne!(raw, usize::MAX);
        Self(raw)
    }

    fn name(&self) -> [u8; 16] {
        // SAFETY: as above.
        let get = unsafe { host::function::<GetSockName>("ws2_32.dll", "getsockname") }.unwrap();
        let mut name = [0_u8; 16];
        let mut len = 16;
        // SAFETY: our socket and locals.
        assert_eq!(unsafe { get(self.0, name.as_mut_ptr(), &raw mut len) }, 0);
        name
    }
}

impl Drop for Udp {
    fn drop(&mut self) {
        // SAFETY: as above.
        let close = unsafe { host::function::<Close>("ws2_32.dll", "closesocket") }.unwrap();
        // SAFETY: our socket, closed once.
        unsafe { close(self.0) };
    }
}

#[test]
fn addresses_are_loopback_all_interfaces_or_the_network() {
    assert_eq!(reach(&v4([127, 0, 0, 1], 80)), Some(Reach::Loopback));
    assert_eq!(reach(&v4([127, 9, 9, 9], 80)), Some(Reach::Loopback));
    assert_eq!(reach(&v4([0, 0, 0, 0], 80)), Some(Reach::Unspecified));
    assert_eq!(reach(&v4([10, 0, 0, 1], 80)), Some(Reach::Network));
    assert_eq!(reach(&v4([255, 255, 255, 255], 80)), Some(Reach::Network));
    assert_eq!(reach(&v6(Ipv6Addr::LOCALHOST)), Some(Reach::Loopback));
    assert_eq!(
        reach(&v6(Ipv4Addr::LOCALHOST.to_ipv6_mapped())),
        Some(Reach::Loopback)
    );
    assert_eq!(reach(&v6(Ipv6Addr::UNSPECIFIED)), Some(Reach::Unspecified));
    assert_eq!(reach(&[1, 0, 0, 0]), None);
    assert_eq!(reach(&v4([127, 0, 0, 1], 0)[..6]), None);
}

#[test]
fn a_bind_to_all_interfaces_lands_on_loopback() {
    let socket = Udp::new();
    let any = v4([0, 0, 0, 0], 0);
    // SAFETY: a host socket and our address.
    assert_eq!(unsafe { bind(socket.0, any.as_ptr(), 16) }, 0);
    assert_eq!(&socket.name()[4..8], &[127, 0, 0, 1]);
    let other = Udp::new();
    let lan = v4([192, 168, 1, 2], 0);
    // SAFETY: as above.
    assert_eq!(unsafe { bind(other.0, lan.as_ptr(), 16) }, SOCKET_ERROR);
    assert_eq!(last_error(), WSAEADDRNOTAVAIL);
}

#[test]
fn connects_and_sends_past_loopback_are_unreachable() {
    let socket = Udp::new();
    let remote = v4([8, 8, 8, 8], 53);
    // SAFETY: a host socket and our address.
    let got = unsafe { connect(socket.0, remote.as_ptr(), 16) };
    assert_eq!(got, SOCKET_ERROR);
    assert_eq!(last_error(), WSAENETUNREACH);
    let payload = [1_u8; 4];
    // SAFETY: as above.
    let sent = unsafe { sendto(socket.0, payload.as_ptr(), 4, 0, remote.as_ptr(), 16) };
    assert_eq!((sent, last_error()), (SOCKET_ERROR, WSAENETUNREACH));
    let receiver = Udp::new();
    let any = v4([0, 0, 0, 0], 0);
    // SAFETY: as above.
    assert_eq!(unsafe { bind(receiver.0, any.as_ptr(), 16) }, 0);
    let to = receiver.name();
    // SAFETY: as above, to our own loopback socket.
    let got = unsafe { sendto(socket.0, payload.as_ptr(), 4, 0, to.as_ptr(), 16) };
    assert_eq!(got, 4);
    // SAFETY: as above.
    assert_eq!(unsafe { connect(socket.0, to.as_ptr(), 16) }, 0);
}

#[test]
fn only_localhost_and_numbers_are_looked_up() {
    assert_eq!(
        lookup(Some(b"LocalHost"), false),
        Lookup::Numeric(b"127.0.0.1\0")
    );
    assert_eq!(lookup(Some(b"localhost."), true), Lookup::Numeric(b"::1\0"));
    assert_eq!(lookup(Some(b"10.1.2.3"), false), Lookup::Numeric(&[]));
    assert_eq!(lookup(Some(b"example.com"), false), Lookup::Refused);
    assert_eq!(lookup(None, false), Lookup::None);
}

#[test]
fn getaddrinfo_converts_without_a_resolver_and_refuses_names() {
    type Free = unsafe extern "system" fn(*mut c_void);
    let _winsock = Udp::new();
    let mut result = std::ptr::null_mut();
    // SAFETY: NUL-terminated strings and a local.
    let found = unsafe {
        getaddrinfo(
            c"localhost".as_ptr().cast(),
            c"80".as_ptr().cast(),
            std::ptr::null(),
            &raw mut result,
        )
    };
    assert_eq!(found, 0);
    assert!(!result.is_null());
    // SAFETY: a result of the host's getaddrinfo.
    let info = unsafe { &*result.cast::<AddrInfo>() };
    // SAFETY: its address.
    let address = unsafe { std::slice::from_raw_parts(info.addr.cast::<u8>(), info.addrlen) };
    assert_eq!(reach(address), Some(Reach::Loopback));
    // SAFETY: as above.
    let free = unsafe { host::function::<Free>("ws2_32.dll", "freeaddrinfo") }.unwrap();
    // SAFETY: freed once.
    unsafe { free(result) };
    result = std::ptr::dangling_mut();
    // SAFETY: as above.
    let refused = unsafe {
        getaddrinfo(
            c"example.com".as_ptr().cast(),
            std::ptr::null(),
            std::ptr::null(),
            &raw mut result,
        )
    };
    assert_eq!(refused, 11001);
    assert!(result.is_null());
    // SAFETY: as above.
    assert!(unsafe { gethostbyname(c"example.com".as_ptr().cast()) }.is_null());
    // SAFETY: as above.
    assert!(unsafe { gethostbyname(c"::1".as_ptr().cast()) }.is_null());
    // SAFETY: as above.
    assert!(!unsafe { gethostbyname(c"localhost".as_ptr().cast()) }.is_null());
}

#[test]
fn gethostname_is_localhost() {
    let mut name = [0xff_u8; 16];
    // SAFETY: a local of 16 bytes.
    assert_eq!(unsafe { gethostname(name.as_mut_ptr(), 16) }, 0);
    assert_eq!(&name[..10], b"localhost\0");
    // SAFETY: too small: refused before any write.
    assert_eq!(unsafe { gethostname(name.as_mut_ptr(), 4) }, SOCKET_ERROR);
}

#[test]
fn every_ordinal_is_the_host_s_export_of_its_name() {
    for &(ordinal, name) in ORDINALS {
        let by_ordinal = host::proc_address("ws2_32.dll", Symbol::Ordinal(ordinal));
        let by_name = host::proc_address("ws2_32.dll", Symbol::Name(name));
        assert!(by_ordinal.is_some(), "{name}");
        assert_eq!(by_ordinal, by_name, "ordinal {ordinal} is {name}");
        assert!(
            TABLE
                .lookup("ws2_32.dll", Symbol::Ordinal(ordinal))
                .is_some(),
            "{name} in the table"
        );
    }
}
