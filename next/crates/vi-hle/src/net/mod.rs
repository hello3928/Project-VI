//! The network, offline: `ws2_32.dll` and `winhttp.dll` as a console
//! without a network cable sees them.
//!
//! **The console's contract.** Winsock and `WinHTTP` as on Windows. On a
//! console that is offline, the stack works on the console itself:
//! sockets are made, bound and connected over loopback; everything that
//! would leave the console fails as an unplugged one fails (connects and
//! sends elsewhere with `WSAENETUNREACH`, name lookups with
//! `WSAHOST_NOT_FOUND`).
//!
//! **What we do.** Nothing of ours or the host's reaches past the
//! machine's loopback ([`winsock`]): sockets are the host's, but a bind to
//! all interfaces is narrowed to loopback and any other address is
//! refused, connects and datagram sends go to loopback only, and lookups
//! resolve `localhost` and numeric addresses without asking a resolver.
//! Winsock functions that only act on such sockets or convert values are
//! the host's own. `WinHTTP` never reaches the host ([`winhttp`]): sessions
//! are ours, and a connect fails with `ERROR_WINHTTP_CANNOT_CONNECT`, so
//! no request exists and every request call fails. Every refusal is
//! counted and logged rate-limited, without the payload.
//!
//! **What is unknown.** A title that looks the host's Winsock up with
//! `GetProcAddress` reaches it directly; Grand Theft Auto VI imports what
//! it uses. Whether an offline console's `gethostname` returns a name of
//! its own is not known; ours returns `localhost`.

pub mod winhttp;
pub mod winsock;

use crate::handles::HandleTable;

/// The offline network's state.
#[derive(Debug)]
pub struct Network {
    pub(crate) http: HandleTable<winhttp::Session>,
}

impl Network {
    /// No `WinHTTP` sessions.
    #[must_use]
    pub fn new() -> Self {
        Self {
            http: HandleTable::with_capacity(winhttp::MAX_SESSIONS),
        }
    }

    /// `WinHTTP` sessions open now.
    #[must_use]
    pub fn sessions(&self) -> usize {
        self.http.open_count()
    }
}

impl Default for Network {
    fn default() -> Self {
        Self::new()
    }
}
