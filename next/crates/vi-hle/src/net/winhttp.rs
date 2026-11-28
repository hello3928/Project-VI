//! `WinHTTP`, offline: sessions open, connections never.
//!
//! `WinHttpOpen` makes a session of ours (a title handle in a table of
//! [`MAX_SESSIONS`]); options, timeouts and a status callback set on it
//! are kept or accepted. `WinHttpConnect` fails with
//! `ERROR_WINHTTP_CANNOT_CONNECT` for every server, as the console's does
//! with no network, so no connection or request handle ever exists: every
//! call that takes one fails with `ERROR_WINHTTP_INCORRECT_HANDLE_TYPE`
//! for a session and `ERROR_INVALID_HANDLE` for anything else.
//! `WinHttpCloseHandle` closes a session, after its callback's
//! handle-closing notification if it asked for one. `WinHttpCrackUrl`
//! parses a string and never touches the network; it is the host's.

use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use vi_core::RateLimited;
use windows_sys::Win32::Foundation::{ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER};
use windows_sys::core::BOOL;

use crate::boundary::{FALSE, TRUE, fail, guard};
use crate::handles::{HandleError, TitleHandle};
use crate::net::Network;
use crate::runtime::runtime;

/// The most sessions open at once.
pub const MAX_SESSIONS: usize = 64;
/// No connection to the server could be made.
pub const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;
/// The handle is of the wrong type for the call.
pub const ERROR_WINHTTP_INCORRECT_HANDLE_TYPE: u32 = 12018;
/// `WINHTTP_OPTION_CONTEXT_VALUE`.
const OPTION_CONTEXT_VALUE: u32 = 45;
/// `WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING`.
pub const STATUS_HANDLE_CLOSING: u32 = 0x800;
/// `WINHTTP_INVALID_STATUS_CALLBACK`.
const INVALID_STATUS_CALLBACK: usize = usize::MAX;

static REFUSED_CONNECT: RateLimited = RateLimited::new("offline: a WinHTTP connect was refused");

/// `WINHTTP_STATUS_CALLBACK`.
pub(crate) type StatusCallback =
    unsafe extern "system" fn(*mut c_void, usize, u32, *mut c_void, u32);

/// A session's settings.
#[derive(Debug, Default)]
struct Settings {
    callback: Option<StatusCallback>,
    notifications: u32,
    context: usize,
}

/// A `WinHTTP` session.
#[derive(Debug, Default)]
pub(crate) struct Session {
    settings: Mutex<Settings>,
}

impl Network {
    fn session(&self, handle: *mut c_void) -> Result<std::sync::Arc<Session>, u32> {
        let handle = TitleHandle::from_raw(handle as usize).ok_or(ERROR_INVALID_HANDLE)?;
        self.http.get(handle).map_err(|_| ERROR_INVALID_HANDLE)
    }

    /// `WinHttpOpen`: a new session's handle.
    pub(crate) fn open_session(&self) -> Result<*mut c_void, HandleError> {
        self.http
            .insert(Session::default())
            .map(|h| h.raw() as *mut c_void)
    }

    /// `WinHttpCloseHandle`: the session's closing callback, if it asked
    /// for one, to call after it is closed.
    pub(crate) fn close(
        &self,
        handle: *mut c_void,
    ) -> Result<Option<(StatusCallback, usize)>, u32> {
        let title = TitleHandle::from_raw(handle as usize).ok_or(ERROR_INVALID_HANDLE)?;
        let session = self.http.close(title).map_err(|_| ERROR_INVALID_HANDLE)?;
        let settings = session
            .settings
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(settings
            .callback
            .filter(|_| settings.notifications & STATUS_HANDLE_CLOSING != 0)
            .map(|callback| (callback, settings.context)))
    }

    /// `WinHttpSetStatusCallback`: the callback it replaces.
    pub(crate) fn set_callback(
        &self,
        handle: *mut c_void,
        callback: Option<StatusCallback>,
        notifications: u32,
    ) -> Result<Option<StatusCallback>, u32> {
        let session = self.session(handle)?;
        let mut settings = session
            .settings
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        settings.notifications = notifications;
        Ok(std::mem::replace(&mut settings.callback, callback))
    }

    /// `WinHttpSetOption` on a session: the context value is kept, every
    /// other option accepted.
    pub(crate) fn set_option(
        &self,
        handle: *mut c_void,
        option: u32,
        value: Option<usize>,
    ) -> Result<(), u32> {
        let session = self.session(handle)?;
        if option == OPTION_CONTEXT_VALUE {
            let value = value.ok_or(ERROR_INVALID_PARAMETER)?;
            session
                .settings
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .context = value;
        }
        Ok(())
    }

    /// The error a call that takes a connection or request gets for
    /// `handle`.
    pub(crate) fn not_a_request(&self, handle: *mut c_void) -> u32 {
        match self.session(handle) {
            Ok(_) => ERROR_WINHTTP_INCORRECT_HANDLE_TYPE,
            Err(error) => error,
        }
    }
}

/// `WinHttpOpen(agent, access, proxy, bypass, flags)`.
pub(crate) extern "system" fn win_http_open(
    _agent: *const u16,
    _access: u32,
    _proxy: *const u16,
    _bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    guard("WinHttpOpen", std::ptr::null_mut(), || {
        match runtime().net().open_session() {
            Ok(handle) => handle,
            Err(_) => fail(
                windows_sys::Win32::Foundation::ERROR_NOT_ENOUGH_MEMORY,
                std::ptr::null_mut(),
            ),
        }
    })
}

/// `WinHttpCloseHandle(handle)`.
pub(crate) extern "system" fn win_http_close_handle(handle: *mut c_void) -> BOOL {
    guard("WinHttpCloseHandle", FALSE, || {
        match runtime().net().close(handle) {
            Ok(closing) => {
                if let Some((callback, context)) = closing {
                    let mut closed = handle;
                    let len = u32::try_from(size_of::<*mut c_void>()).unwrap_or(8);
                    // SAFETY: the title's callback, called as WinHTTP calls it
                    // when a handle closes.
                    unsafe {
                        callback(
                            handle,
                            context,
                            STATUS_HANDLE_CLOSING,
                            (&raw mut closed).cast(),
                            len,
                        );
                    }
                }
                TRUE
            }
            Err(error) => fail(error, FALSE),
        }
    })
}

/// `WinHttpConnect(session, server, port, reserved)`: never connects.
pub(crate) extern "system" fn win_http_connect(
    session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _reserved: u32,
) -> *mut c_void {
    guard("WinHttpConnect", std::ptr::null_mut(), || {
        let net = runtime().net();
        if let Err(error) = net.session(session) {
            return fail(error, std::ptr::null_mut());
        }
        REFUSED_CONNECT.hit();
        fail(ERROR_WINHTTP_CANNOT_CONNECT, std::ptr::null_mut())
    })
}

/// `WinHttpSetStatusCallback(handle, callback, notifications, reserved)`.
pub(crate) extern "system" fn win_http_set_status_callback(
    handle: *mut c_void,
    callback: Option<StatusCallback>,
    notifications: u32,
    _reserved: usize,
) -> usize {
    guard(
        "WinHttpSetStatusCallback",
        INVALID_STATUS_CALLBACK,
        || match runtime()
            .net()
            .set_callback(handle, callback, notifications)
        {
            Ok(previous) => previous.map_or(0, |f| f as usize),
            Err(error) => fail(error, INVALID_STATUS_CALLBACK),
        },
    )
}

/// `WinHttpSetOption(handle, option, buffer, len)`.
///
/// # Safety
///
/// `buffer` is null or readable for `len` bytes.
pub(crate) unsafe extern "system" fn win_http_set_option(
    handle: *mut c_void,
    option: u32,
    buffer: *const c_void,
    len: u32,
) -> BOOL {
    guard("WinHttpSetOption", FALSE, || {
        let value = (len as usize >= size_of::<usize>())
            // SAFETY: the export's contract: `len` bytes are readable.
            .then(|| unsafe { crate::com::read_in(buffer.cast::<usize>()) })
            .flatten();
        match runtime().net().set_option(handle, option, value) {
            Ok(()) => TRUE,
            Err(error) => fail(error, FALSE),
        }
    })
}

/// `WinHttpSetTimeouts(handle, resolve, connect, send, receive)`.
pub(crate) extern "system" fn win_http_set_timeouts(
    handle: *mut c_void,
    resolve: i32,
    connect: i32,
    send: i32,
    receive: i32,
) -> BOOL {
    guard("WinHttpSetTimeouts", FALSE, || {
        if let Err(error) = runtime().net().session(handle) {
            return fail(error, FALSE);
        }
        if [resolve, connect, send, receive].iter().any(|&t| t < -1) {
            return fail(ERROR_INVALID_PARAMETER, FALSE);
        }
        TRUE
    })
}

/// A call that takes a connection or a request: none exists.
fn no_request(name: &'static str, handle: *mut c_void) -> BOOL {
    guard(name, FALSE, || {
        fail(runtime().net().not_a_request(handle), FALSE)
    })
}

/// `WinHttpQueryOption(handle, option, buffer, len)`: sessions have no
/// options to read here.
pub(crate) extern "system" fn win_http_query_option(
    handle: *mut c_void,
    _option: u32,
    _buffer: *mut c_void,
    _len: *mut u32,
) -> BOOL {
    no_request("WinHttpQueryOption", handle)
}

/// `WinHttpOpenRequest(connect, ...)`.
pub(crate) extern "system" fn win_http_open_request(
    connect: *mut c_void,
    _verb: *const u16,
    _object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept: *const *const u16,
    _flags: u32,
) -> *mut c_void {
    guard("WinHttpOpenRequest", std::ptr::null_mut(), || {
        fail(runtime().net().not_a_request(connect), std::ptr::null_mut())
    })
}

/// `WinHttpAddRequestHeaders(request, ...)`.
pub(crate) extern "system" fn win_http_add_request_headers(
    request: *mut c_void,
    _headers: *const u16,
    _len: u32,
    _modifiers: u32,
) -> BOOL {
    no_request("WinHttpAddRequestHeaders", request)
}

/// `WinHttpSendRequest(request, ...)`.
pub(crate) extern "system" fn win_http_send_request(
    request: *mut c_void,
    _headers: *const u16,
    _headers_len: u32,
    _optional: *mut c_void,
    _optional_len: u32,
    _total: u32,
    _context: usize,
) -> BOOL {
    no_request("WinHttpSendRequest", request)
}

/// `WinHttpReceiveResponse(request, reserved)`.
pub(crate) extern "system" fn win_http_receive_response(
    request: *mut c_void,
    _reserved: *mut c_void,
) -> BOOL {
    no_request("WinHttpReceiveResponse", request)
}

/// `WinHttpQueryDataAvailable(request, available)`.
pub(crate) extern "system" fn win_http_query_data_available(
    request: *mut c_void,
    _available: *mut u32,
) -> BOOL {
    no_request("WinHttpQueryDataAvailable", request)
}

/// `WinHttpReadData(request, buffer, len, read)`.
pub(crate) extern "system" fn win_http_read_data(
    request: *mut c_void,
    _buffer: *mut c_void,
    _len: u32,
    _read: *mut u32,
) -> BOOL {
    no_request("WinHttpReadData", request)
}

/// `WinHttpWriteData(request, buffer, len, written)`.
pub(crate) extern "system" fn win_http_write_data(
    request: *mut c_void,
    _buffer: *const c_void,
    _len: u32,
    _written: *mut u32,
) -> BOOL {
    no_request("WinHttpWriteData", request)
}

/// `WinHttpQueryHeaders(request, level, name, buffer, len, index)`.
pub(crate) extern "system" fn win_http_query_headers(
    request: *mut c_void,
    _level: u32,
    _name: *const u16,
    _buffer: *mut c_void,
    _len: *mut u32,
    _index: *mut u32,
) -> BOOL {
    no_request("WinHttpQueryHeaders", request)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::boundary::last_error;

    static CLOSED: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn on_status(
        _handle: *mut c_void,
        context: usize,
        status: u32,
        _info: *mut c_void,
        _len: u32,
    ) {
        if status == STATUS_HANDLE_CLOSING {
            CLOSED.store(context, Ordering::SeqCst);
        }
    }

    #[test]
    fn a_session_opens_but_never_connects() {
        let before = runtime().net().sessions();
        let session = win_http_open(std::ptr::null(), 1, std::ptr::null(), std::ptr::null(), 0);
        assert!(!session.is_null());
        assert_eq!(win_http_set_timeouts(session, 0, 1000, 1000, 1000), TRUE);
        assert_eq!(win_http_set_timeouts(session, -2, 0, 0, 0), FALSE);
        let server: Vec<u16> = "example.com\0".encode_utf16().collect();
        assert!(win_http_connect(session, server.as_ptr(), 443, 0).is_null());
        assert_eq!(last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
        assert!(
            win_http_open_request(
                session,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0
            )
            .is_null()
        );
        assert_eq!(last_error(), ERROR_WINHTTP_INCORRECT_HANDLE_TYPE);
        assert_eq!(
            win_http_send_request(
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                0,
                0
            ),
            FALSE
        );
        assert_eq!(last_error(), ERROR_INVALID_HANDLE);
        assert_eq!(win_http_close_handle(session), TRUE);
        assert_eq!(win_http_close_handle(session), FALSE);
        assert!(runtime().net().sessions() <= before);
    }

    #[test]
    fn closing_a_session_tells_its_callback() {
        let session = win_http_open(std::ptr::null(), 1, std::ptr::null(), std::ptr::null(), 0);
        let previous =
            win_http_set_status_callback(session, Some(on_status), STATUS_HANDLE_CLOSING, 0);
        assert_eq!(previous, 0);
        let context = 0x5eed_usize;
        // SAFETY: a local of pointer size.
        let set = unsafe {
            win_http_set_option(
                session,
                OPTION_CONTEXT_VALUE,
                (&raw const context).cast(),
                8,
            )
        };
        assert_eq!(set, TRUE);
        assert_eq!(win_http_close_handle(session), TRUE);
        assert_eq!(CLOSED.load(Ordering::SeqCst), 0x5eed);
        let stale = win_http_set_status_callback(session, None, 0, 0);
        assert_eq!(stale, INVALID_STATUS_CALLBACK);
    }
}
