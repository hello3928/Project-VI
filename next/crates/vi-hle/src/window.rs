//! The title's window, as the player sees it: a stand-in that always
//! answers.
//!
//! **The console's contract.** A title has one window for the whole
//! screen. It registers a class, creates the window, shows it and reads
//! its messages (`PeekMessage`) on one of its own threads whenever that
//! thread gets round to it, which in a slow frame or a load is seconds
//! apart. It reads its input from `GameInput`, not from window messages,
//! and is never told to close: the system suspends and ends it.
//!
//! **What we do.** On a PC a window whose thread does not read its
//! messages for five seconds shows the busy cursor and, clicked, becomes a
//! "Not responding" ghost. So the title's top-level window is created as a
//! message-only window (never shown), and a stand-in window with the
//! title's text, styles and size (fitted to the screen's work area) is
//! shown in its place, owned by a thread of ours that does nothing but read
//! its messages. Showing the title's window shows the stand-in, without
//! waiting for its thread, and brings it to the foreground, so the
//! keyboard (which [`crate::input`] reads as a pad while our process has
//! the foreground) is the title's. The swap chain presents into the
//! stand-in ([`presentation_window`]).
//!
//! The title's window keeps its own procedure behind ours, which takes two
//! things from it: the window menu from the keyboard (Alt or F10 runs a
//! modal menu loop on the title's thread, which stops the title until a
//! key ends it; the console has no window menu) and a user's close. Closing
//! the stand-in or the title's window (the close button, Alt+F4) ends the
//! title as its process ending would ([`crate::process::exit`]'s signal).
//! When the title destroys its window, the stand-in goes with it.
//!
//! **What is unknown.** Child windows a title makes are created as asked,
//! inside the message-only window; titles seen make none.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use vi_core::RateLimited;
use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;
use windows_sys::core::{BOOL, PCWSTR, w};

#[cfg(test)]
use crate::boundary::TitleStr;
use crate::boundary::{FALSE, guard};

/// The property holding the title procedure behind ours.
const TITLE_PROC: PCWSTR = w!("vi.title-proc");
/// The property holding a title window's stand-in.
const STAND_IN: PCWSTR = w!("vi.stand-in");
/// The stand-in's window class.
const CLASS: PCWSTR = w!("ProjectVI.Title");
/// Destroys a stand-in (posted when its title window goes).
const DESTROY_STAND_IN: u32 = wm::WM_APP + 0x7649;
/// Brings a stand-in to the foreground (posted when it is shown).
const FOCUS_STAND_IN: u32 = wm::WM_APP + 0x764A;
/// The longest window text copied to the stand-in, in units.
const MAX_TEXT: usize = 512;
/// How long a stand-in's thread has to make its window.
const STAND_IN_WAIT: Duration = Duration::from_secs(5);
/// How long the title waits for the stand-in to take a new text, in ms.
const TEXT_WAIT_MS: u32 = 1000;
/// The exit code of a title the player closes.
pub const CLOSED_EXIT_CODE: u32 = 0;

/// Stand-ins alive.
static STAND_INS: AtomicUsize = AtomicUsize::new(0);
/// The stand-in shown last, for presenting.
static PRESENTED: AtomicUsize = AtomicUsize::new(0);
/// A stand-in could not be made.
static NO_STAND_IN: RateLimited =
    RateLimited::new("no stand-in window: the title's own window is shown");

/// Stand-in windows alive.
#[must_use]
pub fn stand_ins() -> usize {
    STAND_INS.load(Ordering::Relaxed)
}

/// The window the title's frames are presented into: the stand-in shown
/// last, if any.
#[must_use]
pub fn presentation_window() -> Option<HWND> {
    let window = PRESENTED.load(Ordering::Acquire);
    (window != 0).then_some(window as HWND)
}

/// The window frames for the title's window `title` go to: its stand-in,
/// or `title` itself if it has none.
#[must_use]
pub fn stand_in_for(title: HWND) -> HWND {
    let window = stand_in_of(title);
    if window.is_null() { title } else { window }
}

/// The stand-in of `title`, or null.
fn stand_in_of(title: HWND) -> HWND {
    if title.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: a plain query; a window without the property gives null.
    unsafe { wm::GetPropW(title, STAND_IN) }
}

/// `width` x `height` scaled down to fit a work area of `area_width` x
/// `area_height`, keeping proportions; unchanged if it fits, or is
/// `CW_USEDEFAULT` or not positive.
#[must_use]
pub fn fit(width: i32, height: i32, area_width: i32, area_height: i32) -> (i32, i32) {
    if width <= 0 || height <= 0 || area_width <= 0 || area_height <= 0 {
        return (width, height);
    }
    if width <= area_width && height <= area_height {
        return (width, height);
    }
    let (w, h) = (i64::from(width), i64::from(height));
    let (aw, ah) = (i64::from(area_width), i64::from(area_height));
    // Scale by the tighter of the two ratios, in integers.
    let (fitted_w, fitted_h) = if aw * h <= ah * w {
        (aw, h * aw / w)
    } else {
        (w * ah / h, ah)
    };
    (
        i32::try_from(fitted_w).unwrap_or(area_width),
        i32::try_from(fitted_h).unwrap_or(area_height),
    )
}

/// Where a stand-in goes: the title's rectangle, fitted and centred in the
/// primary work area when it does not fit.
fn placement(x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let (area_width, area_height) = (area.right - area.left, area.bottom - area.top);
    let fitted = fit(width, height, area_width, area_height);
    if known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, "title window fitted to the screen");
    let (w, h) = fitted;
    (
        area.left + (area_width - w) / 2,
        area.top + (area_height - h) / 2,
        w,
        h,
    )
}

/// What a stand-in is made of.
#[derive(Debug, Clone)]
struct StandInSpec {
    text: Vec<u16>,
    ex_style: u32,
    style: u32,
    rect: (i32, i32, i32, i32),
    icon: isize,
}

/// The title window's text, terminated, and its class icon.
fn title_look(title: HWND) -> (Vec<u16>, isize) {
    let mut text = vec![0_u16; MAX_TEXT];
    let room = i32::try_from(text.len()).unwrap_or(0);
    // SAFETY: a window of this thread and a buffer of `room` units.
    let len = unsafe { wm::GetWindowTextW(title, text.as_mut_ptr(), room) };
    text.truncate(usize::try_from(len).unwrap_or(0));
    text.push(0);
    // SAFETY: a plain query of the window's class.
    let icon = unsafe { wm::GetClassLongPtrW(title, wm::GCLP_HICON) };
    (text, icon.cast_signed())
}

/// Registers the stand-in class; again is harmless.
fn register_class(instance: HINSTANCE) {
    let class = wm::WNDCLASSEXW {
        cbSize: u32::try_from(size_of::<wm::WNDCLASSEXW>()).unwrap_or(0),
        lpfnWndProc: Some(stand_in_proc),
        hInstance: instance,
        // SAFETY: a system cursor.
        hCursor: unsafe { wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW) },
        lpszClassName: CLASS,
        ..Default::default()
    };
    // SAFETY: a filled class description with a static name.
    unsafe { wm::RegisterClassExW(&raw const class) };
}

/// Makes the stand-in `spec` describes, on the calling thread.
fn make_stand_in(spec: &StandInSpec) -> HWND {
    // SAFETY: no name: our own executable's module.
    let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
    register_class(instance);
    let (x, y, width, height) = spec.rect;
    // SAFETY: our class, a terminated text, the title's styles.
    let window = unsafe {
        wm::CreateWindowExW(
            spec.ex_style,
            CLASS,
            spec.text.as_ptr(),
            spec.style,
            x,
            y,
            width,
            height,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        )
    };
    if window.is_null() {
        return window;
    }
    STAND_INS.fetch_add(1, Ordering::Relaxed);
    if spec.icon != 0 {
        for kind in [wm::ICON_BIG, wm::ICON_SMALL] {
            // SAFETY: our window, on its thread; the title class's icon.
            unsafe { wm::SendMessageW(window, wm::WM_SETICON, kind as usize, spec.icon) };
        }
    }
    window
}

/// The stand-in thread's message loop, until its window is destroyed.
fn pump() {
    let mut message = wm::MSG::default();
    // The thread's main loop: it ends with WM_QUIT, which the window's
    // destruction posts.
    // SAFETY: the standard loop of this thread's window.
    while unsafe { wm::GetMessageW(&raw mut message, std::ptr::null_mut(), 0, 0) } > 0 {
        // SAFETY: as above.
        unsafe { wm::TranslateMessage(&raw const message) };
        // SAFETY: as above.
        unsafe { wm::DispatchMessageW(&raw const message) };
    }
}

/// Starts a stand-in on a thread of its own; its window, or null.
fn spawn_stand_in(spec: StandInSpec) -> HWND {
    let (sender, receiver) = mpsc::sync_channel(1);
    let spawned = std::thread::Builder::new()
        .name("vi title window".into())
        .spawn(move || {
            let window = make_stand_in(&spec);
            let made = !window.is_null();
            // The receiver waits for this; if it gave up, the window still
            // lives until the title's goes.
            let _ = sender.send(window as usize);
            if made {
                pump();
            }
        });
    if spawned.is_err() {
        return std::ptr::null_mut();
    }
    receiver.recv_timeout(STAND_IN_WAIT).unwrap_or(0) as HWND
}

/// Gives the top-level title window `title`, made with these styles and
/// rectangle, a stand-in.
fn stand_in(title: HWND, ex_style: u32, style: u32, rect: (i32, i32, i32, i32)) {
    let (text, icon) = title_look(title);
    let (x, y, width, height) = rect;
    let spec = StandInSpec {
        text,
        ex_style,
        style,
        rect: placement(x, y, width, height),
        icon,
    };
    let window = spawn_stand_in(spec);
    if window.is_null() {
        NO_STAND_IN.hit();
        return;
    }
    // SAFETY: the title's window, on the thread that made it.
    unsafe { wm::SetPropW(title, STAND_IN, window) };
    tracing::info!(title = ?title, stand_in = ?window, "title window stands in");
}

/// Puts our procedure in front of the title's.
fn hook(window: HWND) {
    // SAFETY: a window this thread just made; the title's procedure is
    // stored before ours can run.
    let title = unsafe { wm::GetWindowLongPtrW(window, wm::GWLP_WNDPROC) };
    // SAFETY: as above.
    unsafe { wm::SetPropW(window, TITLE_PROC, title as *mut c_void) };
    // SAFETY: as above; our procedure has the window procedure signature.
    unsafe { wm::SetWindowLongPtrW(window, wm::GWLP_WNDPROC, title_proc as *const () as isize) };
}

/// A system command the console never delivers: the keyboard's window
/// menu, or a user's close.
fn is_menu_or_close(message: u32, wparam: WPARAM) -> Option<bool> {
    if message != wm::WM_SYSCOMMAND {
        return None;
    }
    match u32::try_from(wparam & 0xFFF0).ok()? {
        wm::SC_KEYMENU => Some(false),
        wm::SC_CLOSE => Some(true),
        _ => None,
    }
}

/// The player closed the title's window.
fn closed() {
    if crate::runtime::runtime()
        .exit_signal()
        .request(CLOSED_EXIT_CODE)
    {
        tracing::info!("the title's window was closed: the title ends");
    }
}

/// Our procedure in front of the title window's, behind the panic guard.
unsafe extern "system" fn title_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    guard("title window procedure", 0, || {
        title_message(window, message, wparam, lparam)
    })
}

/// What [`title_proc`] does with one message.
fn title_message(window: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if let Some(close) = is_menu_or_close(message, wparam) {
        if close {
            closed();
        }
        return 0;
    }
    // SAFETY: plain queries of the window's properties.
    let (title, stand_in) = unsafe { (wm::GetPropW(window, TITLE_PROC), stand_in_of(window)) };
    if message == wm::WM_NCDESTROY {
        forget(window, stand_in);
    }
    // SAFETY: the procedure `hook` stored, which is the title's.
    let title = unsafe { std::mem::transmute::<*mut c_void, wm::WNDPROC>(title) };
    // SAFETY: the title's procedure, called as the system would.
    let result = unsafe { wm::CallWindowProcW(title, window, message, wparam, lparam) };
    if message == wm::WM_SETTEXT && !stand_in.is_null() {
        // The stand-in's thread never waits for the title's: no deadlock.
        // SAFETY: our window; the text the title just set, for the call.
        unsafe {
            wm::SendMessageTimeoutW(
                stand_in,
                wm::WM_SETTEXT,
                0,
                lparam,
                wm::SMTO_ABORTIFHUNG,
                TEXT_WAIT_MS,
                std::ptr::null_mut(),
            )
        };
    }
    result
}

/// The title's window is going: its properties go, and its stand-in.
fn forget(window: HWND, stand_in: HWND) {
    // SAFETY: the window's own properties, on its thread.
    unsafe { wm::RemovePropW(window, TITLE_PROC) };
    if stand_in.is_null() {
        return;
    }
    // SAFETY: as above.
    unsafe { wm::RemovePropW(window, STAND_IN) };
    let _ = PRESENTED.compare_exchange(stand_in as usize, 0, Ordering::AcqRel, Ordering::Relaxed);
    // SAFETY: our window; its thread destroys it.
    unsafe { wm::PostMessageW(stand_in, DESTROY_STAND_IN, 0, 0) };
}

/// The stand-in's procedure, behind the panic guard.
unsafe extern "system" fn stand_in_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    guard("stand-in window procedure", 0, || {
        stand_in_message(window, message, wparam, lparam)
    })
}

/// What [`stand_in_proc`] does with one message.
fn stand_in_message(window: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match message {
        wm::WM_CLOSE => {
            closed();
            return 0;
        }
        wm::WM_SYSCOMMAND if is_menu_or_close(message, wparam) == Some(false) => return 0,
        FOCUS_STAND_IN => {
            // SAFETY: our window, on its thread.
            unsafe { wm::SetForegroundWindow(window) };
            return 0;
        }
        DESTROY_STAND_IN => {
            // SAFETY: as above.
            unsafe { wm::DestroyWindow(window) };
            return 0;
        }
        // SAFETY: ends `pump`, this thread's loop.
        wm::WM_DESTROY => unsafe { wm::PostQuitMessage(0) },
        wm::WM_NCDESTROY => {
            STAND_INS.fetch_sub(1, Ordering::Relaxed);
        }
        _ => {}
    }
    // SAFETY: the default handling for our window.
    unsafe { wm::DefWindowProcW(window, message, wparam, lparam) }
}

/// What `CreateWindowEx` does once the host made `window`: hooks it, and
/// gives a top-level one a stand-in.
fn adopt(window: HWND, top: bool, ex_style: u32, style: u32, rect: (i32, i32, i32, i32)) -> HWND {
    if window.is_null() {
        return window;
    }
    hook(window);
    if top {
        stand_in(window, ex_style, style, rect);
    }
    window
}

/// The parent a title window is created with: a top-level one is made
/// message-only.
fn parent_for(parent: HWND) -> HWND {
    if parent.is_null() {
        wm::HWND_MESSAGE
    } else {
        parent
    }
}

/// `CreateWindowExW`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn create_window_ex_w(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: wm::HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    guard("CreateWindowExW", std::ptr::null_mut(), || {
        // SAFETY: the title's arguments; a top-level window made
        // message-only.
        let window = unsafe {
            wm::CreateWindowExW(
                ex_style,
                class,
                name,
                style,
                x,
                y,
                width,
                height,
                parent_for(parent),
                menu,
                instance,
                param,
            )
        };
        adopt(
            window,
            parent.is_null(),
            ex_style,
            style,
            (x, y, width, height),
        )
    })
}

/// `CreateWindowExA`.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn create_window_ex_a(
    ex_style: u32,
    class: *const u8,
    name: *const u8,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: wm::HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    guard("CreateWindowExA", std::ptr::null_mut(), || {
        // SAFETY: as above.
        let window = unsafe {
            wm::CreateWindowExA(
                ex_style,
                class,
                name,
                style,
                x,
                y,
                width,
                height,
                parent_for(parent),
                menu,
                instance,
                param,
            )
        };
        adopt(
            window,
            parent.is_null(),
            ex_style,
            style,
            (x, y, width, height),
        )
    })
}

/// `ShowWindow`: a title window with a stand-in shows the stand-in, without
/// waiting for its thread, and a shown one gets the foreground. Returns
/// whether it was visible before.
///
/// # Safety
///
/// As the host's.
pub(crate) unsafe extern "system" fn show_window(window: HWND, command: i32) -> BOOL {
    guard("ShowWindow", FALSE, || {
        let stand_in = stand_in_of(window);
        if stand_in.is_null() {
            // SAFETY: the title's own window, for the host.
            return unsafe { wm::ShowWindow(window, command) };
        }
        // SAFETY: our window: a plain query.
        let visible = unsafe { wm::IsWindowVisible(stand_in) };
        // SAFETY: our window; the call only posts to its thread.
        unsafe { wm::ShowWindowAsync(stand_in, command) };
        if command != wm::SW_HIDE {
            PRESENTED.store(stand_in as usize, Ordering::Release);
        }
        if activates(command) {
            // SAFETY: our window; its thread takes the foreground.
            unsafe { wm::PostMessageW(stand_in, FOCUS_STAND_IN, 0, 0) };
        }
        visible
    })
}

/// Whether a `ShowWindow` command activates the window.
fn activates(command: i32) -> bool {
    let quiet = [
        wm::SW_HIDE,
        wm::SW_SHOWNOACTIVATE,
        wm::SW_MINIMIZE,
        wm::SW_SHOWMINNOACTIVE,
        wm::SW_SHOWNA,
        wm::SW_FORCEMINIMIZE,
    ];
    !quiet.contains(&command)
}

/// A narrow window text, for logs.
///
/// # Safety
///
/// `text` is null or NUL-terminated.
#[cfg(test)]
unsafe fn narrow(text: *const u8) -> String {
    // SAFETY: the caller's promise.
    let text = unsafe { TitleStr::narrow(text) };
    text.read()
        .ok()
        .flatten()
        .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
