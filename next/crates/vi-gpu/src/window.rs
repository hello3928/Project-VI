//! The window frames are presented to.
//!
//! The title makes its own window through the host's window APIs (`vi-hle`
//! passes `ext-ms-win-rtcore-ntuser-*` through to the host), and pumps its
//! messages on its own thread, as on the console. [`title_window`] finds
//! it: this process's first visible top-level window that has no owner,
//! other than ours. When there is none (a title that presents before it
//! makes one, and the tests), [`OwnWindow`] is a window of ours, on a
//! thread of its own that pumps its messages until the window is dropped.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread::JoinHandle;
use std::time::Duration;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, EnumWindows, GW_OWNER, GetClientRect, GetWindow, GetWindowThreadProcessId,
    IsWindowVisible, MSG, MsgWaitForMultipleObjects, PM_REMOVE, PeekMessageW, QS_ALLINPUT,
    RegisterClassExW, TranslateMessage, WNDCLASSEXW, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
};

use crate::error::{GpuError, Result};

/// How long our window's thread sleeps between looks at its messages and
/// its quit flag.
const PUMP_MS: u32 = 20;

/// How long making our window may take.
const MAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Our own window, so that the title's search skips it (0: none).
static OURS: AtomicIsize = AtomicIsize::new(0);

/// A window, by its handle's value.
pub(crate) type Window = isize;

/// What the window search found: a visible window and any window.
struct Found {
    visible: Window,
    any: Window,
    process: u32,
}

extern "system" fn each_window(hwnd: HWND, found: LPARAM) -> i32 {
    // SAFETY: `found` is the `Found` that `title_window` passes, alive
    // for the length of the enumeration.
    let found =
        unsafe { &mut *core::ptr::with_exposed_provenance_mut::<Found>(found.cast_unsigned()) };
    let mut process = 0;
    // SAFETY: a plain query of a window handle the system passes.
    unsafe { GetWindowThreadProcessId(hwnd, &raw mut process) };
    let value = hwnd.expose_provenance().cast_signed();
    // SAFETY: as above.
    let owned = !unsafe { GetWindow(hwnd, GW_OWNER) }.is_null();
    if process != found.process || owned || value == OURS.load(Ordering::Relaxed) {
        return 1;
    }
    if found.any == 0 {
        found.any = value;
    }
    // SAFETY: as above.
    if unsafe { IsWindowVisible(hwnd) } != 0 {
        found.visible = value;
        return 0;
    }
    1
}

/// The title's window: the stand-in `vi-hle` shows for it (the title's
/// own top-level window is message-only there), else this process's first
/// visible top-level window without an owner (else its first such
/// window), not ours.
pub(crate) fn title_window() -> Option<Window> {
    if let Some(stand_in) = vi_hle::window::presentation_window() {
        return Some(stand_in.expose_provenance().cast_signed());
    }
    let mut found = Found {
        visible: 0,
        any: 0,
        // SAFETY: no preconditions.
        process: unsafe { GetCurrentProcessId() },
    };
    let lparam = (&raw mut found).expose_provenance().cast_signed();
    // SAFETY: enumerates top-level windows, calling back with `found`,
    // which outlives the call; the result only says whether it stopped.
    unsafe { EnumWindows(Some(each_window), lparam) };
    [found.visible, found.any].into_iter().find(|&w| w != 0)
}

/// The size of `window`'s client area, or `None` when it has none (it is
/// minimized, or gone).
pub(crate) fn client_size(window: Window) -> Option<(u32, u32)> {
    let mut rect = RECT::default();
    let hwnd: HWND = core::ptr::with_exposed_provenance_mut(window.cast_unsigned());
    // SAFETY: a plain query; a stale handle fails.
    if unsafe { GetClientRect(hwnd, &raw mut rect) } == 0 {
        return None;
    }
    let width = u32::try_from(rect.right - rect.left).ok()?;
    let height = u32::try_from(rect.bottom - rect.top).ok()?;
    (width > 0 && height > 0).then_some((width, height))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling of a message the system passes.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// A window of ours and the thread that pumps its messages.
#[derive(Debug)]
pub(crate) struct OwnWindow {
    window: Window,
    quit: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl OwnWindow {
    /// A visible window of `width` x `height` (client area roughly).
    ///
    /// # Errors
    /// [`GpuError::Thread`] when its thread cannot start or make it.
    pub(crate) fn new(width: u32, height: u32) -> Result<Self> {
        let quit = Arc::new(AtomicBool::new(false));
        let (made, window) = sync_channel(1);
        let thread_quit = Arc::clone(&quit);
        let thread = std::thread::Builder::new()
            .name("vi-gpu window".into())
            .spawn(move || {
                let window = make(width, height);
                let _ = made.send(window);
                if window != 0 {
                    pump(window, &thread_quit);
                }
            })
            .map_err(|_| GpuError::Thread { what: "window" })?;
        let window = window.recv_timeout(MAKE_TIMEOUT).unwrap_or(0);
        let mut own = Self {
            window,
            quit,
            thread: Some(thread),
        };
        if window == 0 {
            own.stop();
            return Err(GpuError::Thread { what: "window" });
        }
        OURS.store(window, Ordering::Relaxed);
        Ok(own)
    }

    /// Its handle's value.
    pub(crate) fn window(&self) -> Window {
        self.window
    }

    fn stop(&mut self) {
        self.quit.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the window thread panicked");
        }
    }
}

impl Drop for OwnWindow {
    fn drop(&mut self) {
        let _ = OURS.compare_exchange(self.window, 0, Ordering::Relaxed, Ordering::Relaxed);
        self.stop();
    }
}

/// Makes our window on this thread; 0 when the system refuses.
fn make(width: u32, height: u32) -> Window {
    let class: Vec<u16> = "vi-gpu frames\0".encode_utf16().collect();
    // SAFETY: the module of this process; no preconditions.
    let instance = unsafe { GetModuleHandleW(core::ptr::null()) };
    let desc = WNDCLASSEXW {
        cbSize: u32::try_from(size_of::<WNDCLASSEXW>()).unwrap_or(0),
        style: CS_HREDRAW | CS_VREDRAW,
        lpfnWndProc: Some(window_proc),
        hInstance: instance,
        lpszClassName: class.as_ptr(),
        // SAFETY: the rest of the description may be zero.
        ..unsafe { core::mem::zeroed() }
    };
    // SAFETY: registers a class whose name and procedure outlive the
    // process's use of it; a second registration fails harmlessly.
    unsafe { RegisterClassExW(&raw const desc) };
    let size = |n: u32| i32::try_from(n).unwrap_or(1280).max(64);
    // SAFETY: a top-level window of the class registered above.
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            class.as_ptr(),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            size(width),
            size(height),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            instance,
            core::ptr::null(),
        )
    };
    hwnd.expose_provenance().cast_signed()
}

/// Pumps `window`'s messages until `quit`, then destroys it.
fn pump(window: Window, quit: &AtomicBool) {
    // SAFETY: a message structure, all zero, filled by the calls below.
    let mut message: MSG = unsafe { core::mem::zeroed() };
    while !quit.load(Ordering::Acquire) {
        // SAFETY: waits for messages of this thread, bounded.
        unsafe { MsgWaitForMultipleObjects(0, core::ptr::null(), 0, PUMP_MS, QS_ALLINPUT) };
        // SAFETY: takes this thread's messages into `message`.
        while unsafe { PeekMessageW(&raw mut message, core::ptr::null_mut(), 0, 0, PM_REMOVE) } != 0
        {
            // SAFETY: a message just taken.
            unsafe { TranslateMessage(&raw const message) };
            // SAFETY: as above.
            unsafe { DispatchMessageW(&raw const message) };
        }
    }
    let hwnd: HWND = core::ptr::with_exposed_provenance_mut(window.cast_unsigned());
    // SAFETY: destroys the window this thread made.
    unsafe { DestroyWindow(hwnd) };
}
