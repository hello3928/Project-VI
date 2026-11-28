use std::sync::atomic::AtomicU32;
use std::time::Instant;

use super::*;

/// Waits up to five seconds for `done`.
fn eventually(done: impl Fn() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    done()
}

/// Messages the test class's procedure saw, by kind.
static SEEN_USER: AtomicU32 = AtomicU32::new(0);
static SEEN_MENU: AtomicU32 = AtomicU32::new(0);

/// The test class's procedure: records, then the default handling.
unsafe extern "system" fn recording(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == wm::WM_USER {
        SEEN_USER.fetch_add(1, Ordering::SeqCst);
    }
    if message == wm::WM_SYSCOMMAND {
        SEEN_MENU.fetch_add(1, Ordering::SeqCst);
    }
    // SAFETY: the default handling.
    unsafe { wm::DefWindowProcA(window, message, wparam, lparam) }
}

/// Registers the ANSI test class, as the title registers its own.
fn register_title_class() -> *const u8 {
    const NAME: &std::ffi::CStr = c"vi.test-title";
    // SAFETY: no name: this executable.
    let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
    let class = wm::WNDCLASSEXA {
        cbSize: u32::try_from(size_of::<wm::WNDCLASSEXA>()).unwrap(),
        lpfnWndProc: Some(recording),
        hInstance: instance,
        lpszClassName: NAME.as_ptr().cast(),
        ..Default::default()
    };
    // SAFETY: a filled class with a static name; again is harmless.
    unsafe { wm::RegisterClassExA(&raw const class) };
    NAME.as_ptr().cast()
}

/// A title window made through our `CreateWindowExA`.
fn title_window(parent: HWND, width: i32, height: i32) -> HWND {
    let class = register_title_class();
    // SAFETY: a registered class and a terminated name.
    unsafe {
        create_window_ex_a(
            0,
            class,
            c"Test title".as_ptr().cast(),
            if parent.is_null() {
                wm::WS_OVERLAPPEDWINDOW
            } else {
                wm::WS_CHILD
            },
            0,
            0,
            width,
            height,
            parent,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    }
}

/// Whether `window`'s thread answers within `ms`.
fn answers(window: HWND, ms: u32) -> bool {
    let mut result = 0;
    // SAFETY: a window handle (any thread's) and a local.
    unsafe {
        wm::SendMessageTimeoutW(
            window,
            wm::WM_NULL,
            0,
            0,
            wm::SMTO_ABORTIFHUNG,
            ms,
            &raw mut result,
        ) != 0
    }
}

/// The thread that owns `window`.
fn thread_of(window: HWND) -> u32 {
    // SAFETY: a plain query.
    unsafe { wm::GetWindowThreadProcessId(window, std::ptr::null_mut()) }
}

#[test]
fn oversized_windows_shrink_to_the_work_area_keeping_their_shape() {
    assert_eq!(fit(3840, 2160, 1920, 1040), (1848, 1040));
    assert_eq!(fit(3840, 2160, 1920, 1200), (1920, 1080));
    assert_eq!(fit(1280, 720, 1920, 1040), (1280, 720));
    let default = wm::CW_USEDEFAULT;
    assert_eq!(fit(default, default, 1920, 1040), (default, default));
    assert_eq!(fit(800, 600, 0, 0), (800, 600));
}

#[test]
fn only_the_keyboard_menu_and_a_close_are_taken_from_the_title() {
    let menu = wm::SC_KEYMENU as usize;
    let close = wm::SC_CLOSE as usize;
    assert_eq!(is_menu_or_close(wm::WM_SYSCOMMAND, menu), Some(false));
    assert_eq!(is_menu_or_close(wm::WM_SYSCOMMAND, close | 3), Some(true));
    assert_eq!(
        is_menu_or_close(wm::WM_SYSCOMMAND, wm::SC_MINIMIZE as usize),
        None
    );
    assert_eq!(is_menu_or_close(wm::WM_KEYDOWN, menu), None);
}

#[test]
fn a_title_window_is_shown_through_a_stand_in_that_always_answers() {
    let title = title_window(std::ptr::null_mut(), 640, 360);
    assert!(!title.is_null());
    let stand_in = stand_in_for(title);
    assert_ne!(stand_in, title);
    // SAFETY: no arguments.
    let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    assert_ne!(
        thread_of(stand_in),
        me,
        "the stand-in has a thread of its own"
    );
    assert_eq!(thread_of(title), me);
    // SAFETY: the title's window, shown without taking the foreground.
    unsafe { show_window(title, wm::SW_SHOWNOACTIVATE) };
    // SAFETY: plain queries.
    assert!(eventually(|| unsafe { wm::IsWindowVisible(stand_in) } != 0));
    // SAFETY: as above.
    assert_eq!(unsafe { wm::IsWindowVisible(title) }, 0, "message-only");
    assert_eq!(presentation_window(), Some(stand_in));
    // This thread reads no messages, and the stand-in still answers.
    std::thread::sleep(Duration::from_millis(50));
    assert!(answers(stand_in, 1000));
    // SAFETY: our test's window, on its thread.
    let text = c"Renamed".as_ptr().cast();
    // SAFETY: as above.
    unsafe { wm::SetWindowTextA(title, text) };
    let mut copied = [0_u16; 16];
    // SAFETY: our window and a buffer of 16 units.
    let len = unsafe { wm::GetWindowTextW(stand_in, copied.as_mut_ptr(), 16) };
    assert_eq!(
        String::from_utf16_lossy(&copied[..usize::try_from(len).unwrap()]),
        "Renamed"
    );
    // SAFETY: as above.
    assert_eq!(unsafe { narrow(text) }, "Renamed");
    // SAFETY: as above.
    unsafe { wm::DestroyWindow(title) };
    // SAFETY: plain queries.
    assert!(eventually(|| unsafe { wm::IsWindow(stand_in) } == 0));
    assert_ne!(presentation_window(), Some(stand_in));
}

#[test]
fn the_keyboard_menu_never_reaches_the_title_and_other_messages_do() {
    let title = title_window(std::ptr::null_mut(), 320, 200);
    let (users, menus) = (
        SEEN_USER.load(Ordering::SeqCst),
        SEEN_MENU.load(Ordering::SeqCst),
    );
    let menu = wm::SC_KEYMENU as usize;
    // SAFETY: our window, on this thread.
    unsafe { wm::SendMessageW(title, wm::WM_SYSCOMMAND, menu, 0) };
    // SAFETY: as above.
    unsafe { wm::SendMessageW(title, wm::WM_USER, 0, 0) };
    assert_eq!(SEEN_MENU.load(Ordering::SeqCst), menus);
    assert_eq!(SEEN_USER.load(Ordering::SeqCst), users + 1);
    // SAFETY: as above.
    unsafe { wm::DestroyWindow(title) };
}

#[test]
fn a_child_window_has_no_stand_in() {
    let title = title_window(std::ptr::null_mut(), 320, 200);
    let child = title_window(title, 10, 10);
    assert!(!child.is_null());
    assert_eq!(stand_in_for(child), child);
    // SAFETY: our windows, on this thread; the child goes with its parent.
    unsafe { wm::DestroyWindow(title) };
}
