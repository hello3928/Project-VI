use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use windows_sys::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{CREATE_SUSPENDED, CreateEventW, INFINITE};

use super::*;
use crate::boundary::{TRUE, last_error};
use crate::objects::ObjectKind;
use crate::sync::{close, wait, wait_export};

/// Counts the threads it ran and adds 100 to their exit codes.
#[derive(Debug, Default)]
struct Counting {
    runs: AtomicUsize,
}

impl TitleThreads for Counting {
    fn run(&self, body: &mut dyn FnMut() -> u32) -> u32 {
        self.runs.fetch_add(1, Ordering::SeqCst);
        body() + 100
    }
}

/// Panics instead of running the title's code.
#[derive(Debug)]
struct Panicking;

impl TitleThreads for Panicking {
    fn run(&self, _body: &mut dyn FnMut() -> u32) -> u32 {
        panic!("deliberate")
    }
}

/// A title start routine: returns its parameter as the exit code.
unsafe extern "system" fn echo(parameter: *mut c_void) -> u32 {
    u32::try_from(parameter as usize).unwrap_or(u32::MAX)
}

fn request(parameter: usize, flags: THREAD_CREATION_FLAGS) -> ThreadRequest {
    ThreadRequest {
        attributes: std::ptr::null(),
        stack_size: 0,
        routine: Some(echo),
        parameter: parameter as *const c_void,
        flags,
        id: std::ptr::null_mut(),
    }
}

/// Waits for title thread `thread` in `rt` and returns its exit code.
fn join(rt: &Runtime, thread: HANDLE) -> u32 {
    assert_eq!(
        wait(rt, &[thread], false, INFINITE, false),
        Ok(WAIT_OBJECT_0)
    );
    let raw = rt.host_ref(thread, THREADS).unwrap().raw();
    let mut code = u32::MAX;
    // SAFETY: a host thread handle kept open by the table; our writable local.
    assert_ne!(unsafe { GetExitCodeThread(raw, &raw mut code) }, FALSE);
    code
}

#[test]
fn a_title_thread_runs_through_the_installed_setup_and_its_handle_waits() {
    let rt = Runtime::with_handle_capacity(4);
    let setup = Arc::new(Counting::default());
    rt.set_title_threads(Arc::clone(&setup) as Arc<dyn TitleThreads>)
        .unwrap();
    // SAFETY: our start routine and parameter.
    let thread = unsafe { spawn(&rt, &request(7, 0)) }.unwrap();
    assert_eq!(join(&rt, thread), 107);
    assert_eq!(setup.runs.load(Ordering::SeqCst), 1);
    assert_eq!(close(&rt, thread), TRUE);
    assert_eq!(rt.stats().open_handles, 0);
    assert!(rt.set_title_threads(setup).is_err());
}

#[test]
fn without_a_setup_the_routine_runs_alone() {
    let rt = Runtime::with_handle_capacity(2);
    // SAFETY: our start routine and parameter.
    let thread = unsafe { spawn(&rt, &request(5, 0)) }.unwrap();
    assert_eq!(join(&rt, thread), 5);
    assert_eq!(close(&rt, thread), TRUE);
}

#[test]
fn a_panicking_setup_ends_the_thread_with_code_zero() {
    let rt = Runtime::with_handle_capacity(2);
    rt.set_title_threads(Arc::new(Panicking)).unwrap();
    // SAFETY: our start routine and parameter.
    let thread = unsafe { spawn(&rt, &request(5, 0)) }.unwrap();
    assert_eq!(join(&rt, thread), 0);
    assert_eq!(close(&rt, thread), TRUE);
}

#[test]
fn a_suspended_thread_starts_when_resumed() {
    let rt = Runtime::with_handle_capacity(2);
    // SAFETY: our start routine and parameter.
    let thread = unsafe { spawn(&rt, &request(3, CREATE_SUSPENDED)) }.unwrap();
    assert_eq!(wait(&rt, &[thread], false, 50, false), Ok(WAIT_TIMEOUT));
    let raw = rt.host_ref(thread, THREADS).unwrap().raw();
    // SAFETY: a host thread handle kept open by the table.
    assert_eq!(unsafe { ResumeThread(raw) }, 1);
    assert_eq!(join(&rt, thread), 3);
    assert_eq!(close(&rt, thread), TRUE);
}

#[test]
fn a_thread_needs_a_routine_and_a_free_slot() {
    let rt = Runtime::with_handle_capacity(1);
    let mut none = request(0, 0);
    none.routine = None;
    // SAFETY: no routine: nothing starts.
    assert_eq!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { spawn(&rt, &none) },
        Err(HleError::InvalidParameter)
    );
    // SAFETY: our start routine and parameter.
    let first = unsafe { spawn(&rt, &request(1, CREATE_SUSPENDED)) }.unwrap();
    // SAFETY: as above; refused before a thread is made.
    let refused = unsafe { spawn(&rt, &request(2, 0)) };
    assert_eq!(refused, Err(HleError::Handle(crate::HandleError::Full)));
    let raw = rt.host_ref(first, THREADS).unwrap().raw();
    // SAFETY: a host thread handle kept open by the table.
    assert_eq!(unsafe { ResumeThread(raw) }, 1);
    assert_eq!(join(&rt, first), 1);
    assert_eq!(close(&rt, first), TRUE);
    assert_eq!(rt.stats().open_handles, 0);
}

#[test]
fn console_cores_spread_over_the_host_processors() {
    let wide = CoreMap::new(16);
    let spread: Vec<u32> = (0..8).map(|core| wide.processor(core)).collect();
    assert_eq!(spread, [0, 2, 4, 6, 8, 10, 12, 14]);
    assert_eq!(wide.mask(0b11), Some(0b101));
    assert_eq!(wide.mask(0), None);
    let same = CoreMap::new(8);
    assert_eq!(same.mask(0xFF), Some(0xFF));
    let small = CoreMap::new(4);
    assert_eq!(small.mask(0xFF), Some(0xF));
    assert_eq!(small.processor(9), small.processor(1));
    assert_eq!(CoreMap::new(0).mask(0xFF), Some(1));
    assert_eq!(CoreMap::new(1_000).processor(7), 7 * 64 / 8);
}

#[test]
fn only_the_windows_priorities_are_accepted() {
    for valid in [-15, -2, -1, 0, 1, 2, 15, 0x1_0000, 0x2_0000] {
        assert_eq!(host_priority(valid), Some(valid));
    }
    for invalid in [-16, -3, 3, 14, 16, 0x7FFF_FFFF] {
        assert_eq!(host_priority(invalid), None);
    }
}

#[test]
fn the_exports_manage_a_title_thread() {
    let mut id = 0;
    // SAFETY: our start routine and parameter, and a writable id.
    let thread = unsafe {
        create_thread(
            std::ptr::null(),
            0,
            Some(echo),
            9 as *const c_void,
            CREATE_SUSPENDED,
            &raw mut id,
        )
    };
    assert!(crate::TitleHandle::from_raw(thread as usize).is_some());
    // SAFETY: plain handle calls on our thread.
    assert_eq!(unsafe { get_thread_id(thread) }, id);
    // SAFETY: as above.
    assert_ne!(unsafe { set_thread_priority(thread, 1) }, FALSE);
    // SAFETY: as above.
    assert_eq!(unsafe { get_thread_priority(thread) }, 1);
    // SAFETY: as above.
    assert_eq!(unsafe { set_thread_priority(thread, 3) }, FALSE);
    // SAFETY: as above.
    assert_ne!(unsafe { set_thread_affinity_mask(thread, 1) }, 0);
    // SAFETY: as above.
    assert_eq!(unsafe { set_thread_affinity_mask(thread, 0) }, 0);
    // SAFETY: as above.
    assert_ne!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { set_thread_ideal_processor(thread, 0) },
        IDEAL_FAILED
    );
    let name: Vec<u16> = "title worker\0".encode_utf16().collect();
    // SAFETY: a terminated name.
    let described = unsafe { set_thread_description(thread, name.as_ptr()) };
    // Any success code (hosts return S_OK or 0x10000000).
    assert!(described >= 0, "{described:#x}");
    // SAFETY: as above.
    assert_eq!(unsafe { resume_thread(thread) }, 1);
    // SAFETY: as above.
    let waited = unsafe { crate::sync::wait_for_single_object(thread, INFINITE) };
    assert_eq!(waited, WAIT_OBJECT_0);
    let mut code = 0;
    // SAFETY: as above, with a writable code.
    assert_ne!(
        // SAFETY: the arguments are ours and valid for the call.
        unsafe { get_exit_code_thread(thread, &raw mut code) },
        FALSE
    );
    assert_eq!(code, 9);
    // SAFETY: as above.
    assert_eq!(unsafe { crate::sync::close_handle(thread) }, TRUE);
    // SAFETY: as above; the handle is stale now.
    assert_eq!(unsafe { resume_thread(thread) }, SUSPEND_FAILED);
}

#[test]
fn attaching_no_images_runs_the_routine() {
    let setup = AttachImages::new(Vec::<vi_image::MappedImage>::new());
    assert_eq!(setup.run(&mut || 42), 42);
}

/// A setup whose main thread returns 77.
#[derive(Debug, Default)]
struct Main {
    started: AtomicUsize,
}

impl TitleThreads for Main {
    fn run(&self, body: &mut dyn FnMut() -> u32) -> u32 {
        body()
    }

    fn start(&self) -> u32 {
        self.started.fetch_add(1, Ordering::SeqCst);
        77
    }
}

/// A title start routine that ends itself in `ExitThread`, in the runtime
/// its parameter points at.
unsafe extern "system" fn exits(parameter: *mut c_void) -> u32 {
    // SAFETY: the test passes its runtime, which outlives the thread.
    let rt = unsafe { &*parameter.cast_const().cast::<Runtime>() };
    end_calling_thread(rt, 5)
}

/// The exit code of the host thread `raw`, once it has ended.
fn host_exit_code(raw: HANDLE) -> u32 {
    // SAFETY: a live thread handle.
    assert_eq!(unsafe { WaitForSingleObject(raw, INFINITE) }, WAIT_OBJECT_0);
    let mut code = u32::MAX;
    // SAFETY: as above, and our writable local.
    assert_ne!(unsafe { GetExitCodeThread(raw, &raw mut code) }, FALSE);
    code
}

#[test]
fn the_main_thread_runs_the_setups_start_and_leaves_the_live_list() {
    use std::os::windows::io::AsRawHandle;
    let rt = Runtime::with_handle_capacity(2);
    let setup = Arc::new(Main::default());
    rt.set_title_threads(Arc::clone(&setup) as Arc<dyn TitleThreads>)
        .unwrap();
    let main = rt.start_main_thread(1 << 20).unwrap();
    assert_eq!(host_exit_code(main.as_raw_handle()), 77);
    assert_eq!(setup.started.load(Ordering::SeqCst), 1);
    assert_eq!(rt.live_threads().wait_for_none(Duration::from_secs(5)), 0);
    rt.clear_title().unwrap();
    assert_eq!(Arc::strong_count(&setup), 1, "nothing else holds the setup");
}

#[test]
fn a_thread_that_ends_in_exit_thread_leaves_no_pin_behind() {
    let rt = Runtime::with_handle_capacity(2);
    let setup = Arc::new(Counting::default());
    rt.set_title_threads(Arc::clone(&setup) as Arc<dyn TitleThreads>)
        .unwrap();
    let mut ending = request(0, 0);
    ending.routine = Some(exits);
    ending.parameter = std::ptr::from_ref(&rt).cast();
    // SAFETY: our start routine; the runtime outlives the thread.
    let thread = unsafe { spawn(&rt, &ending) }.unwrap();
    assert_eq!(join(&rt, thread), 5, "ExitThread's code, not the setup's");
    assert_eq!(rt.live_threads().wait_for_none(Duration::from_secs(5)), 0);
    assert_eq!(close(&rt, thread), TRUE);
    rt.clear_title().unwrap();
    assert_eq!(Arc::strong_count(&setup), 1);
}

#[test]
fn a_thread_ended_from_outside_is_reaped_and_keeps_the_title_until_then() {
    let rt = Runtime::with_handle_capacity(2);
    let setup = Arc::new(Counting::default());
    rt.set_title_threads(Arc::clone(&setup) as Arc<dyn TitleThreads>)
        .unwrap();
    // SAFETY: our start routine and parameter.
    let thread = unsafe { spawn(&rt, &request(1, CREATE_SUSPENDED)) }.unwrap();
    assert_eq!(rt.live_threads().reap(), 1);
    assert_eq!(rt.clear_title(), Err(1), "a live thread keeps the title");
    let raw = rt.host_ref(thread, THREADS).unwrap().raw();
    // SAFETY: a host thread handle kept open by the table; it never ran.
    assert_ne!(unsafe { TerminateThread(raw, 9) }, FALSE);
    assert_eq!(host_exit_code(raw), 9);
    assert_eq!(rt.live_threads().reap(), 0);
    assert_eq!(close(&rt, thread), TRUE);
    rt.clear_title().unwrap();
    assert_eq!(Arc::strong_count(&setup), 1);
}

/// A manual-reset event in `rt`'s table, not set.
fn title_event(rt: &Runtime) -> HANDLE {
    // SAFETY: no pointers.
    let host = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!host.is_null());
    rt.adopt_created(ObjectKind::Event, host)
}

/// What a [`waits_forever`] thread waits on and reports.
struct Waiter<'a> {
    rt: &'a Runtime,
    event: HANDLE,
    returned: AtomicUsize,
}

/// A title start routine that waits for its [`Waiter`]'s event with no
/// timeout and counts the waits that returned.
unsafe extern "system" fn waits_forever(parameter: *mut c_void) -> u32 {
    // SAFETY: the test passes its waiter, which outlives the thread.
    let waiter = unsafe { &*parameter.cast_const().cast::<Waiter<'_>>() };
    let result = wait_export(waiter.rt, &[waiter.event], false, INFINITE, false);
    waiter.returned.fetch_add(1, Ordering::SeqCst);
    result
}

#[test]
fn a_title_thread_waiting_at_shutdown_ends_in_its_wait() {
    let rt = Runtime::with_handle_capacity(4);
    let setup = Arc::new(Counting::default());
    rt.set_title_threads(Arc::clone(&setup) as Arc<dyn TitleThreads>)
        .unwrap();
    let event = title_event(&rt);
    let waiter = Waiter {
        rt: &rt,
        event,
        returned: AtomicUsize::new(0),
    };
    let mut waiting = request(0, 0);
    waiting.routine = Some(waits_forever);
    waiting.parameter = std::ptr::from_ref(&waiter).cast();
    // SAFETY: our start routine; the waiter outlives the thread.
    let thread = unsafe { spawn(&rt, &waiting) }.unwrap();
    let raw = rt.host_ref(thread, THREADS).unwrap().raw();
    std::thread::sleep(Duration::from_millis(50));
    rt.shut_down();
    assert_eq!(host_exit_code(raw), SHUT_DOWN_EXIT_CODE);
    assert_eq!(
        waiter.returned.load(Ordering::SeqCst),
        0,
        "no title code runs after the wait"
    );
    assert_eq!(rt.live_threads().wait_for_none(Duration::from_secs(5)), 0);
    assert_eq!(close(&rt, thread), TRUE);
    assert_eq!(close(&rt, event), TRUE);
    rt.clear_title().unwrap();
    assert_eq!(Arc::strong_count(&setup), 1);
}

#[test]
fn a_thread_of_ours_waiting_at_shutdown_gets_the_failure() {
    let rt = Arc::new(Runtime::with_handle_capacity(2));
    let event = title_event(&rt) as usize;
    let waiter = {
        let rt = Arc::clone(&rt);
        std::thread::spawn(move || {
            let result = wait_export(&rt, &[event as HANDLE], false, INFINITE, false);
            (result, last_error())
        })
    };
    std::thread::sleep(Duration::from_millis(50));
    rt.shut_down();
    assert_eq!(
        waiter.join().unwrap(),
        (WAIT_FAILED, ERROR_SHUTDOWN_IN_PROGRESS)
    );
    assert_eq!(close(&rt, event as HANDLE), TRUE);
}
