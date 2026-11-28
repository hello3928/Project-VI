use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{CREATE_SUSPENDED, INFINITE};

use super::*;
use crate::boundary::TRUE;
use crate::sync::{close, wait};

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
