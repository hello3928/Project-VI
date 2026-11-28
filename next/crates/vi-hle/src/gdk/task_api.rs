//! The task queue area's object: `XAsync*` and `XTaskQueue*` as the title
//! calls them through `QueryApiImpl`.
//!
//! **The console's contract.** The provider `073b7dcb-..`, asked for with
//! its own id as the interface, serves both families from one table: the
//! async calls from slot 0x18, the queues from 0x60, the thread checks at
//! the end. Each method takes the object, then the public API's arguments.
//!
//! **What we do.** Each slot forwards to [`super::queue`] or
//! [`super::async_call`] behind the panic guard.
//!
//! **What is unknown.** Slots 0x40 (an older begin), 0xa0/0xa8 (waiting
//! on a kernel handle), 0xd8/0xe0 (a thread's time sensitivity) and 0xf0:
//! no title seen calls them; they fail as missing.

use std::ffi::c_void;

use crate::boundary::guard;
use crate::com::{CBool, E_INVALIDARG, HRESULT, Methods, S_OK, c_bool, write_out};

use super::async_call::{AsyncBlock, Provider, Tasks, Work};
use super::gdk;
use super::object::{AreaObject, Interface, This, add_ref, missing};
use super::queue::{Callback, MonitorCallback};

/// The task queue provider, which is also its interface id.
pub(crate) const PROVIDER: u128 = 0x073b_7dcb_1fcf_4030_94be_e3c9_eb62_3428;

/// The area's object.
pub(crate) static OBJECT: AreaObject = AreaObject::new("task queue", &METHODS);

/// What the area serves.
pub(crate) const INTERFACES: [Interface; 1] = [Interface::new(PROVIDER, PROVIDER, &OBJECT)];

extern "system" fn get_status(_: This, block: *mut AsyncBlock, wait: CBool) -> HRESULT {
    guard("XAsyncGetStatus", E_INVALIDARG, || {
        gdk().tasks().status(block, wait != 0)
    })
}

extern "system" fn get_result_size(_: This, block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    guard("XAsyncGetResultSize", E_INVALIDARG, || {
        Tasks::result_size(block, out)
    })
}

extern "system" fn cancel(_: This, block: *mut AsyncBlock) {
    guard("XAsyncCancel", (), || gdk().tasks().cancel(block));
}

extern "system" fn run(_: This, block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    guard("XAsyncRun", E_INVALIDARG, || gdk().tasks().run(block, work))
}

extern "system" fn begin(
    _: This,
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    guard("XAsyncBegin", E_INVALIDARG, || {
        gdk()
            .tasks()
            .begin_title(block, context, identity as usize, provider)
    })
}

extern "system" fn schedule(_: This, block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    guard("XAsyncSchedule", E_INVALIDARG, || {
        gdk().tasks().schedule(block, delay_ms)
    })
}

extern "system" fn complete(_: This, block: *mut AsyncBlock, result: HRESULT, size: usize) {
    guard("XAsyncComplete", (), || {
        gdk().tasks().complete(block, result, size);
    });
}

extern "system" fn get_result(
    _: This,
    block: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    guard("XAsyncGetResult", E_INVALIDARG, || {
        gdk()
            .tasks()
            .result(block, identity as usize, size, buffer, used)
    })
}

/// Writes a handle from `made` to `out`.
fn handle_out(out: *mut usize, made: Result<usize, HRESULT>) -> HRESULT {
    if out.is_null() {
        if let Ok(handle) = made {
            gdk().tasks().queues().close(handle);
        }
        return E_INVALIDARG;
    }
    match made {
        Ok(handle) => {
            // SAFETY: checked non-null; the title passes room for a handle.
            unsafe { write_out(out, handle) };
            S_OK
        }
        Err(hr) => hr,
    }
}

extern "system" fn create(_: This, work: u32, completion: u32, out: *mut usize) -> HRESULT {
    guard("XTaskQueueCreate", E_INVALIDARG, || {
        handle_out(out, gdk().tasks().queues().create(work, completion))
    })
}

extern "system" fn create_composite(
    _: This,
    work: usize,
    completion: usize,
    out: *mut usize,
) -> HRESULT {
    guard("XTaskQueueCreateComposite", E_INVALIDARG, || {
        let made = gdk().tasks().queues().create_composite(work, completion);
        handle_out(out, made)
    })
}

extern "system" fn get_port(_: This, queue: usize, port: u32, out: *mut usize) -> HRESULT {
    guard("XTaskQueueGetPort", E_INVALIDARG, || {
        // A port handle is never closed: a null `out` needs no clean-up.
        match gdk().tasks().queues().port_handle(queue, port) {
            // SAFETY: null or room for a handle, as the title passes.
            Ok(port) if unsafe { write_out(out, port) } => S_OK,
            Ok(_) => E_INVALIDARG,
            Err(hr) => hr,
        }
    })
}

extern "system" fn duplicate(_: This, queue: usize, out: *mut usize) -> HRESULT {
    guard("XTaskQueueDuplicateHandle", E_INVALIDARG, || {
        handle_out(out, gdk().tasks().queues().duplicate(queue))
    })
}

extern "system" fn dispatch(_: This, queue: usize, port: u32, timeout_ms: u32) -> CBool {
    guard("XTaskQueueDispatch", 0, || {
        c_bool(gdk().tasks().queues().dispatch(queue, port, timeout_ms))
    })
}

extern "system" fn close(_: This, queue: usize) {
    guard("XTaskQueueCloseHandle", (), || {
        gdk().tasks().queues().close(queue);
    });
}

extern "system" fn submit(
    _: This,
    queue: usize,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    guard("XTaskQueueSubmitCallback", E_INVALIDARG, || {
        gdk()
            .tasks()
            .queues()
            .submit(queue, port, 0, context, callback)
    })
}

extern "system" fn submit_delayed(
    _: This,
    queue: usize,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    guard("XTaskQueueSubmitDelayedCallback", E_INVALIDARG, || {
        let queues = gdk().tasks().queues();
        queues.submit(queue, port, delay_ms, context, callback)
    })
}

extern "system" fn terminate(
    _: This,
    queue: usize,
    _wait: CBool,
    context: *mut c_void,
    callback: Option<unsafe extern "system" fn(*mut c_void)>,
) -> HRESULT {
    guard("XTaskQueueTerminate", E_INVALIDARG, || {
        gdk().tasks().queues().terminate(queue, context, callback)
    })
}

extern "system" fn register_monitor(
    _: This,
    queue: usize,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    guard("XTaskQueueRegisterMonitor", E_INVALIDARG, || {
        if token.is_null() {
            return E_INVALIDARG;
        }
        let queues = gdk().tasks().queues();
        match queues.register_monitor(queue, context, callback) {
            Ok(registered) => {
                // SAFETY: checked non-null.
                unsafe { write_out(token, registered) };
                S_OK
            }
            Err(hr) => hr,
        }
    })
}

extern "system" fn unregister_monitor(_: This, queue: usize, token: u64) {
    guard("XTaskQueueUnregisterMonitor", (), || {
        gdk().tasks().queues().unregister_monitor(queue, token);
    });
}

extern "system" fn get_process_queue(_: This, out: *mut usize) -> CBool {
    guard("XTaskQueueGetCurrentProcessTaskQueue", 0, || {
        let queues = gdk().tasks().queues();
        let found = queues.process_queue();
        if out.is_null() {
            if let Some(handle) = found {
                queues.close(handle);
            }
            return c_bool(found.is_some());
        }
        // SAFETY: checked non-null.
        unsafe { write_out(out, found.unwrap_or(0)) };
        c_bool(found.is_some())
    })
}

extern "system" fn set_process_queue(_: This, queue: usize) {
    guard("XTaskQueueSetCurrentProcessTaskQueue", (), || {
        gdk().tasks().queues().set_process_queue(queue);
    });
}

/// The runtime's check that the caller is not a time-sensitive thread,
/// which a title makes before runtime calls: nothing to check here.
extern "system" fn check_thread(_: This) {}

/// The method table, by slot.
static METHODS: Methods<31> = Methods([
    missing::<0> as *const (),       // 0x00 QueryInterface
    add_ref as *const (),            // 0x08 AddRef
    add_ref as *const (),            // 0x10 Release
    get_status as *const (),         // 0x18
    get_result_size as *const (),    // 0x20
    cancel as *const (),             // 0x28
    run as *const (),                // 0x30
    begin as *const (),              // 0x38
    missing::<8> as *const (),       // 0x40
    schedule as *const (),           // 0x48
    complete as *const (),           // 0x50
    get_result as *const (),         // 0x58
    create as *const (),             // 0x60
    create_composite as *const (),   // 0x68
    get_port as *const (),           // 0x70
    duplicate as *const (),          // 0x78
    dispatch as *const (),           // 0x80
    close as *const (),              // 0x88
    submit as *const (),             // 0x90
    submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),      // 0xa0 wait on a handle
    missing::<21> as *const (),      // 0xa8 stop waiting
    terminate as *const (),          // 0xb0
    register_monitor as *const (),   // 0xb8
    unregister_monitor as *const (), // 0xc0
    get_process_queue as *const (),  // 0xc8
    set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),      // 0xd8
    missing::<28> as *const (),      // 0xe0
    check_thread as *const (),       // 0xe8
    missing::<30> as *const (),      // 0xf0
]);
