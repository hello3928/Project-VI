//! The `DirectStorage` objects the title holds: the factory, files, status
//! arrays and queues, with their method tables in the console's slot
//! order (the 2020 interfaces).
//!
//! The factory is static. Files, status arrays and queues are counted
//! objects, freed at their last release; requests and status entries hold
//! what they need (the host file, the entries) themselves, so an object
//! the title releases early never leaves a queued command dangling.

use std::ffi::c_void;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use vi_core::RateLimited;
use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, OPEN_EXISTING,
};

use crate::boundary::{TitleStr, guard, last_error};
use crate::com::{
    C_FALSE, CBool, Census, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY,
    E_PENDING, Guid, HRESULT, IID_IUNKNOWN, Methods, S_OK, c_bool, from_win32, read_in, write_out,
};
use crate::files::wide_path;
use crate::runtime::runtime;
use crate::storage::queue::{HostFile, MEMORY_SOURCE, QueueEngine, Read, Source, StatusEntries};
use crate::storage::{MAX_QUEUES, MAX_STATUS_ENTRIES};

/// `IDStorageFactoryX`'s identifier.
pub const IID_FACTORY: Guid = Guid {
    data1: 0x6295_9d11,
    data2: 0xd45f,
    data3: 0x4884,
    data4: [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
};

/// A queue's description.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QueueDesc {
    /// File or memory requests.
    pub source_type: u64,
    /// Commands it holds.
    pub capacity: u16,
    /// Low (-1) to real-time (2).
    pub priority: i8,
    /// Its name.
    pub name: *const u8,
    /// The device, or other data.
    pub device: u64,
}

const _: () = assert!(std::mem::offset_of!(QueueDesc, device) == 0x18);

/// A request.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Request {
    /// Options ([`crate::storage::queue::SUPPORTED`]).
    pub options: u64,
    /// The destination address, or the page list.
    pub destination: u64,
    /// The offset in the first page.
    pub page_offset: u64,
    /// Destination bytes.
    pub destination_size: u32,
    /// A file object of ours, or an address.
    pub source: u64,
    /// The offset in the file.
    pub offset: u64,
    /// Source bytes.
    pub source_size: u32,
    /// Bytes zlib inflates to before `BCPack`.
    pub intermediate_size: u32,
    /// Matched by cancellation.
    pub tag: u64,
    /// Its name.
    pub name: u64,
}

const _: () = assert!(size_of::<Request>() == 0x48);
const _: () = assert!(std::mem::offset_of!(Request, source) == 0x20);
const _: () = assert!(std::mem::offset_of!(Request, source_size) == 0x30);

/// Counts open queues against [`MAX_QUEUES`].
#[derive(Debug, Default)]
pub(crate) struct QueueCount(AtomicUsize);

impl QueueCount {
    fn take(&self) -> bool {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < MAX_QUEUES).then_some(n + 1)
            })
            .is_ok()
    }

    fn give_back(&self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }

    pub(crate) fn open(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

static MISSING: RateLimited = RateLimited::new("a DirectStorage method is not implemented");

/// Live files, status arrays and queues.
pub(crate) static OBJECTS: Census = Census::new();

/// A counted object: its method table, its count, what it holds.
#[repr(C)]
pub(crate) struct Counted<T: 'static, const N: usize> {
    methods: &'static Methods<N>,
    refs: AtomicU32,
    value: T,
}

impl<T: 'static, const N: usize> Counted<T, N> {
    fn create(methods: &'static Methods<N>, value: T) -> *mut Self {
        OBJECTS.born();
        Box::into_raw(Box::new(Self {
            methods,
            refs: AtomicU32::new(1),
            value,
        }))
    }
}

/// The object behind `this`.
///
/// # Safety
///
/// `this` is an object of ours the title holds a reference to.
unsafe fn object<'a, T>(this: *const T) -> &'a T {
    // SAFETY: the caller's promise.
    unsafe { &*this }
}

unsafe extern "system" fn add_ref<T: 'static, const N: usize>(this: *const Counted<T, N>) -> u32 {
    guard("IDStorage::AddRef", 0, || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.refs.fetch_add(1, Ordering::Relaxed) + 1
    })
}

unsafe extern "system" fn release<T: 'static, const N: usize>(this: *mut Counted<T, N>) -> u32 {
    guard("IDStorage::Release", 0, || {
        // SAFETY: the title gives back a reference it holds.
        let left = unsafe { object(this) }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: made by `create` as a box; the last reference is gone.
            drop(unsafe { Box::from_raw(this) });
            OBJECTS.died();
        }
        left
    })
}

/// `QueryInterface` of objects with no further interfaces.
unsafe extern "system" fn no_interface(
    _this: *const c_void,
    _iid: *const Guid,
    out: *mut *const c_void,
) -> HRESULT {
    // SAFETY: null or room for a pointer.
    guard("IDStorage::QueryInterface", E_FAIL, || unsafe {
        write_out(out, std::ptr::null());
        E_NOINTERFACE
    })
}

extern "system" fn missing(_this: *const c_void) -> HRESULT {
    MISSING.hit();
    E_NOTIMPL
}

extern "system" fn static_ref(_this: *const c_void) -> u32 {
    1
}

/// The factory.
#[repr(C)]
pub(crate) struct Factory {
    methods: &'static Methods<16>,
}

static FACTORY: Factory = Factory {
    methods: &FACTORY_METHODS,
};

static FACTORY_METHODS: Methods<16> = Methods([
    factory_query_interface as *const (),
    static_ref as *const (),
    static_ref as *const (),
    missing as *const (),
    open_file as *const (),
    create_status_array as *const (),
    missing as *const (),
    missing as *const (),
    set_staging_buffer_size as *const (),
    missing as *const (),
    create_queue as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

/// A file object.
pub(crate) type File = Counted<Arc<HostFile>, 8>;
/// A status array object.
pub(crate) type StatusArray = Counted<Arc<StatusEntries>, 5>;
/// A queue object.
pub(crate) type Queue = Counted<QueueEngine, 12>;

static FILE_METHODS: Methods<8> = Methods([
    no_interface as *const (),
    add_ref::<Arc<HostFile>, 8> as *const (),
    release::<Arc<HostFile>, 8> as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

static STATUS_METHODS: Methods<5> = Methods([
    no_interface as *const (),
    add_ref::<Arc<StatusEntries>, 5> as *const (),
    release::<Arc<StatusEntries>, 5> as *const (),
    is_complete as *const (),
    status_result as *const (),
]);

static QUEUE_METHODS: Methods<12> = Methods([
    no_interface as *const (),
    add_ref::<QueueEngine, 12> as *const (),
    queue_release as *const (),
    enqueue_request as *const (),
    enqueue_status as *const (),
    missing as *const (),
    submit as *const (),
    missing as *const (),
    close as *const (),
    missing as *const (),
    missing as *const (),
    missing as *const (),
]);

/// `DStorageGetFactory(iid, out)`.
///
/// # Safety
///
/// `iid` is null or readable; `out` null or writable.
pub(crate) unsafe extern "system" fn d_storage_get_factory(
    iid: *const Guid,
    out: *mut *const Factory,
) -> HRESULT {
    // SAFETY: the export's contract, passed on.
    guard("DStorageGetFactory", E_FAIL, || unsafe {
        factory_query_interface(&raw const FACTORY, iid, out)
    })
}

unsafe extern "system" fn factory_query_interface(
    _this: *const Factory,
    iid: *const Guid,
    out: *mut *const Factory,
) -> HRESULT {
    guard("IDStorageFactory::QueryInterface", E_FAIL, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the method's contract.
        let wanted = unsafe { read_in(iid) };
        let ours = wanted.is_some_and(|iid| iid == IID_FACTORY || iid == IID_IUNKNOWN);
        let pointer = if ours {
            &raw const FACTORY
        } else {
            std::ptr::null()
        };
        // SAFETY: checked non-null.
        unsafe { write_out(out, pointer) };
        if ours {
            S_OK
        } else {
            tracing::warn!(iid = ?wanted, "DirectStorage factory: unknown interface");
            E_NOINTERFACE
        }
    })
}

unsafe extern "system" fn open_file(
    _this: *const Factory,
    path: *const u16,
    _iid: *const Guid,
    out: *mut *mut File,
) -> HRESULT {
    guard("IDStorageFactory::OpenFile", E_FAIL, || {
        if path.is_null() || out.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes a NUL-terminated path.
        let title = unsafe { TitleStr::wide(path) };
        let host = match wide_path(runtime(), title, false) {
            Ok(host) => host,
            Err(error) => return from_win32(error.win32()),
        };
        // SAFETY: a NUL-terminated host path.
        let raw = unsafe {
            CreateFileW(
                host.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            )
        };
        if raw == INVALID_HANDLE_VALUE {
            return from_win32(last_error());
        }
        // SAFETY: a handle just opened, owned by no one else.
        let file = Arc::new(HostFile(unsafe { OwnedHandle::from_raw_handle(raw) }));
        // SAFETY: checked non-null.
        unsafe { write_out(out, File::create(&FILE_METHODS, file)) };
        S_OK
    })
}

unsafe extern "system" fn create_status_array(
    _this: *const Factory,
    capacity: u32,
    _name: *const u8,
    _iid: *const Guid,
    out: *mut *mut StatusArray,
) -> HRESULT {
    guard("IDStorageFactory::CreateStatusArray", E_FAIL, || {
        if out.is_null() || capacity == 0 || capacity > MAX_STATUS_ENTRIES {
            return E_INVALIDARG;
        }
        let entries = Arc::new(StatusEntries::new(capacity));
        // SAFETY: checked non-null.
        unsafe { write_out(out, StatusArray::create(&STATUS_METHODS, entries)) };
        S_OK
    })
}

extern "system" fn set_staging_buffer_size(_this: *const Factory, size: u32) -> HRESULT {
    guard("IDStorageFactory::SetStagingBufferSize", E_FAIL, || {
        runtime().storage().set_staging(u64::from(size));
        S_OK
    })
}

unsafe extern "system" fn create_queue(
    _this: *const Factory,
    desc: *const QueueDesc,
    _iid: *const Guid,
    out: *mut *mut Queue,
) -> HRESULT {
    guard("IDStorageFactory::CreateQueue", E_FAIL, || {
        // SAFETY: the title passes a description, or null.
        let Some(desc) = (unsafe { read_in(desc) }) else {
            return E_INVALIDARG;
        };
        if out.is_null() {
            return E_INVALIDARG;
        }
        let storage = runtime().storage();
        if !storage.queues.take() {
            return E_OUTOFMEMORY;
        }
        let Ok(engine) = QueueEngine::new(Arc::clone(storage), usize::from(desc.capacity)) else {
            storage.queues.give_back();
            return E_OUTOFMEMORY;
        };
        tracing::debug!(
            capacity = desc.capacity,
            priority = desc.priority,
            "DirectStorage queue"
        );
        // SAFETY: checked non-null.
        unsafe { write_out(out, Queue::create(&QUEUE_METHODS, engine)) };
        S_OK
    })
}

unsafe extern "system" fn is_complete(this: *const StatusArray, index: u32) -> CBool {
    guard("IDStorageStatusArray::IsComplete", C_FALSE, || {
        // SAFETY: the title holds a reference.
        c_bool(unsafe { object(this) }.value.get(index) != Some(E_PENDING))
    })
}

unsafe extern "system" fn status_result(this: *const StatusArray, index: u32) -> HRESULT {
    guard("IDStorageStatusArray::GetHResult", E_FAIL, || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }
            .value
            .get(index)
            .unwrap_or(E_INVALIDARG)
    })
}

/// The request `request` describes, with its file held.
///
/// # Safety
///
/// `request.source` is a file object of ours the title holds, unless the
/// request reads memory.
unsafe fn read_of(request: &Request) -> Option<Read> {
    let source = if request.options & MEMORY_SOURCE != 0 {
        Source::Memory(request.source)
    } else {
        let file = request.source as *const File;
        if file.is_null() {
            return None;
        }
        // SAFETY: the caller's promise.
        let file = unsafe { object(file) };
        if !std::ptr::eq(file.methods, &raw const FILE_METHODS) {
            return None;
        }
        Source::File(Arc::clone(&file.value), request.offset)
    };
    Some(Read {
        options: request.options,
        destination: request.destination,
        page_offset: request.page_offset,
        destination_size: request.destination_size,
        source,
        source_size: request.source_size,
        intermediate_size: request.intermediate_size,
    })
}

static BAD_REQUEST: RateLimited =
    RateLimited::new("a DirectStorage request names no file of ours; dropped");

unsafe extern "system" fn enqueue_request(this: *const Queue, request: *const Request) {
    guard("IDStorageQueue::EnqueueRequest", (), || {
        // SAFETY: the title passes a request, or null.
        let Some(request) = (unsafe { read_in(request) }) else {
            return;
        };
        // SAFETY: a file source is a file object the title holds.
        match unsafe { read_of(&request) } {
            // SAFETY: the title holds a reference to the queue.
            Some(read) => unsafe { object(this) }.value.enqueue_read(read),
            None => BAD_REQUEST.hit(),
        }
    });
}

unsafe extern "system" fn enqueue_status(
    this: *const Queue,
    array: *const StatusArray,
    index: u32,
) {
    guard("IDStorageQueue::EnqueueStatus", (), || {
        if array.is_null() {
            return;
        }
        // SAFETY: a status array the title holds.
        let entries = Arc::clone(&unsafe { object(array) }.value);
        // SAFETY: the title holds a reference to the queue.
        unsafe { object(this) }.value.enqueue_status(entries, index);
    });
}

unsafe extern "system" fn submit(this: *const Queue) {
    guard("IDStorageQueue::Submit", (), || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.value.submit();
    });
}

unsafe extern "system" fn close(this: *const Queue) {
    guard("IDStorageQueue::Close", (), || {
        // SAFETY: the title holds a reference.
        unsafe { object(this) }.value.close();
    });
}

unsafe extern "system" fn queue_release(this: *mut Queue) -> u32 {
    guard("IDStorageQueue::Release", 0, || {
        // SAFETY: the title gives back a reference it holds.
        let left = unsafe { release(this) };
        if left == 0 {
            runtime().storage().queues.give_back();
        }
        left
    })
}

#[cfg(test)]
#[path = "objects_tests.rs"]
mod tests;
