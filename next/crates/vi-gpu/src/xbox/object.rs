//! What every D3D12.X object the title holds starts with, and how its
//! lifetime works.
//!
//! **The console's contract.** An object is a pointer to a function table
//! pointer, followed by bookkeeping bits and a reference count (the title's
//! inlined code reads these offsets). Tables start with `IUnknown`'s three
//! methods, then `ID3D12Object`'s four (private data and name), then the
//! interface's own. `AddRef` and `Release` return the new count; the last
//! `Release` destroys the object.
//!
//! **What we do.** [`Object<T>`] is that header followed by our body `T`,
//! boxed; the title holds the box's address. The last `Release` drops the
//! box, and the body's fields release what they own (host COM objects by
//! RAII). Every slot of every table is filled: a method we have not
//! written logs its offset once and fails with `E_NOTIMPL`, so a run
//! shows what to write next instead of jumping through a null pointer.
//! Every method runs behind [`guard`]: nothing unwinds into title code.
//! With `PVI_FRAME_TIMING` set, the guard also times each method by where
//! it is called from into [`METHOD_TIMES`] (`vi_core::timing`).
//!
//! **Unknown.** Private data (slots 3-5) is not kept yet: those slots log
//! and fail. Names (slot 6) are accepted and logged at `debug`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU32, Ordering};

use vi_core::timing::{CallKey, Calls};
use windows::core::GUID;

use crate::xbox::CONSOLE;

/// An `HRESULT` as the title sees it.
pub(crate) type Hresult = i32;

/// Success.
pub(crate) const S_OK: Hresult = 0;
/// Success, nothing made (asked only whether it would succeed).
pub(crate) const S_FALSE: Hresult = 1;
/// `E_NOTIMPL`.
pub(crate) const E_NOTIMPL: Hresult = hr(0x8000_4001);
/// `E_NOINTERFACE`.
pub(crate) const E_NOINTERFACE: Hresult = hr(0x8000_4002);
/// `E_POINTER`.
pub(crate) const E_POINTER: Hresult = hr(0x8000_4003);
/// `E_UNEXPECTED`: what a method that panicked returns.
pub(crate) const E_UNEXPECTED: Hresult = hr(0x8000_FFFF);
/// `E_INVALIDARG`.
pub(crate) const E_INVALIDARG: Hresult = hr(0x8007_0057);
/// `E_OUTOFMEMORY`.
pub(crate) const E_OUTOFMEMORY: Hresult = hr(0x8007_000E);

/// An `HRESULT` from its documented bit pattern.
const fn hr(bits: u32) -> Hresult {
    i32::from_ne_bytes(bits.to_ne_bytes())
}

/// How many slots every table has: more than any interface we know, so a
/// method a newer title calls logs instead of running off the table.
pub(crate) const TABLE_SLOTS: usize = 160;

/// A function table.
#[repr(transparent)]
pub(crate) struct Table(pub(crate) [*const (); TABLE_SLOTS]);

// SAFETY: a table holds code addresses only and is never written after
// it is built.
unsafe impl Sync for Table {}

/// The kinds of object, for logs and the reported-slot bitmap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    /// The device.
    Device = 0,
    /// A fence.
    Fence = 1,
    /// A command queue.
    Queue = 2,
    /// A command allocator.
    Allocator = 3,
    /// A command list.
    List = 4,
    /// A memory heap.
    Heap = 5,
    /// A resource.
    Resource = 6,
    /// A descriptor heap.
    DescriptorHeap = 7,
    /// A root signature.
    RootSignature = 8,
    /// A pipeline state.
    Pipeline = 9,
    /// A DXGI device, adapter, factory or output.
    Dxgi = 10,
    /// A command signature.
    CommandSignature = 11,
    /// A query heap.
    QueryHeap = 12,
}

/// How many kinds there are.
pub(crate) const KINDS: usize = 13;

const KIND_NAMES: [&str; KINDS] = [
    "device",
    "fence",
    "queue",
    "allocator",
    "list",
    "heap",
    "resource",
    "descriptor heap",
    "root signature",
    "pipeline",
    "DXGI object",
    "command signature",
    "query heap",
];

/// The header the title's code reads.
#[repr(C)]
pub(crate) struct Header {
    functions: *const *const (),
    /// Device index (bits 0-2) and bookkeeping bits; all zero.
    bits: u32,
    refs: AtomicU32,
}

const _: () = assert!(size_of::<Header>() == 16);

/// A pointer to an object as the title passes it.
pub(crate) type This = *mut Header;

/// The header followed by our body.
#[repr(C)]
pub(crate) struct Object<T> {
    header: Header,
    pub(crate) body: T,
}

impl<T> Object<T> {
    /// A boxed object with one reference, handed to the title as its
    /// address. The box is given back to Rust by the last `Release`.
    pub(crate) fn hand_out(table: &'static Table, body: T) -> This {
        let object = Box::new(Self {
            header: Header {
                functions: table.0.as_ptr(),
                bits: 0,
                refs: AtomicU32::new(1),
            },
            body,
        });
        CONSOLE.live_objects.fetch_add(1, Ordering::Relaxed);
        Box::into_raw(object).cast()
    }

    /// The object at `this`.
    ///
    /// # Safety
    /// `this` is non-null and was made by [`Object::<T>::hand_out`] and not
    /// yet destroyed.
    pub(crate) unsafe fn get<'a>(this: This) -> &'a Self {
        // SAFETY: promised by the caller.
        unsafe { &*this.cast::<Self>() }
    }

    /// Destroys the object at `this`.
    ///
    /// # Safety
    /// As [`Object::get`], and nothing uses `this` afterwards.
    pub(crate) unsafe fn destroy(this: This) {
        // SAFETY: promised by the caller: the box made by `hand_out`.
        drop(unsafe { Box::from_raw(this.cast::<Self>()) });
        CONSOLE.live_objects.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The reference count of the object at `this`.
///
/// # Safety
/// `this` is a live object of ours.
unsafe fn refs<'a>(this: This) -> &'a AtomicU32 {
    // SAFETY: promised by the caller; the header is at the start.
    unsafe { &(*this).refs }
}

/// `IUnknown::AddRef` for every object.
pub(crate) extern "system" fn add_ref(this: This) -> u32 {
    guard(0, || {
        if this.is_null() {
            return 0;
        }
        // SAFETY: the title passes one of our live objects.
        unsafe { refs(this) }.fetch_add(1, Ordering::Relaxed) + 1
    })
}

/// Takes one reference; true when it was the last (the caller destroys).
///
/// # Safety
/// `this` is a live object of ours.
pub(crate) unsafe fn drop_ref(this: This) -> (u32, bool) {
    // SAFETY: promised by the caller.
    let count = unsafe { refs(this) };
    match count.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) {
        Ok(1) => (0, true),
        Ok(n) => (n - 1, false),
        Err(_) => (0, false),
    }
}

/// The reference count of the object at `this` now.
///
/// # Safety
/// `this` is an allocated object of ours.
pub(crate) unsafe fn ref_count(this: This) -> u32 {
    // SAFETY: promised by the caller.
    unsafe { refs(this) }.load(Ordering::Acquire)
}

/// `IUnknown::Release` for objects of body `T` with nothing to do but
/// drop.
pub(crate) extern "system" fn release<T>(this: This) -> u32 {
    guard(0, || {
        if this.is_null() {
            return 0;
        }
        // SAFETY: the title passes one of our live objects of body `T`.
        let (left, last) = unsafe { drop_ref(this) };
        if last {
            // SAFETY: that was the last reference; nothing uses it now.
            unsafe { Object::<T>::destroy(this) };
        }
        left
    })
}

/// Calls `this`'s own `Release` (slot 2), as the title would.
///
/// # Safety
/// `this` is a live object of ours holding a reference the caller gives
/// up.
pub(crate) unsafe fn release_through_table(this: This) -> u32 {
    // SAFETY: promised by the caller: a live object, whose header starts
    // with its table.
    let table = unsafe { (*this).functions };
    // SAFETY: every table has slot 2, `Release`.
    let function = unsafe { table.wrapping_add(2).read() };
    // SAFETY: slot 2 of every table is `extern "system" fn(This) -> u32`.
    let release: extern "system" fn(This) -> u32 = unsafe { core::mem::transmute(function) };
    release(this)
}

/// A reference to another object of ours, taken when made and given back
/// through the object's own `Release` when dropped.
#[derive(Debug)]
pub(crate) struct Held(This);

// SAFETY: reference counts are atomic and our objects' methods are safe to
// call from any thread; the value holds nothing else.
unsafe impl Send for Held {}
// SAFETY: as above.
unsafe impl Sync for Held {}

impl Held {
    /// A new reference to the live object `this`.
    pub(crate) fn new(this: This) -> Self {
        add_ref(this);
        Self(this)
    }

    /// The object.
    pub(crate) fn this(&self) -> This {
        self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: the reference `new` took, given back once.
        unsafe { release_through_table(self.0) };
    }
}

/// Hands `found` out through `out` with a new reference, or writes null
/// and returns `E_NOINTERFACE`.
pub(crate) fn answer(kind: Kind, iid: *const GUID, found: Option<This>, out: *mut This) -> Hresult {
    if out.is_null() {
        return E_POINTER;
    }
    if let Some(object) = found {
        add_ref(object);
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(object) };
        return S_OK;
    }
    // SAFETY: the title passes an interface id or null.
    let asked = unsafe { iid.as_ref() }.copied().unwrap_or_default();
    tracing::warn!(object = KIND_NAMES[kind as usize], iid = ?asked, "unknown interface");
    // SAFETY: checked non-null.
    unsafe { out.write(core::ptr::null_mut()) };
    E_NOINTERFACE
}

/// Whether `iid` is `IUnknown` or one of `known`.
pub(crate) fn is(iid: *const GUID, known: &[GUID]) -> bool {
    // SAFETY: the title passes an interface id or null.
    unsafe { iid.as_ref() }.is_some_and(|i| {
        *i == <windows::core::IUnknown as windows::core::Interface>::IID || known.contains(i)
    })
}

/// `ID3D12Object::SetName`: names reach our log only.
pub(crate) extern "system" fn set_name(this: This, name: *const u16) -> Hresult {
    guard(E_UNEXPECTED, || {
        tracing::debug!(object = ?this, named = !name.is_null(), "named");
        S_OK
    })
}

/// Slots of [`METHOD_TIMES`]: more than the places [`guard`] is called
/// from.
pub const METHOD_SLOTS: usize = 256;

/// Every guarded method's calls and time, by the file and line that
/// calls the guard, while timing is on.
pub static METHOD_TIMES: Calls<METHOD_SLOTS> = Calls::new();

/// Runs a method's `body`; a panic becomes `failure` and never unwinds
/// into the title (logged, rate-limited). Timed by its caller's place
/// while timing is on.
#[track_caller]
pub(crate) fn guard<R>(failure: R, body: impl FnOnce() -> R) -> R {
    let at = std::panic::Location::caller();
    let key = CallKey {
        name: at.file(),
        line: at.line(),
    };
    METHOD_TIMES.time(key, || {
        catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|_| {
            if let Some(count) = CONSOLE.panicked.tick() {
                tracing::error!(count, "{}", CONSOLE.panicked.message());
            }
            failure
        })
    })
}

/// A slot we have not written: logs once per kind and slot, with the
/// first argument registers, and fails. Wrong for a method that returns
/// something other than an `HRESULT`, which it then returns garbage for.
extern "system" fn missing<const KIND: usize, const SLOT: usize>(
    this: This,
    second: usize,
    third: usize,
) -> Hresult {
    guard(E_NOTIMPL, || {
        if !CONSOLE.reported[KIND][SLOT].swap(true, Ordering::Relaxed) {
            tracing::warn!(
                object = KIND_NAMES[KIND],
                slot = format_args!("{:#x}", SLOT * 8),
                args = format_args!("{this:?} {second:#x} {third:#x}"),
                "D3D12.X method not implemented"
            );
        }
        E_NOTIMPL
    })
}

macro_rules! missing_slots {
    ($kind:ident; $($slot:literal)*) => { [$(missing::<$kind, $slot> as *const ()),*] };
}

/// A table of `kind` whose every slot logs and fails, except `AddRef`;
/// callers fill in what they implement.
pub(crate) const fn missing_table<const KIND: usize>() -> [*const (); TABLE_SLOTS] {
    let mut table = missing_slots!(KIND;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
        32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60
        61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89
        90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113
        114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
        136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157
        158 159
    );
    table[1] = add_ref as *const ();
    table[6] = set_name as *const ();
    table
}

/// Reads slot `offset / 8` of `this`'s table as `F`; for tests that call
/// through the table as the title does.
///
/// # Safety
/// `this` is a live object of ours and `F` is the slot's signature.
#[cfg(test)]
pub(crate) unsafe fn slot<F: Copy>(this: This, offset: usize) -> F {
    // SAFETY: promised by the caller.
    let table = unsafe { (*this).functions };
    // SAFETY: tables have TABLE_SLOTS slots; the caller names one.
    let function = unsafe { table.wrapping_add(offset / 8).read() };
    assert_eq!(size_of::<F>(), size_of::<*const ()>());
    // SAFETY: promised by the caller: the slot holds an `F`.
    unsafe { core::mem::transmute_copy(&function) }
}
