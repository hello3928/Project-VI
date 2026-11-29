//! D3D12.X query heaps.
//!
//! **The console's contract.** `CreateQueryHeap(desc, iid, out)` (device
//! 0x138) takes PC's description, `{type, count, nodes}`, with PC's query
//! heap types (occlusion 0, timestamp 1, pipeline statistics 2, ...), and
//! hands out an `ID3D12QueryHeap`, which has no methods of its own past
//! `ID3D12DeviceChild`.
//!
//! **What we do.** The heap is a host query heap of the same type and
//! count, made with it, so lists can run the title's queries on the host.
//! A type or count the host refuses gives a heap with no host heap
//! (logged once): the title still gets its object, and queries on it are
//! dropped.
//!
//! The lists' query methods are `crate::xbox::list_queries`.

use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE, ID3D12DeviceChild, ID3D12Object, ID3D12Pageable,
    ID3D12QueryHeap,
};
use windows::core::{GUID, Interface};

use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table, This, guard,
};

/// Every interface a query heap answers to.
const QUERY_HEAP_IIDS: [GUID; 4] = [
    ID3D12QueryHeap::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// A query heap's description, laid out as D3D12's.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct QueryHeapDesc {
    kind: u32,
    count: u32,
    nodes: u32,
}

/// A query heap's body.
pub(crate) struct QueryHeapBody {
    host: Option<ID3D12QueryHeap>,
    desc: QueryHeapDesc,
    /// One bit per query: ended on some list (D3D12 refuses to resolve a
    /// query never ended).
    ended: Box<[AtomicU64]>,
    device: DeviceRef,
}

impl QueryHeapBody {
    /// The host heap, if the host made one.
    pub(crate) fn host(&self) -> Option<&ID3D12QueryHeap> {
        self.host.as_ref()
    }

    /// Query `index` was ended on a list.
    pub(crate) fn note_ended(&self, index: u32) {
        let at = index as usize;
        if let Some(word) = self.ended.get(at / 64) {
            word.fetch_or(1 << (at % 64), Ordering::Relaxed);
        }
    }

    /// Whether query `index` was ever ended.
    pub(crate) fn was_ended(&self, index: u32) -> bool {
        let at = index as usize;
        self.ended
            .get(at / 64)
            .is_some_and(|word| word.load(Ordering::Relaxed) & 1 << (at % 64) != 0)
    }

    /// Its type (D3D12's query heap types) and how many queries it holds.
    pub(crate) fn shape(&self) -> (u32, u32) {
        (self.desc.kind, self.desc.count)
    }
}

/// The host query heap of `desc`, or `None` when the host refuses it.
fn host_heap(device: &DeviceRef, desc: QueryHeapDesc) -> Option<ID3D12QueryHeap> {
    static REFUSED: Once = Once::new();
    let host = D3D12_QUERY_HEAP_DESC {
        Type: D3D12_QUERY_HEAP_TYPE(i32::try_from(desc.kind).ok()?),
        Count: desc.count,
        NodeMask: 0,
    };
    let mut made: Option<ID3D12QueryHeap> = None;
    // SAFETY: a plain creation; the description outlives the call.
    let result = unsafe {
        device
            .host()
            .device()
            .CreateQueryHeap(&raw const host, &raw mut made)
    };
    if let Err(error) = result {
        REFUSED.call_once(|| {
            tracing::warn!(%error, ?desc, "a query heap the host refuses; its queries are dropped");
        });
    }
    made
}

/// `CreateQueryHeap(desc, iid, out)`.
pub(crate) extern "system" fn create(
    device: This,
    desc: *const QueryHeapDesc,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }).copied() else {
            return E_INVALIDARG;
        };
        if device.is_null() || desc.count == 0 {
            return E_INVALIDARG;
        }
        if !object::is(iid, &QUERY_HEAP_IIDS) {
            return object::answer(Kind::QueryHeap, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let device = DeviceRef::new(device);
        let host = host_heap(&device, desc);
        tracing::debug!(?desc, host = host.is_some(), "query heap");
        let words = usize::try_from(desc.count.div_ceil(64)).unwrap_or(0);
        let ended = (0..words).map(|_| AtomicU64::new(0)).collect();
        let body = QueryHeapBody {
            host,
            desc,
            ended,
            device,
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(Object::hand_out(&FUNCTIONS, body)) };
        S_OK
    })
}

/// The query heap at `this`.
///
/// # Safety
/// `this` is a live query heap of ours.
pub(crate) unsafe fn body<'a>(this: This) -> &'a QueryHeapBody {
    heap(this)
}

/// The query heap at `this`.
fn heap<'a>(this: This) -> &'a QueryHeapBody {
    // SAFETY: called from heap methods with the live heap the title
    // passes.
    &unsafe { Object::<QueryHeapBody>::get(this) }.body
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &QUERY_HEAP_IIDS).then_some(this);
        object::answer(Kind::QueryHeap, iid, found, out)
    })
}

extern "system" fn get_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || answer_device(&heap(this).device, iid, out))
}

/// `IUnknown` 0-2, `ID3D12Object` 3-6, `ID3D12DeviceChild` 7.
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::QueryHeap as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<QueryHeapBody> as *const ();
    f[7] = get_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox::live_objects;
    use crate::xbox::testing::{device, iid, method, release, serial};

    type Create = extern "system" fn(This, *const QueryHeapDesc, *const GUID, *mut This) -> Hresult;

    fn create_heap(device: This, kind: u32, count: u32) -> (Hresult, This) {
        let desc = QueryHeapDesc {
            kind,
            count,
            nodes: 0,
        };
        let mut out = core::ptr::null_mut();
        let made = method::<Create>(device, 0x138)(
            device,
            &raw const desc,
            &iid::<ID3D12QueryHeap>(),
            &raw mut out,
        );
        (made, out)
    }

    #[test]
    fn a_timestamp_heap_has_a_host_heap_and_an_unknown_type_has_none() {
        let _serial = serial();
        let before = live_objects();
        let Some(device) = device() else {
            return;
        };
        let (made, timestamps) = create_heap(device, 1, 64);
        assert_eq!(made, S_OK);
        assert!(heap(timestamps).host().is_some());
        let (made, unknown) = create_heap(device, 0x7F, 4);
        assert_eq!(made, S_OK, "the title still gets its heap");
        assert!(heap(unknown).host().is_none());
        assert_eq!(create_heap(device, 1, 0).0, E_INVALIDARG);
        release(unknown, 1);
        release(timestamps, 1);
        release(device, 1);
        assert_eq!(live_objects(), before);
    }
}
