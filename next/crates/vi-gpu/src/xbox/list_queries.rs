//! Queries on a list: `BeginQuery` (0xe0), `EndQuery` (0xe8) and
//! `ResolveQueryData` (0xf0), as on PC (before the slots the newer layout
//! moves).
//!
//! **What we do.** Each runs on the host list over the query heap's host
//! heap (`crate::xbox::query`), and a resolve writes the results into the
//! destination buffer's home, which is the title's memory, where the title
//! reads them. What D3D12 refuses, which removes the device, is dropped
//! and counted instead: a query type the heap's type does not hold, a
//! timestamp begun, an index or range past the heap, a heap with no host
//! heap, and a resolve into a buffer whose home is a copy (the title would
//! not see the results), past its buffer, or not at 8 bytes.
//!
//! **Unknown.** Whether the console's query results have the PC's layout
//! (8 bytes a result, D3D12's pipeline statistics); they are taken so.

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_QUERY_DATA_PIPELINE_STATISTICS, D3D12_QUERY_TYPE, D3D12_RESOURCE_STATE_COPY_DEST,
    ID3D12QueryHeap,
};

use crate::xbox::list::with_recording;
use crate::xbox::object::{This, guard};
use crate::xbox::query;
use crate::xbox::resource;

/// D3D12's query heap types: occlusion, timestamp, pipeline statistics.
const OCCLUSION_HEAP: u32 = 0;
const TIMESTAMP_HEAP: u32 = 1;
const STATISTICS_HEAP: u32 = 2;
/// D3D12's query types.
const OCCLUSION: u32 = 0;
const BINARY_OCCLUSION: u32 = 1;
const TIMESTAMP: u32 = 2;
const STATISTICS: u32 = 3;

/// A query the host refuses was dropped.
static DROPPED: RateLimited = RateLimited::new("a query the host refuses was dropped");

/// Whether a heap of type `heap` holds queries of type `kind`.
#[must_use]
pub(crate) fn holds(heap: u32, kind: u32) -> bool {
    matches!(
        (heap, kind),
        (OCCLUSION_HEAP, OCCLUSION | BINARY_OCCLUSION)
            | (TIMESTAMP_HEAP, TIMESTAMP)
            | (STATISTICS_HEAP, STATISTICS)
    )
}

/// The bytes one result of a query of type `kind` takes.
#[must_use]
pub(crate) fn result_bytes(kind: u32) -> u64 {
    if kind == STATISTICS {
        size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>() as u64
    } else {
        8
    }
}

/// The host heap of title heap `heap` and `kind`, when the heap holds
/// queries of that type and `first..first + count` lies in it.
fn host_heap(heap: This, kind: u32, first: u32, count: u32) -> Option<ID3D12QueryHeap> {
    if heap.is_null() {
        return None;
    }
    // SAFETY: the title passes a live query heap of ours.
    let heap = unsafe { query::body(heap) };
    let (heap_kind, size) = heap.shape();
    let inside = first.checked_add(count).is_some_and(|end| end <= size);
    (holds(heap_kind, kind) && inside).then(|| heap.host().cloned())?
}

/// Logs a dropped query.
fn drop_query(what: &'static str) {
    if let Some(count) = DROPPED.tick() {
        tracing::warn!(what, count, "{}", DROPPED.message());
    }
}

/// `BeginQuery(heap, type, index)`.
extern "system" fn begin(this: This, heap: This, kind: u32, index: u32) {
    guard((), || {
        let Some(host) = host_heap(heap, kind, index, 1).filter(|_| kind != TIMESTAMP) else {
            drop_query("begin");
            return;
        };
        with_recording(this, |recording, _| {
            // SAFETY: a query of the heap's type inside it, on an open list.
            unsafe {
                recording
                    .list()
                    .BeginQuery(&host, D3D12_QUERY_TYPE(kind.cast_signed()), index);
            };
        });
    });
}

/// `EndQuery(heap, type, index)`.
extern "system" fn end(this: This, heap: This, kind: u32, index: u32) {
    guard((), || {
        let Some(host) = host_heap(heap, kind, index, 1) else {
            drop_query("end");
            return;
        };
        // SAFETY: checked live by `host_heap`.
        unsafe { query::body(heap) }.note_ended(index);
        with_recording(this, |recording, _| {
            // SAFETY: as in `begin`.
            unsafe {
                recording
                    .list()
                    .EndQuery(&host, D3D12_QUERY_TYPE(kind.cast_signed()), index);
            };
        });
    });
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`.
extern "system" fn resolve(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    guard((), || {
        let host = host_heap(heap, kind, first, count);
        let home = (!buffer.is_null()).then(|| {
            // SAFETY: the title passes a live resource of ours.
            let key = unsafe { resource::resource(buffer) }.key();
            // SAFETY: called from list methods with the live list the
            // title passes.
            let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
            gpu.resources().buffer(key)
        });
        let bytes = result_bytes(kind) * u64::from(count);
        let fits = |h: &crate::buffer::BufferHome| {
            h.is_zero_copy()
                && offset.is_multiple_of(8)
                && offset
                    .checked_add(bytes)
                    .is_some_and(|end| end <= h.bytes())
        };
        let (Some(host), Some(home)) = (host, home.flatten().filter(fits)) else {
            drop_query("resolve");
            return;
        };
        // SAFETY: checked live by `host_heap`.
        let ended = unsafe { query::body(heap) };
        let runs = ended_runs(first, count, |index| ended.was_ended(index));
        with_recording(this, |recording, draw| {
            let after = draw.buffers.require(
                recording.list(),
                home.resource(),
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            for (start, run) in runs.into_iter().flatten() {
                let at = home.offset() + offset + result_bytes(kind) * u64::from(start - first);
                // SAFETY: results of queries inside the heap, each ended,
                // into a live buffer they fit in, at 8 bytes, on an open
                // list.
                unsafe {
                    recording.list().ResolveQueryData(
                        &host,
                        D3D12_QUERY_TYPE(kind.cast_signed()),
                        start,
                        run,
                        home.resource(),
                        at,
                    );
                }
            }
            after.record(recording.list());
        });
    });
}

/// The most runs one resolve is split into; queries past them are not
/// resolved.
const MAX_RUNS: usize = 16;

/// The runs `(first, count)` of queries in `first..first + count` that
/// were ever `ended`, in order, at most [`MAX_RUNS`]: D3D12 refuses to
/// resolve a query never ended. The results of the others stay as the
/// title's memory holds them.
pub(crate) fn ended_runs(
    first: u32,
    count: u32,
    ended: impl Fn(u32) -> bool,
) -> [Option<(u32, u32)>; MAX_RUNS] {
    let mut runs = [None; MAX_RUNS];
    let mut n = 0;
    let mut open: Option<(u32, u32)> = None;
    for index in first..first.saturating_add(count) {
        match (ended(index), open) {
            (true, Some((start, len))) => open = Some((start, len + 1)),
            (true, None) => open = Some((index, 1)),
            (false, Some(run)) => {
                if n < MAX_RUNS {
                    runs[n] = Some(run);
                    n += 1;
                }
                open = None;
            }
            (false, None) => {}
        }
    }
    if let Some(run) = open.filter(|_| n < MAX_RUNS) {
        runs[n] = Some(run);
    }
    runs
}

/// Fills `table` with the list methods of this module.
pub(crate) const fn fill(table: &mut [*const (); crate::xbox::object::TABLE_SLOTS]) {
    table[28] = begin as *const (); // 0xe0
    table[29] = end as *const (); // 0xe8
    table[30] = resolve as *const (); // 0xf0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heaps_hold_only_their_own_query_types() {
        assert!(holds(OCCLUSION_HEAP, OCCLUSION) && holds(OCCLUSION_HEAP, BINARY_OCCLUSION));
        assert!(holds(TIMESTAMP_HEAP, TIMESTAMP) && !holds(TIMESTAMP_HEAP, OCCLUSION));
        assert!(holds(STATISTICS_HEAP, STATISTICS) && !holds(OCCLUSION_HEAP, STATISTICS));
        assert_eq!((result_bytes(TIMESTAMP), result_bytes(STATISTICS)), (8, 88));
    }

    #[test]
    fn only_queries_ever_ended_are_resolved_in_runs() {
        let ended = |i: u32| matches!(i, 2..=4 | 7 | 9);
        let runs = ended_runs(0, 10, ended);
        assert_eq!(
            &runs[..4],
            &[Some((2, 3)), Some((7, 1)), Some((9, 1)), None]
        );
        assert_eq!(ended_runs(5, 2, ended)[0], None, "none ended");
        let every = ended_runs(0, 1000, |i| i % 2 == 0);
        assert!(every.iter().all(Option::is_some), "at most the ceiling");
    }

    #[test]
    fn timestamps_are_resolved_into_the_titles_buffer() {
        type CreateHeap = extern "system" fn(
            This,
            *const [u32; 3],
            *const windows::core::GUID,
            *mut This,
        ) -> crate::xbox::object::Hresult;
        type Query = extern "system" fn(This, This, u32, u32);
        type Resolve = extern "system" fn(This, This, u32, u32, u32, This, u64);
        type Execute = extern "system" fn(This, u32, *const This);
        type Signal = extern "system" fn(This, This, u64) -> crate::xbox::object::Hresult;
        use crate::xbox::object::S_OK;
        use crate::xbox::resource::tests::{committed_buffer, title_bytes, wait_fence};
        use crate::xbox::testing::{Status, device, iid, method, release, serial};
        let _serial = serial();
        let Some(device) = device() else {
            return;
        };
        let (desc, mut heap) = ([TIMESTAMP_HEAP, 2, 0], core::ptr::null_mut());
        let heap_iid = iid::<ID3D12QueryHeap>();
        let made = method::<CreateHeap>(device, 0x138)(
            device,
            &raw const desc,
            &raw const heap_iid,
            &raw mut heap,
        );
        assert_eq!(made, S_OK);
        let results = committed_buffer(device, 256);
        // SAFETY: a live resource of the test's.
        let at = unsafe { resource::resource(results) }.address();
        title_bytes(at, 32).fill(0);
        let (queue, allocator, list, fence) = crate::xbox::queue::tests::objects(device);
        let end = method::<Query>(list, 0xe8);
        end(list, heap, TIMESTAMP, 0);
        end(list, heap, TIMESTAMP, 1);
        method::<Query>(list, 0xe0)(list, heap, TIMESTAMP, 0);
        let resolve = method::<Resolve>(list, 0xf0);
        resolve(list, heap, TIMESTAMP, 0, 2, results, 8);
        resolve(list, heap, TIMESTAMP, 1, 2, results, 8);
        assert_eq!(method::<Status>(list, 0x48)(list), S_OK);
        method::<Execute>(queue, 0x50)(queue, 1, &raw const list);
        assert_eq!(method::<Signal>(queue, 0x80)(queue, fence, 1), S_OK);
        wait_fence(fence, 1);
        let word =
            |offset: u64| u64::from_le_bytes(title_bytes(at + offset, 8).try_into().unwrap());
        assert_eq!(word(0), 0, "nothing before the offset");
        assert!(
            word(8) > 0 && word(16) >= word(8),
            "two timestamps in order"
        );
        for object in [list, allocator, fence, queue, results, heap] {
            release(object, 1);
        }
        release(device, 1);
    }
}
