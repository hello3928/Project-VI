//! The console list commands that write and wait on memory, and its
//! enhanced barriers.
//!
//! **The console's contract.** In Grand Theft Auto VI's newer list layout
//! (as the old runtime found it, `crates/pvi-gpu/src/list.rs`):
//! `WriteBottomOfPipe32(address, value, flush, flags)` (0x238) and its
//! 64-bit form (0x240) write a value once the work before them is done;
//! the 64-bit form's flag 1 writes the GPU timestamp instead, flag 2 the
//! system timestamp. `Wait32BitValueX(address, comparison, reference,
//! mask, flags)` (0x248) and `Wait64BitValueX(address, comparison,
//! reference, flags)` (0x250) make the GPU wait until the memory compares
//! true. `Barrier(group count, groups)` (0x490) takes enhanced barrier
//! groups of 16 bytes `(type, count, barriers)`.
//!
//! **What we do.** A 64-bit write to a fence's value (the address
//! `GetGpuAddress` hands out) is that fence's signal, which the list's
//! queue makes after the list (`crate::xbox::queue`). A write into a
//! title buffer that lives in title memory
//! (a section home) is a host `WriteBufferImmediate` at the bottom of the
//! pipe, one per 32-bit word, its buffer in the copy destination state
//! that command needs (`crate::xbox::buffer_states`), so CPU and GPU see it where the console
//! would. Anything else (memory no buffer resource holds, or a buffer
//! with a copied home) is written by the CPU when the command is
//! recorded, which is early, counted. Timestamps are the system time in
//! 100 ns units. Barrier groups are one unordered access barrier on every
//! resource: textures are moved by the list's own state table and buffers
//! stay common, so only the ordering matters.
//!
//! **Not done yet.** Waits on memory: the host has no GPU-side wait on a
//! memory value, and a list cannot be held back until one holds; they are
//! dropped and counted. Host queues still run each queue's work in order,
//! and fences order queues.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATE_COPY_DEST,
};

use crate::buffer::BufferHome;
use crate::xbox::list::with_recording;
use crate::xbox::list_commands::every_resource;
use crate::xbox::object::{This, guard};

/// The 64-bit write's flag for the GPU timestamp.
const GPU_TIMESTAMP: u32 = 1;
/// Its flag for the system timestamp.
const SYSTEM_TIMESTAMP: u32 = 2;

/// Writes the CPU made at record time, for want of a GPU home.
static EARLY_WRITES: AtomicU64 = AtomicU64::new(0);
/// Waits on memory dropped.
static DROPPED_WAITS: AtomicU64 = AtomicU64::new(0);

/// The system time in 100 ns units.
fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos() / 100).unwrap_or(u64::MAX))
}

/// `value`'s low `bytes` (4 or 8) as 32-bit words, low first.
fn words(value: u64, bytes: usize) -> ([u32; 2], usize) {
    debug_assert!(bytes == 4 || bytes == 8);
    let low = u32::try_from(value & 0xffff_ffff).unwrap_or(0);
    let high = u32::try_from(value >> 32).unwrap_or(0);
    ([low, high], bytes / 4)
}

/// Writes `bytes` of `value` at title address `address` for the list at
/// `this`: on the GPU when a section home holds it, else on the CPU now.
fn write(this: This, address: u64, value: u64, bytes: usize) {
    if address == 0 || !address.is_multiple_of(4) {
        return;
    }
    let (words, count) = words(value, bytes);
    if this.is_null() {
        write_now(address, &words[..count]);
        return;
    }
    let signal = crate::timing::BOTTOM_SIGNAL.start();
    if bytes == 8 && signal_fence(this, address, value) {
        return;
    }
    drop(signal);
    let _timed = crate::timing::BOTTOM_WRITE.start();
    if !write_on_gpu(this, address, &words[..count]) {
        write_now(address, &words[..count]);
    }
}

/// When title address `address` is a fence's value (`GetGpuAddress`),
/// asks for the fence to reach `value` after the list at `this`, or, past
/// the list's ceiling, sets it from the CPU now; false when no fence's
/// value is there.
fn signal_fence(this: This, address: u64, value: u64) -> bool {
    // SAFETY: called from list methods with the live list the title
    // passes.
    let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
    let Some(mirror) = gpu.fences().mirror_at(address) else {
        return false;
    };
    let fence = mirror.fence().clone();
    let asked = with_recording(this, |_, draw| draw.signal_after(mirror, value));
    if asked != Some(true) {
        // SAFETY: sets a live host fence from the CPU.
        if let Err(error) = unsafe { fence.Signal(value) } {
            tracing::debug!(%error, value, "a fence write could not set the fence");
        }
        gpu.fences().wake_at(&fence, value);
    }
    true
}

/// Records `words` written at the bottom of the pipe at title address
/// `address` on the list at `this`; false when no section home of a
/// buffer holds all of them, or the list is not open.
fn write_on_gpu(this: This, address: u64, words: &[u32]) -> bool {
    // SAFETY: called from list methods with the live list the title
    // passes.
    let gpu = unsafe { crate::xbox::list::body(this) }.device().gpu();
    let Some((key, offset)) = gpu.resources().at_address(address) else {
        return false;
    };
    let lists = crate::xbox::list::recording_lists(this);
    let Some(home) = gpu.use_buffer(key, lists) else {
        return false;
    };
    let end = offset.saturating_add(4 * words.len() as u64);
    if !matches!(home, BufferHome::Section { .. }) || end > home.bytes() {
        return false;
    }
    with_recording(this, |recording, draw| {
        let after = draw.buffers.require(
            recording.list(),
            home.resource(),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        for (at, &word) in words.iter().enumerate() {
            recording.write_when_done(home.gpu_address(offset + 4 * at as u64), word);
        }
        after.record(recording.list());
    })
    .is_some()
}

/// Writes `words` at title address `address` from the CPU.
fn write_now(address: u64, words: &[u32]) {
    let Ok(at) = usize::try_from(address) else {
        return;
    };
    let count = EARLY_WRITES.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        tracing::debug!(count, "bottom-of-pipe writes made by the CPU when recorded");
    }
    for (i, &word) in words.iter().enumerate() {
        let to: *mut u32 = core::ptr::with_exposed_provenance_mut(at + 4 * i);
        // SAFETY: the title names memory of its own for the GPU to write,
        // 4-byte aligned (checked by the caller).
        unsafe { to.write_volatile(word) };
    }
}

/// `WriteBottomOfPipe32(address, value, flush, flags)` (0x238).
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    guard((), || write(this, address, u64::from(value), 4));
}

/// `WriteBottomOfPipe64(address, value, flush, flags)` (0x240).
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    guard((), || {
        let value = match flags {
            GPU_TIMESTAMP | SYSTEM_TIMESTAMP => timestamp(),
            _ => value,
        };
        write(this, address, value, 8);
    });
}

/// Counts a dropped wait; logged at the first and every power of two.
fn dropped_wait(address: u64) {
    let count = DROPPED_WAITS.fetch_add(1, Ordering::Relaxed) + 1;
    if count.is_power_of_two() {
        tracing::debug!(
            count,
            address = format_args!("{address:#x}"),
            "waits on memory dropped"
        );
    }
}

/// `Wait32BitValueX(address, comparison, reference, mask, flags)` (0x248).
extern "system" fn wait32(
    _this: This,
    address: u64,
    _comparison: u32,
    _reference: u32,
    _mask: u32,
    _flags: u32,
) {
    guard((), || dropped_wait(address));
}

/// `Wait64BitValueX(address, comparison, reference, flags)` (0x250).
extern "system" fn wait64(
    _this: This,
    address: u64,
    _comparison: u32,
    _reference: u64,
    _flags: u32,
) {
    guard((), || dropped_wait(address));
}

/// `Barrier(group count, groups)` (0x490): one unordered access barrier
/// on every resource.
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const [u32; 4]) {
    guard((), || {
        if count == 0 {
            return;
        }
        with_recording(this, |recording, _| {
            let host = [every_resource(D3D12_RESOURCE_BARRIER_TYPE_UAV)];
            // SAFETY: a barrier on every resource, on an open host list.
            unsafe { recording.list().ResourceBarrier(&host) };
        });
    });
}

/// Fills a list's `table` with these commands (newer layout).
pub(crate) const fn fill(table: &mut [*const (); crate::xbox::object::TABLE_SLOTS]) {
    table[71] = write32 as *const (); // 0x238
    table[72] = write64 as *const (); // 0x240
    table[73] = wait32 as *const (); // 0x248
    table[74] = wait64 as *const (); // 0x250
    table[146] = barrier_groups as *const (); // 0x490
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_split_into_low_words_first() {
        assert_eq!(
            words(0x1122_3344_5566_7788, 8),
            ([0x5566_7788, 0x1122_3344], 2)
        );
        assert_eq!(words(0xAABB_CCDD, 4).1, 1);
    }

    #[test]
    fn a_fence_s_value_address_names_its_mirror_and_lists_keep_its_signals() {
        use crate::xbox::device::gpu_of;
        use crate::xbox::list_commands::{DrawState, MAX_LIST_SIGNALS};
        use crate::xbox::testing::{device, iid, method, release, serial};
        use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
        type CreateFence = extern "system" fn(
            This,
            u64,
            u32,
            *const windows::core::GUID,
            *mut This,
        ) -> crate::xbox::object::Hresult;
        type Address = extern "system" fn(This) -> u64;
        let _serial = serial();
        let Some(device) = device() else {
            return;
        };
        let mut fence = core::ptr::null_mut();
        method::<CreateFence>(device, 0x120)(device, 0, 0, &iid::<ID3D12Fence>(), &raw mut fence);
        let address = method::<Address>(fence, 0x60)(fence);
        // SAFETY: the live device the test holds.
        let fences = unsafe { gpu_of(device) }.fences();
        let mirror = fences.mirror_at(address).expect("the fence's mirror");
        assert!(fences.mirror_at(address + 8).is_none());
        let mut draw = DrawState::new();
        for value in 0..MAX_LIST_SIGNALS as u64 {
            assert!(draw.signal_after(std::sync::Arc::clone(&mirror), value));
        }
        assert!(
            !draw.signal_after(std::sync::Arc::clone(&mirror), 99),
            "full"
        );
        let taken = draw.take_signals();
        assert_eq!(taken.iter().flatten().count(), MAX_LIST_SIGNALS);
        assert!(draw.take_signals().iter().all(Option::is_none));
        drop((taken, mirror));
        release(fence, 1);
        assert!(fences.mirror_at(address).is_none(), "gone with the fence");
        release(device, 1);
    }

    #[test]
    fn a_write_to_memory_no_buffer_holds_is_made_by_the_cpu() {
        let mut memory = [0u32; 4];
        let address = memory.as_mut_ptr().expose_provenance() as u64;
        // No list: the CPU writes.
        write(core::ptr::null_mut(), address + 4, 0x0102_0304_0506_0708, 8);
        assert_eq!(memory, [0, 0x0506_0708, 0x0102_0304, 0]);
        write(core::ptr::null_mut(), address + 2, 9, 4);
        assert_eq!(memory[0], 0, "a misaligned write is dropped");
    }
}
