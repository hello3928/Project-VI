//! Upload memory for texture uploads, made once and reused (coding
//! standard rule 3: no allocation on hot paths). Making a committed
//! buffer per upload cost about 2.3 ms each, on the thread recording the
//! list.
//!
//! **The pools.** Two buffers of [`POOL_BYTES`], made together by
//! [`UploadPools::new`] (once, at the device's first upload): staging in
//! upload memory, mapped for as long as it lives, which the CPU detiles
//! into; rows in video memory, which the GPU detiling pass writes into.
//! An upload takes a run of whole [`CHUNK_BYTES`] chunks from one of them
//! ([`UploadPools::take`]). Once the copies out of it are recorded, the
//! lease is held for the recording's stamp ([`Lease::hold`]), and its
//! chunks are free again once the pool's holders free the stamp
//! ([`UploadPools::release`], at every submission), as a released
//! resource is (`crate::submit::reclaim`). A lease dropped unheld frees
//! its chunks at once.
//!
//! **States.** The staging buffer is always in the generic read state.
//! The rows buffer is in the common state but within an upload, which
//! moves it to unordered access for the pass, to copy source for the
//! copies, and back (`crate::texture::on_gpu`); a buffer's state is the
//! whole buffer's, and lists that use other chunks at the same time on
//! other queues are allowed, as buffers are used simultaneously.
//!
//! **At the ceiling.** An upload larger than a pool is not made
//! (`crate::texture::MAX_UPLOAD_BYTES` is a pool's size); one that finds
//! no run of free chunks is put off: its texture stays changed and is
//! uploaded at a later use. Both are counted ([`UploadCounts`], in the
//! counter line), and putting off is logged once a second.

use std::sync::{Mutex, PoisonError};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use crate::error::{GpuError, Result};
use crate::submit::{Holders, Stamp};

/// The unit a pool hands out: 1 MiB, a multiple of D3D12's 512-byte
/// placement of copyable footprints.
pub const CHUNK_BYTES: u64 = 1 << 20;

/// Chunks in each pool.
pub const POOL_CHUNKS: usize = 256;

/// Bytes of each pool: 256 MiB, the largest upload made before the pools
/// (the title's largest seen is 58 MiB). In the title's first scene load
/// pools of 128 MiB were all in flight at times, and 72 uploads were put
/// off.
pub const POOL_BYTES: u64 = CHUNK_BYTES * POOL_CHUNKS as u64;

/// Words of a pool's map of free chunks.
const WORDS: usize = POOL_CHUNKS.div_ceil(64);

/// Which pool an upload takes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadKind {
    /// Upload memory, written by the CPU.
    Staging,
    /// Video memory, written by the GPU detiling pass.
    Rows,
}

/// What one pool holds, for the counter line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadCounts {
    /// Chunks leased or held for the GPU now.
    pub in_use: usize,
    /// The most in use at once so far.
    pub peak: usize,
    /// Uploads put off for want of free chunks so far.
    pub put_off: u64,
    /// Uploads larger than the pool so far.
    pub too_large: u64,
}

/// The two pools.
#[derive(Debug)]
pub struct UploadPools {
    staging: ChunkPool,
    rows: ChunkPool,
}

impl UploadPools {
    /// Both pools, on `device`.
    ///
    /// # Errors
    /// [`GpuError::Call`] when D3D12 refuses a buffer or the mapping.
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let staging = ChunkPool::new(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let rows = ChunkPool::new(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        )?;
        Ok(Self { staging, rows })
    }

    /// A lease of at least `bytes` from pool `kind`; `None` when no run
    /// of free chunks holds them (counted; the caller puts the upload
    /// off) or they are more than a pool (counted).
    pub fn take(&self, kind: UploadKind, bytes: u64) -> Option<Lease<'_>> {
        let _timed = crate::timing::UPLOAD_LEASE.start();
        self.pool(kind).take(bytes)
    }

    /// Frees the chunks of every held lease whose stamp `holders` frees.
    pub fn release(&self, holders: &Holders) {
        self.staging.release(holders);
        self.rows.release(holders);
    }

    /// What pool `kind` holds.
    #[must_use]
    pub fn counts(&self, kind: UploadKind) -> UploadCounts {
        self.pool(kind).counts()
    }

    fn pool(&self, kind: UploadKind) -> &ChunkPool {
        match kind {
            UploadKind::Staging => &self.staging,
            UploadKind::Rows => &self.rows,
        }
    }
}

/// One buffer handed out in chunks.
#[derive(Debug)]
struct ChunkPool {
    resource: ID3D12Resource,
    /// Its GPU address.
    gpu: u64,
    /// Where it is mapped, for an upload buffer; else null.
    mapped: *mut u8,
    state: Mutex<Chunks>,
    put_off_log: RateLimited,
}

// SAFETY: a free-threaded COM object; the mapping is written only through
// leases, each of chunks no other lease has (`Chunks`).
unsafe impl Send for ChunkPool {}
// SAFETY: as above.
unsafe impl Sync for ChunkPool {}

/// Which chunks are free, and the leases held for the GPU.
#[derive(Debug)]
struct Chunks {
    /// A set bit is a free chunk.
    free: [u64; WORDS],
    /// Leases held: their stamps, first chunks and chunk counts. Each
    /// holds a chunk at least, so there are never more than
    /// [`POOL_CHUNKS`], the room it is made with.
    held: Vec<(Stamp, usize, usize)>,
    counts: UploadCounts,
}

impl Chunks {
    fn new() -> Self {
        let mut free = [u64::MAX; WORDS];
        let spare = WORDS * 64 - POOL_CHUNKS;
        if spare > 0 {
            free[WORDS - 1] >>= spare;
        }
        Self {
            free,
            held: Vec::with_capacity(POOL_CHUNKS),
            counts: UploadCounts::default(),
        }
    }

    fn is_free(&self, chunk: usize) -> bool {
        self.free[chunk / 64] & (1 << (chunk % 64)) != 0
    }

    fn set(&mut self, first: usize, count: usize, free: bool) {
        for chunk in first..first + count {
            let bit = 1 << (chunk % 64);
            if free {
                self.free[chunk / 64] |= bit;
            } else {
                self.free[chunk / 64] &= !bit;
            }
        }
    }

    /// The first run of `count` free chunks, taken.
    fn take(&mut self, count: usize) -> Option<usize> {
        debug_assert!((1..=POOL_CHUNKS).contains(&count));
        let mut run = 0;
        for chunk in 0..POOL_CHUNKS {
            run = if self.is_free(chunk) { run + 1 } else { 0 };
            if run == count {
                let first = chunk + 1 - count;
                self.set(first, count, false);
                self.counts.in_use += count;
                self.counts.peak = self.counts.peak.max(self.counts.in_use);
                return Some(first);
            }
        }
        None
    }

    /// Frees `count` chunks from `first`.
    fn give_back(&mut self, first: usize, count: usize) {
        debug_assert!((first..first + count).all(|c| !self.is_free(c)));
        self.set(first, count, true);
        self.counts.in_use -= count;
    }
}

impl ChunkPool {
    fn new(
        device: &ID3D12Device,
        heap: D3D12_HEAP_TYPE,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> Result<Self> {
        let resource = buffer(device, heap, flags, state)?;
        // SAFETY: a plain query of a live buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        let mut mapped = core::ptr::null_mut();
        if heap == D3D12_HEAP_TYPE_UPLOAD {
            let nothing_read = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: maps a live upload buffer; it stays mapped until the
            // pool drops (an upload buffer may stay mapped while the GPU
            // reads it).
            unsafe { resource.Map(0, Some(&raw const nothing_read), Some(&raw mut mapped)) }
                .map_err(|e| GpuError::call("Resource::Map(upload pool)", &e))?;
        }
        Ok(Self {
            resource,
            gpu,
            mapped: mapped.cast(),
            state: Mutex::new(Chunks::new()),
            put_off_log: RateLimited::new(
                "texture upload memory is all in flight; uploads were put off to a later use",
            ),
        })
    }

    fn chunks(&self) -> std::sync::MutexGuard<'_, Chunks> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take(&self, bytes: u64) -> Option<Lease<'_>> {
        let count = usize::try_from(bytes.max(1).div_ceil(CHUNK_BYTES)).unwrap_or(usize::MAX);
        if count > POOL_CHUNKS {
            self.chunks().counts.too_large += 1;
            return None;
        }
        let taken = {
            let mut chunks = self.chunks();
            let taken = chunks.take(count);
            if taken.is_none() {
                chunks.counts.put_off += 1;
            }
            taken
        };
        let Some(first) = taken else {
            if let Some(count) = self.put_off_log.tick() {
                tracing::debug!(count, "{}", self.put_off_log.message());
            }
            return None;
        };
        Some(Lease {
            pool: self,
            first,
            count,
            held: false,
        })
    }

    fn release(&self, holders: &Holders) {
        let mut chunks = self.chunks();
        let mut at = 0;
        // Bounded: each pass removes an entry or moves past one.
        while at < chunks.held.len() {
            let (stamp, first, count) = chunks.held[at];
            if holders.frees(stamp) {
                chunks.held.swap_remove(at);
                chunks.give_back(first, count);
            } else {
                at += 1;
            }
        }
    }

    fn counts(&self) -> UploadCounts {
        self.chunks().counts
    }
}

impl Drop for ChunkPool {
    fn drop(&mut self) {
        if !self.mapped.is_null() {
            // SAFETY: unmaps the mapping made with the buffer.
            unsafe { self.resource.Unmap(0, None) };
        }
    }
}

/// Chunks of a pool, leased to one upload.
#[derive(Debug)]
pub struct Lease<'a> {
    pool: &'a ChunkPool,
    first: usize,
    count: usize,
    held: bool,
}

impl Lease<'_> {
    /// The pool's buffer.
    #[must_use]
    pub fn resource(&self) -> &ID3D12Resource {
        &self.pool.resource
    }

    /// Where the lease starts in the buffer: a multiple of
    /// [`CHUNK_BYTES`].
    #[must_use]
    pub fn offset(&self) -> u64 {
        self.first as u64 * CHUNK_BYTES
    }

    /// Its bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.count as u64 * CHUNK_BYTES
    }

    /// Its GPU address.
    #[must_use]
    pub fn gpu_address(&self) -> u64 {
        self.pool.gpu + self.offset()
    }

    /// Its bytes in the CPU's mapping of a staging lease; `None` for a
    /// rows lease.
    pub fn mapped(&mut self) -> Option<&mut [u8]> {
        if self.pool.mapped.is_null() {
            return None;
        }
        let (offset, len) = (
            usize::try_from(self.offset()).ok()?,
            usize::try_from(self.bytes()).ok()?,
        );
        let start = self.pool.mapped.wrapping_add(offset);
        // SAFETY: the mapping holds the whole buffer for as long as the
        // pool lives, which the lease borrows; its chunks are this
        // lease's alone until it is dropped or held, and this borrow of
        // the lease ends before either.
        Some(unsafe { core::slice::from_raw_parts_mut(start, len) })
    }

    /// Holds its chunks for the recording of `stamp`, which reads them;
    /// they are free again once the pool's holders free the stamp.
    pub fn hold(mut self, stamp: Stamp) {
        let mut chunks = self.pool.chunks();
        debug_assert!(chunks.held.len() < POOL_CHUNKS);
        chunks.held.push((stamp, self.first, self.count));
        self.held = true;
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if !self.held {
            self.pool.chunks().give_back(self.first, self.count);
        }
    }
}

/// A committed buffer of [`POOL_BYTES`] in `heap`.
fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: POOL_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device; pointers outlive the
    // call.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut made,
        )
    }
    .map_err(|e| GpuError::call("CreateCommittedResource(upload pool)", &e))?;
    made.ok_or(GpuError::Call {
        call: "CreateCommittedResource(upload pool)",
        hresult: 0,
    })
}

#[cfg(test)]
#[path = "upload_pool_tests.rs"]
mod tests;
