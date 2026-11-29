//! The thread that hashes title textures' memory, off the threads that
//! record lists (`docs/architecture.md`, "Threads and locks"): hashing a
//! texture costs about 5.5 ms per 30 MB, which a recording thread must
//! not pay.
//!
//! **What it hashes.** Two kinds of job, in the order they are queued
//! ([`Hasher::settle`], [`Hasher::compare`]): after an upload, the bytes
//! now uploaded become the texture's hash; at a change check, the bytes
//! are compared with it, and a texture whose bytes moved is marked
//! changed, so its next use uploads it (`crate::texture`). A job that
//! finds the queue full ([`HASH_QUEUE`]) is dropped, counted: a dropped
//! settle leaves the old hash, so the next compare uploads the texture
//! again; a dropped compare waits for the next frame's.
//!
//! **Title memory.** A texture's memory is read only while the title
//! holds the texture: a job holds the gate shared and skips a texture the
//! title has released, and the release takes the gate whole after
//! marking it ([`Hasher::close_gate`]), so it waits for a hash under way
//! and no hash starts after it.
//!
//! **What it is not.** A CPU store the title makes between an upload and
//! its settle (a frame at most, while the queue keeps up) is in the hash
//! and not seen as a change until the memory changes again.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, PoisonError, RwLock};
use std::thread::JoinHandle;

use vi_core::RateLimited;

use super::HostTexture;
use crate::error::{GpuError, Result};

/// The most jobs waiting for the thread.
pub const HASH_QUEUE: usize = 1_024;

/// What the thread does to a texture.
#[derive(Debug)]
enum Job {
    /// Its bytes, as just uploaded, become its hash.
    Settle(Arc<HostTexture>),
    /// Its bytes are compared with its hash.
    Compare(Arc<HostTexture>),
}

/// What the thread and its owner share.
#[derive(Debug, Default)]
struct Shared {
    /// Held shared while a texture's memory is hashed.
    gate: RwLock<()>,
    /// The owner is dropping: jobs left are let go unhashed.
    stop: AtomicBool,
    /// Textures hashed so far.
    hashed: AtomicU64,
    /// Jobs queued and not yet done.
    pending: AtomicU64,
}

/// The hashing thread and its queue.
#[derive(Debug)]
pub struct Hasher {
    sender: Option<SyncSender<Job>>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
    dropped: RateLimited,
}

impl Hasher {
    /// The thread, waiting for jobs.
    ///
    /// # Errors
    /// [`GpuError::Thread`] when the thread cannot start.
    pub fn new() -> Result<Self> {
        let (sender, receiver) = sync_channel(HASH_QUEUE);
        let shared = Arc::new(Shared::default());
        let thread_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("vi-gpu texture hashes".into())
            .spawn(move || hash_loop(&receiver, &thread_shared))
            .map_err(|_| GpuError::Thread {
                what: "texture hash",
            })?;
        Ok(Self {
            sender: Some(sender),
            thread: Some(thread),
            shared,
            dropped: RateLimited::new(
                "the texture hash queue is full; hashes were dropped (uploads may repeat)",
            ),
        })
    }

    /// `texture` was just uploaded (or refused): its bytes become its
    /// hash.
    pub fn settle(&self, texture: &Arc<HostTexture>) {
        self.send(Job::Settle(Arc::clone(texture)));
    }

    /// `texture`'s bytes are to be compared with its hash; it is marked
    /// changed if they moved.
    pub fn compare(&self, texture: &Arc<HostTexture>) {
        self.send(Job::Compare(Arc::clone(texture)));
    }

    /// The title released a texture, already marked so
    /// ([`HostTexture::mark_released`]): a hash of its memory under way
    /// ends first, and none starts after.
    pub fn close_gate(&self) {
        drop(
            self.shared
                .gate
                .write()
                .unwrap_or_else(PoisonError::into_inner),
        );
    }

    /// Textures hashed so far.
    #[must_use]
    pub fn hashed(&self) -> u64 {
        self.shared.hashed.load(Ordering::Acquire)
    }

    /// Waits, within 10 s, until every job queued so far is done.
    #[cfg(test)]
    pub(crate) fn wait_idle(&self) {
        const POLLS: u32 = 10_000;
        for _ in 0..POLLS {
            if self.shared.pending.load(Ordering::Acquire) == 0 {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!("the texture hash thread did not finish its jobs");
    }

    /// Queues `job`, or drops it (counted, logged once a second) when the
    /// queue is full.
    fn send(&self, job: Job) {
        let Some(sender) = &self.sender else {
            return;
        };
        self.shared.pending.fetch_add(1, Ordering::AcqRel);
        if let Err(TrySendError::Full(job) | TrySendError::Disconnected(job)) = sender.try_send(job)
        {
            self.shared.pending.fetch_sub(1, Ordering::AcqRel);
            // The texture reference goes after the count, outside any lock.
            if let Some(count) = self.dropped.tick() {
                tracing::debug!(count, "{}", self.dropped.message());
            }
            drop(job);
        }
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        drop(self.sender.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::warn!("the texture hash thread panicked");
        }
    }
}

/// The thread's main loop: jobs until the owner drops the queue.
fn hash_loop(receiver: &Receiver<Job>, shared: &Shared) {
    while let Ok(job) = receiver.recv() {
        hash_job(&job, shared);
        shared.pending.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Does `job`, unless the owner is dropping or the title released its
/// texture.
fn hash_job(job: &Job, shared: &Shared) {
    if shared.stop.load(Ordering::Acquire) {
        return;
    }
    let (texture, settle) = match job {
        Job::Settle(t) => (t, true),
        Job::Compare(t) => (t, false),
    };
    let _open = shared.gate.read().unwrap_or_else(PoisonError::into_inner);
    if texture.is_released() {
        return;
    }
    if settle {
        // SAFETY: the title holds the texture (it is not released, and a
        // release waits for the gate this thread holds), so its memory is
        // mapped.
        unsafe { texture.settle_hash() };
    } else {
        // SAFETY: as above.
        unsafe { texture.compare_hash() };
    }
    shared.hashed.fetch_add(1, Ordering::AcqRel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::tests::linear_texture;
    use crate::{AdapterChoice, HostDevice};

    /// Waits until `hasher` has hashed `count` textures, within 10 s.
    fn wait_for(hasher: &Hasher, count: u64) {
        const POLLS: u32 = 1_000;
        for _ in 0..POLLS {
            if hasher.hashed() >= count {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the hash thread hashed {} of {count}", hasher.hashed());
    }

    #[test]
    fn a_compare_after_a_settle_marks_a_texture_changed_only_when_its_bytes_moved() {
        let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
            eprintln!("skipped: no D3D12 device");
            return;
        };
        let mut title = vec![7_u8; 64 * 64 * 4];
        let texture = Arc::new(linear_texture(host.device(), &title));
        let hasher = Hasher::new().unwrap();
        texture.mark_uploaded();
        hasher.settle(&texture);
        hasher.compare(&texture);
        wait_for(&hasher, 2);
        assert!(!texture.is_changed(), "the same bytes");
        title[100] = 8;
        hasher.compare(&texture);
        wait_for(&hasher, 3);
        assert!(texture.is_changed(), "a byte moved");
    }

    #[test]
    fn a_released_texture_is_not_hashed() {
        let Ok(host) = HostDevice::new(AdapterChoice::Hardware) else {
            eprintln!("skipped: no D3D12 device");
            return;
        };
        let title = vec![7_u8; 64 * 64 * 4];
        let texture = Arc::new(linear_texture(host.device(), &title));
        let hasher = Hasher::new().unwrap();
        texture.mark_released();
        hasher.close_gate();
        hasher.settle(&texture);
        hasher.compare(&texture);
        let other = Arc::new(linear_texture(host.device(), &title));
        hasher.settle(&other);
        wait_for(&hasher, 1);
        drop(hasher);
        assert_eq!(Arc::strong_count(&texture), 1, "the thread let it go");
    }
}
