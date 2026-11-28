//! `DirectStorage`, the console's (`xcrdapi.dll`, `DStorageGetFactory`).
//!
//! **The console's contract.** `DStorageGetFactory(iid, out)` hands out
//! the factory, which opens files (`OpenFile`), makes status arrays
//! (`CreateStatusArray`) and queues (`CreateQueue`), and takes the size of
//! the staging buffer (`SetStagingBufferSize`). A queue takes requests
//! (`EnqueueRequest`: read from a file or memory, optionally inflate zlib
//! and unpack `BCPack`, into memory or into physical pages) and status
//! entries (`EnqueueStatus`), and runs them after `Submit`, or by itself
//! once half its capacity waits. A status entry is pending from when it is
//! enqueued until every request before it in its queue has finished; it
//! then holds the first failure among them, or success. `Close` drops what
//! has not started and waits for what has.
//!
//! **What we do.** Each queue runs its requests in order on a thread of
//! its own ([`queue`]), started with the queue and joined when it closes;
//! a queue holds at most its capacity of commands, [`MAX_QUEUE_CAPACITY`]
//! at most, and an enqueue into a full queue waits for room. Reads are
//! positioned reads of the host file the title's path names on its virtual
//! drive; a write into title memory is reported to the runtime's write
//! observer first. A queue that submits itself holds back requests into
//! physical pages (and what follows them) until the title's own `Submit`,
//! because titles fill their page lists just before it.
//!
//! Two seams stand where other crates come in: [`Decompress`] (zlib and
//! `BCPack`; [`BcPackDecompressor`] unpacks `BCPack` with `vi-formats`
//! once its tables are supplied) and [`PhysicalPages`] (`vi-memory`'s
//! physical pages). Until each is installed, requests that need it fail
//! with `E_NOTIMPL`, counted and logged rate-limited.
//!
//! **What is unknown.** Fences, the error event and error records,
//! cancellation by tag and the custom decompression queue are not
//! implemented (`E_NOTIMPL`); Grand Theft Auto VI is not known to call
//! them. Queue priorities are recorded but every queue runs at once.

pub(crate) mod objects;
pub mod queue;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use vi_formats::bcpack::{BcFormat, Decoder, Tables};

/// The most commands one queue holds.
pub const MAX_QUEUE_CAPACITY: usize = 8192;
/// The most entries of one status array.
pub const MAX_STATUS_ENTRIES: u32 = 1 << 16;
/// The most bytes a queue stages for one request.
pub const MAX_STAGING_BYTES: usize = 256 << 20;
/// The most queues open at once.
pub const MAX_QUEUES: usize = 32;

/// The compression of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    /// zlib (RFC 1950).
    Zlib,
    /// `BCPack` of BC format `n`.
    BcPack(u8),
    /// zlib, then `BCPack` of BC format `n` over what it inflates to.
    ZlibThenBcPack(u8),
}

/// Why a decompression failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DecompressError {
    /// No decoder of this kind is installed.
    #[error("the compression is not supported here")]
    Unsupported,
    /// The data does not decode.
    #[error("the compressed data does not decode")]
    Invalid,
}

/// Decompresses request data: the seam where zlib and `BCPack` go.
pub trait Decompress: Send + Sync {
    /// Decompresses `source` as `compression` into `out`, whose length is
    /// the request's destination size; `intermediate` is the size zlib
    /// inflates to before `BCPack` unpacks it.
    ///
    /// # Errors
    ///
    /// [`DecompressError`].
    fn decompress(
        &self,
        compression: Compression,
        source: &[u8],
        intermediate: usize,
        out: &mut [u8],
    ) -> Result<(), DecompressError>;
}

/// `BCPack` with `vi-formats`' decoder; zlib is not supported.
pub struct BcPackDecompressor {
    tables: Tables,
    decoder: Mutex<Decoder>,
}

impl std::fmt::Debug for BcPackDecompressor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BcPackDecompressor { .. }")
    }
}

impl BcPackDecompressor {
    /// A decompressor over the format's `tables`.
    #[must_use]
    pub fn new(tables: Tables) -> Self {
        Self {
            tables,
            decoder: Mutex::new(Decoder::new()),
        }
    }
}

impl Decompress for BcPackDecompressor {
    fn decompress(
        &self,
        compression: Compression,
        source: &[u8],
        _intermediate: usize,
        out: &mut [u8],
    ) -> Result<(), DecompressError> {
        let Compression::BcPack(number) = compression else {
            return Err(DecompressError::Unsupported);
        };
        let format = BcFormat::from_number(number).map_err(|_| DecompressError::Invalid)?;
        let mut decoder = self.decoder.lock().unwrap_or_else(PoisonError::into_inner);
        decoder
            .decode(&self.tables, format, source, out)
            .map_err(|_| DecompressError::Invalid)
    }
}

/// Why a write into physical pages failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the physical pages could not be written")]
pub struct PagesError;

/// Writes into the title's physical pages: the seam with `vi-memory`.
pub trait PhysicalPages: Send + Sync {
    /// Writes `data` into the 64 KiB physical pages `pages` (numbers in
    /// 4 KiB frames, as the title lists them), from byte `offset` of the
    /// first.
    ///
    /// # Errors
    ///
    /// [`PagesError`] for a page that is not allocated.
    fn write(&self, pages: &[u64], offset: usize, data: &[u8]) -> Result<(), PagesError>;
}

/// The default staging buffer size.
pub const DEFAULT_STAGING: u64 = 32 << 20;

/// `DirectStorage`'s state: the seams and the staging size.
pub struct Storage {
    decompressor: OnceLock<Arc<dyn Decompress>>,
    pages: OnceLock<Arc<dyn PhysicalPages>>,
    staging: AtomicU64,
    pub(crate) queues: objects::QueueCount,
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("decompressor", &self.decompressor.get().is_some())
            .field("pages", &self.pages.get().is_some())
            .finish_non_exhaustive()
    }
}

impl Default for Storage {
    fn default() -> Self {
        Self::new()
    }
}

/// A seam was installed a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the DirectStorage {0} is already installed")]
pub struct SeamInstalled(pub &'static str);

impl Storage {
    /// No seams installed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            decompressor: OnceLock::new(),
            pages: OnceLock::new(),
            staging: AtomicU64::new(DEFAULT_STAGING),
            queues: objects::QueueCount::default(),
        }
    }

    /// Installs the decompressor.
    ///
    /// # Errors
    ///
    /// [`SeamInstalled`] on a second call; the first stays.
    pub fn set_decompressor(&self, decompressor: Arc<dyn Decompress>) -> Result<(), SeamInstalled> {
        self.decompressor
            .set(decompressor)
            .map_err(|_| SeamInstalled("decompressor"))
    }

    /// Installs the physical pages.
    ///
    /// # Errors
    ///
    /// [`SeamInstalled`] on a second call; the first stays.
    pub fn set_physical_pages(&self, pages: Arc<dyn PhysicalPages>) -> Result<(), SeamInstalled> {
        self.pages
            .set(pages)
            .map_err(|_| SeamInstalled("physical pages"))
    }

    pub(crate) fn decompressor(&self) -> Option<&Arc<dyn Decompress>> {
        self.decompressor.get()
    }

    pub(crate) fn pages(&self) -> Option<&Arc<dyn PhysicalPages>> {
        self.pages.get()
    }

    /// The staging buffer size the title asked for.
    #[must_use]
    pub fn staging(&self) -> u64 {
        self.staging.load(Ordering::Relaxed)
    }

    pub(crate) fn set_staging(&self, size: u64) {
        self.staging.store(size, Ordering::Relaxed);
    }

    /// Queues open now.
    #[must_use]
    pub fn open_queues(&self) -> usize {
        self.queues.open()
    }
}
