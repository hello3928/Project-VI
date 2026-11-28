//! SHAPE context arrays and the XMA decoder thread.
//!
//! **The console's contract.** `AcpHalAllocateShapeContexts` takes six
//! counts (rate conversion, EQ and compression, filter and volume, DMA,
//! XMA, PCM) and returns an array of each in the APU heap with its device
//! address, once until `AcpHalReleaseShapeContexts` frees them. The audio
//! hardware reads the contexts as the title writes them.
//!
//! **What we do.** The arrays come from the APU heap, zeroed. XMA contexts
//! are 64 bytes; rate conversion 32 and DMA 16, as titles clear them; the
//! others, which no title is known to use, 256. Enabled XMA contexts are
//! decoded on one thread of ours ([`crate::audio::xma`]), started with the
//! arrays and stopped and joined when they are released. It runs a pass
//! every [`PASS_MS`] milliseconds, or at once when a command wakes it.
//! SHAPE's other units (rate conversion, EQ, filters, mixing) are not
//! emulated: their contexts are memory nothing reads.

use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::audio::heap::{ApuHeap, HeapError};
use crate::audio::xma::{
    CONTEXT_WORDS, Context, Scratch, Voice, XmaCounters, XmaDecoderFactory, advance_read, pump,
};

/// Bytes per context of each kind.
pub const CONTEXT_BYTES: [usize; KINDS] = [32, 256, 256, 16, 64, 256];
/// The kinds of context, in the order the title counts them.
pub const KINDS: usize = 6;
/// The index of XMA contexts.
pub const XMA: usize = 4;
/// The most contexts of one kind.
pub const MAX_CONTEXTS: u32 = 4096;
/// Milliseconds between two decoding passes when nothing wakes the thread
/// (a 256-byte block lasts 2.7 ms at 48 kHz mono).
pub const PASS_MS: u64 = 2;

/// Why the arrays could not be made or released.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ShapeError {
    /// Arrays exist already, or none exist to release.
    #[error("the SHAPE context arrays are in the wrong state")]
    State,
    /// A count above [`MAX_CONTEXTS`].
    #[error("a SHAPE context count is out of range")]
    Invalid,
    /// The heap or the host refused.
    #[error("the SHAPE context arrays did not fit")]
    Full,
}

/// The arrays handed out: host and device address of each (0 for none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Arrays {
    /// Host addresses.
    pub host: [usize; KINDS],
    /// Device addresses.
    pub apu: [u32; KINDS],
}

/// The XMA contexts and their voices, shared with the decoder thread.
pub(crate) struct XmaVoices {
    heap: Arc<ApuHeap>,
    /// Host address of the context array.
    array: usize,
    /// One per context, `Some` while enabled; each has its own lock, so a
    /// command for one voice never waits for another to decode.
    voices: Box<[Mutex<Option<Voice>>]>,
    factory: XmaDecoderFactory,
    pub(crate) counters: XmaCounters,
    wake: Condvar,
    woken: Mutex<bool>,
    stop: AtomicBool,
}

impl XmaVoices {
    fn context(&self, index: u32) -> Option<Context> {
        let index = index as usize;
        if index >= self.voices.len() {
            return None;
        }
        let words = self.array + index * CONTEXT_WORDS * 4;
        // SAFETY: inside the context array, a live, 256-aligned heap block
        // the voices outlive (released only after the thread stops).
        NonNull::new(words as *mut u32).map(|words| unsafe { Context::new(words) })
    }

    fn voice(&self, index: u32) -> MutexGuard<'_, Option<Voice>> {
        self.voices[index as usize]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The number of contexts.
    pub(crate) fn count(&self) -> u32 {
        u32::try_from(self.voices.len()).unwrap_or(u32::MAX)
    }

    /// Enables context `index`.
    pub(crate) fn enable(&self, index: u32) {
        if let Some(context) = self.context(index) {
            *self.voice(index) = Some(Voice::enable(context, self.factory));
            tracing::debug!(index, "XMA voice enabled");
            self.wake();
        }
    }

    /// Disables context `index`.
    pub(crate) fn disable(&self, index: u32) {
        if self.context(index).is_some() {
            let voice = self.voice(index).take();
            if let Some(voice) = voice {
                tracing::debug!(index, produced = voice.produced, "XMA voice disabled");
            }
        }
    }

    /// Moves context `index`'s read block on.
    pub(crate) fn advance_read(&self, index: u32, blocks: u32) {
        if let Some(context) = self.context(index) {
            // The decoder writes the same words: under the voice's lock.
            let slot = self.voice(index);
            advance_read(context, blocks);
            drop(slot);
            self.wake();
        }
    }

    /// Samples per channel voice `index` has written, if enabled.
    #[cfg(test)]
    pub(crate) fn produced(&self, index: u32) -> Option<usize> {
        self.context(index)?;
        self.voice(index).as_ref().map(|voice| voice.produced)
    }

    /// One decoding pass over every enabled voice.
    pub(crate) fn pass(&self, scratch: &mut Scratch) {
        for index in 0..self.count() {
            let Some(context) = self.context(index) else {
                continue;
            };
            if let Some(voice) = &mut *self.voice(index) {
                pump(context, voice, &self.heap, scratch, &self.counters);
            }
        }
    }

    fn wake(&self) {
        *self.woken.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.wake.notify_one();
    }

    /// The decoder thread's body: passes until stopped.
    fn run(&self) {
        let mut scratch = Scratch::new();
        while !self.stop.load(Ordering::Acquire) {
            self.pass(&mut scratch);
            let woken = self.woken.lock().unwrap_or_else(PoisonError::into_inner);
            let (mut woken, _) = self
                .wake
                .wait_timeout_while(woken, Duration::from_millis(PASS_MS), |woken| !*woken)
                .unwrap_or_else(PoisonError::into_inner);
            *woken = false;
        }
    }
}

/// The arrays while allocated, and the thread decoding XMA voices.
struct Allocated {
    arrays: Arrays,
    voices: Arc<XmaVoices>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Allocated {
    fn drop(&mut self) {
        self.voices.stop.store(true, Ordering::Release);
        self.voices.wake();
        if let Some(thread) = self.thread.take() {
            // A panic on the thread is a bug already logged by the panic
            // hook; the voices are gone either way.
            let _ = thread.join();
        }
        for host in self.arrays.host.into_iter().filter(|&host| host != 0) {
            self.voices.heap.free(host);
        }
    }
}

/// The context arrays of the process (at most one set at a time).
#[derive(Default)]
pub(crate) struct ShapeContexts {
    allocated: Mutex<Option<Allocated>>,
}

impl std::fmt::Debug for ShapeContexts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ShapeContexts { .. }")
    }
}

impl ShapeContexts {
    fn lock(&self) -> MutexGuard<'_, Option<Allocated>> {
        self.allocated
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Allocates the arrays for `counts` from `heap` and starts the
    /// decoder thread if there are XMA contexts.
    pub(crate) fn allocate(
        &self,
        heap: &Arc<ApuHeap>,
        counts: [u32; KINDS],
        factory: XmaDecoderFactory,
    ) -> Result<Arrays, ShapeError> {
        if counts.iter().any(|&count| count > MAX_CONTEXTS) {
            return Err(ShapeError::Invalid);
        }
        let mut allocated = self.lock();
        if allocated.is_some() {
            return Err(ShapeError::State);
        }
        let arrays = allocate_arrays(heap, counts)?;
        let voices = Arc::new(XmaVoices {
            heap: Arc::clone(heap),
            array: arrays.host[XMA],
            voices: (0..counts[XMA]).map(|_| Mutex::new(None)).collect(),
            factory,
            counters: XmaCounters::default(),
            wake: Condvar::new(),
            woken: Mutex::new(false),
            stop: AtomicBool::new(false),
        });
        let mut set = Allocated {
            arrays,
            voices,
            thread: None,
        };
        if counts[XMA] > 0 {
            let voices = Arc::clone(&set.voices);
            let thread = std::thread::Builder::new()
                .name("vi XMA decoder".into())
                .spawn(move || voices.run());
            // On failure `set` drops here and frees the arrays.
            set.thread = Some(thread.map_err(|_| ShapeError::Full)?);
        }
        *allocated = Some(set);
        Ok(arrays)
    }

    /// Releases the arrays, after stopping the decoder thread.
    pub(crate) fn release(&self) -> Result<(), ShapeError> {
        let set = self.lock().take().ok_or(ShapeError::State)?;
        // Joined and freed outside the lock.
        drop(set);
        Ok(())
    }

    /// The XMA voices, while the arrays exist.
    pub(crate) fn xma(&self) -> Option<Arc<XmaVoices>> {
        self.lock().as_ref().map(|set| Arc::clone(&set.voices))
    }
}

/// One array per kind with a count, from `heap`; all or none.
fn allocate_arrays(heap: &ApuHeap, counts: [u32; KINDS]) -> Result<Arrays, ShapeError> {
    let mut arrays = Arrays::default();
    for kind in 0..KINDS {
        if counts[kind] == 0 {
            continue;
        }
        let bytes = u32::try_from(counts[kind] as usize * CONTEXT_BYTES[kind]);
        let block = bytes
            .map_err(|_| HeapError::Full)
            .and_then(|b| heap.alloc(b, 256));
        let Ok((host, apu)) = block else {
            for host in arrays.host.into_iter().filter(|&host| host != 0) {
                heap.free(host);
            }
            return Err(ShapeError::Full);
        };
        (arrays.host[kind], arrays.apu[kind]) = (host, apu);
    }
    Ok(arrays)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::xma::SilentXma;

    #[test]
    fn arrays_come_from_the_heap_once_and_go_back() {
        let heap = Arc::new(ApuHeap::new());
        let shape = ShapeContexts::default();
        let counts = [0x200, 0, 0, 0x400, 0x200, 0];
        let arrays = shape.allocate(&heap, counts, SilentXma::boxed).unwrap();
        assert!(arrays.host[0] != 0 && arrays.host[3] != 0 && arrays.host[4] != 0);
        assert_eq!((arrays.host[1], arrays.apu[1]), (0, 0));
        assert_eq!(heap.apu_of(arrays.host[4]), Some(arrays.apu[4]));
        assert_eq!(heap.stats().blocks, 3);
        let again = shape.allocate(&heap, counts, SilentXma::boxed);
        assert_eq!(again, Err(ShapeError::State));
        assert_eq!(shape.xma().map(|x| x.count()), Some(0x200));
        assert_eq!(shape.release(), Ok(()));
        assert_eq!(shape.release(), Err(ShapeError::State));
        assert_eq!(heap.stats().blocks, 0);
        assert!(shape.xma().is_none());
    }

    #[test]
    fn counts_past_the_ceiling_are_refused() {
        let heap = Arc::new(ApuHeap::new());
        let shape = ShapeContexts::default();
        let counts = [0, 0, 0, 0, MAX_CONTEXTS + 1, 0];
        let refused = shape.allocate(&heap, counts, SilentXma::boxed);
        assert_eq!(refused, Err(ShapeError::Invalid));
        assert_eq!(heap.stats().blocks, 0);
    }

    #[test]
    fn the_decoder_thread_fills_an_enabled_voice() {
        let heap = Arc::new(ApuHeap::new());
        let shape = ShapeContexts::default();
        let arrays = shape
            .allocate(&heap, [0, 0, 0, 0, 2, 0], SilentXma::boxed)
            .unwrap();
        let stream = crate::audio::xma_frames::tests::three_frames_per_packet(1);
        let (_, input) = heap.alloc(0x800, 0x800).unwrap();
        assert!(heap.copy_to(input, &stream));
        let (_, ring) = heap.alloc(0x400, 0x100).unwrap();
        let context = arrays.apu[XMA] + 64;
        for (word, value) in [(0, 1 | 1 << 20 | 4 << 22), (1, 1 << 31 | 3 << 27), (2, 32)] {
            assert!(heap.store_u32(context + word * 4, value));
        }
        assert!(heap.store_u32(context + 20, input));
        assert!(heap.store_u32(context + 28, ring));
        let voices = shape.xma().unwrap();
        voices.enable(1);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while voices.produced(1) != Some(4 * 128) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(voices.produced(1), Some(4 * 128), "the ring is full");
        voices.disable(1);
        assert_eq!(voices.produced(1), None);
        drop(voices);
        assert_eq!(shape.release(), Ok(()));
    }
}
