use std::io::Write;

use super::*;
use crate::storage::{Decompress, PagesError, PhysicalPages};

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| u8::try_from((i * 7 + i / 251) % 256).unwrap())
        .collect()
}

fn file_with(bytes: &[u8]) -> (tempfile::NamedTempFile, Arc<HostFile>) {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(bytes).unwrap();
    let handle = std::fs::File::open(file.path()).unwrap();
    (file, Arc::new(HostFile(OwnedHandle::from(handle))))
}

fn read_into(out: &mut [u8], source: Source, size: u32, options: u64) -> Read {
    Read {
        options,
        destination: out.as_mut_ptr() as u64,
        page_offset: 0,
        destination_size: u32::try_from(out.len()).unwrap(),
        source,
        source_size: size,
        intermediate_size: 0,
    }
}

/// Waits until entry `index` is no longer pending.
fn settled(entries: &StatusEntries, index: u32) -> HRESULT {
    let deadline = Instant::now() + Duration::from_secs(10);
    while entries.get(index) == Some(E_PENDING) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    entries.get(index).unwrap()
}

fn queue(storage: Storage, capacity: usize) -> QueueEngine {
    QueueEngine::new(Arc::new(storage), capacity).unwrap()
}

#[test]
fn file_reads_complete_their_status_after_submit() {
    let plain = pattern(300_000);
    let (_file, host) = file_with(&plain);
    let queue = queue(Storage::new(), 0x80);
    let entries = Arc::new(StatusEntries::new(2));
    let mut out = vec![0_u8; 1000];
    queue.enqueue_read(read_into(
        &mut out,
        Source::File(Arc::clone(&host), 5000),
        1000,
        0,
    ));
    queue.enqueue_status(Arc::clone(&entries), 0);
    assert_eq!(entries.get(0), Some(E_PENDING));
    assert_eq!(entries.get(1), Some(S_OK), "never enqueued");
    queue.submit();
    assert_eq!(settled(&entries, 0), S_OK);
    assert_eq!(out, plain[5000..6000]);
}

#[test]
fn a_status_takes_the_first_failure_since_the_last() {
    let (_file, host) = file_with(&pattern(4096));
    let queue = queue(Storage::new(), 0x80);
    let entries = Arc::new(StatusEntries::new(3));
    let mut past_end = vec![0_u8; 16];
    let mut needs_zlib = vec![0_u8; 16];
    let mut good = vec![0_u8; 16];
    queue.enqueue_read(read_into(
        &mut past_end,
        Source::File(Arc::clone(&host), 4090),
        16,
        0,
    ));
    queue.enqueue_read(read_into(
        &mut needs_zlib,
        Source::File(Arc::clone(&host), 0),
        16,
        ZLIB,
    ));
    queue.enqueue_status(Arc::clone(&entries), 0);
    queue.enqueue_read(read_into(
        &mut good,
        Source::File(Arc::clone(&host), 100),
        16,
        0,
    ));
    queue.enqueue_status(Arc::clone(&entries), 1);
    let mut unknown = vec![0_u8; 16];
    queue.enqueue_read(read_into(
        &mut unknown,
        Source::Memory(good.as_ptr() as u64),
        16,
        1 << 5,
    ));
    queue.enqueue_status(Arc::clone(&entries), 2);
    queue.submit();
    assert_eq!(settled(&entries, 0), END_OF_FILE);
    assert_eq!(settled(&entries, 1), S_OK);
    assert_eq!(settled(&entries, 2), E_NOTIMPL);
    assert_eq!(good, pattern(4096)[100..116]);
}

#[test]
fn half_a_queue_submits_itself() {
    let source = pattern(64);
    let queue = queue(Storage::new(), 4);
    let entries = Arc::new(StatusEntries::new(1));
    let mut out = vec![0_u8; 16];
    queue.enqueue_read(read_into(
        &mut out,
        Source::Memory(source[8..].as_ptr() as u64),
        16,
        MEMORY_SOURCE,
    ));
    queue.enqueue_status(Arc::clone(&entries), 0);
    assert_eq!(settled(&entries, 0), S_OK);
    assert_eq!(out, source[8..24]);
}

#[test]
fn a_closed_queue_completes_nothing() {
    let source = pattern(16);
    let queue = queue(Storage::new(), 0x80);
    let entries = Arc::new(StatusEntries::new(1));
    let mut out = vec![0_u8; 16];
    queue.enqueue_read(read_into(
        &mut out,
        Source::Memory(source.as_ptr() as u64),
        16,
        MEMORY_SOURCE,
    ));
    queue.enqueue_status(Arc::clone(&entries), 0);
    queue.close();
    queue.submit();
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(entries.get(0), Some(E_PENDING));
    assert!(out.iter().all(|&b| b == 0));
}

/// One page write: the pages, the offset, the bytes.
type PageWrite = (Vec<u64>, usize, Vec<u8>);

/// Records page writes.
#[derive(Default)]
struct Pages(Mutex<Vec<PageWrite>>);

impl PhysicalPages for Pages {
    fn write(&self, pages: &[u64], offset: usize, data: &[u8]) -> Result<(), PagesError> {
        if pages.contains(&0) {
            return Err(PagesError);
        }
        self.0
            .lock()
            .unwrap()
            .push((pages.to_vec(), offset, data.to_vec()));
        Ok(())
    }
}

/// "Decompresses" by inverting every byte.
struct Invert;

impl Decompress for Invert {
    fn decompress(
        &self,
        compression: Compression,
        source: &[u8],
        _: usize,
        out: &mut [u8],
    ) -> Result<(), DecompressError> {
        if compression != Compression::Zlib {
            return Err(DecompressError::Invalid);
        }
        for (o, s) in out.iter_mut().zip(source) {
            *o = !s;
        }
        Ok(())
    }
}

#[test]
fn page_reads_wait_for_the_titles_submit_and_reach_the_page_writer() {
    let storage = Storage::new();
    let pages = Arc::new(Pages::default());
    assert!(
        storage
            .set_physical_pages(Arc::clone(&pages) as Arc<dyn PhysicalPages>)
            .is_ok()
    );
    let queue = queue(storage, 4);
    let source = pattern(100);
    let list = [0x10_0010_u64, 0x10_0020];
    let entries = Arc::new(StatusEntries::new(1));
    let read = Read {
        options: PAGE_DESTINATION | MEMORY_SOURCE,
        destination: list.as_ptr() as u64,
        page_offset: (PAGE - 40) as u64,
        destination_size: 100,
        source: Source::Memory(source.as_ptr() as u64),
        source_size: 100,
        intermediate_size: 0,
    };
    queue.enqueue_read(read);
    queue.enqueue_status(Arc::clone(&entries), 0);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        entries.get(0),
        Some(E_PENDING),
        "held for the title's submit"
    );
    queue.submit();
    assert_eq!(settled(&entries, 0), S_OK);
    let written = pages.0.lock().unwrap();
    assert_eq!(written[0], (list.to_vec(), PAGE - 40, source));
}

/// The runtime's `DirectStorage` has its seams: a zlib request from a
/// file inflates into memory, and one into physical pages the runtime's
/// title memory never gave fails cleanly.
#[test]
fn the_runtimes_storage_inflates_zlib_and_writes_pages() {
    let runtime = crate::Runtime::new();
    let plain = pattern(200_000);
    let packed = miniz_oxide::deflate::compress_to_vec_zlib(&plain, 6);
    let (_file, host) = file_with(&packed);
    let queue = QueueEngine::new(Arc::clone(runtime.storage()), 0x80).unwrap();
    let entries = Arc::new(StatusEntries::new(2));
    let mut out = vec![0_u8; plain.len()];
    let size = u32::try_from(packed.len()).unwrap();
    queue.enqueue_read(read_into(&mut out, Source::File(host, 0), size, ZLIB));
    queue.enqueue_status(Arc::clone(&entries), 0);
    let list = [0x10_0000_u64];
    let source = pattern(64);
    queue.enqueue_read(Read {
        options: PAGE_DESTINATION | MEMORY_SOURCE,
        destination: list.as_ptr() as u64,
        page_offset: 0,
        destination_size: 64,
        source: Source::Memory(source.as_ptr() as u64),
        source_size: 64,
        intermediate_size: 0,
    });
    queue.enqueue_status(Arc::clone(&entries), 1);
    queue.submit();
    assert_eq!(settled(&entries, 0), S_OK);
    assert_eq!(out, plain);
    assert_ne!(settled(&entries, 1), S_OK, "no such page");
    assert_ne!(
        settled(&entries, 1),
        E_NOTIMPL,
        "the page writer is installed"
    );
}

#[test]
fn compressed_requests_need_a_decompressor() {
    let source = pattern(32);
    let mut out = vec![0_u8; 32];
    let bare = queue(Storage::new(), 0x80);
    let entries = Arc::new(StatusEntries::new(2));
    bare.enqueue_read(read_into(
        &mut out,
        Source::Memory(source.as_ptr() as u64),
        32,
        ZLIB | MEMORY_SOURCE,
    ));
    bare.enqueue_status(Arc::clone(&entries), 0);
    bare.submit();
    assert_eq!(settled(&entries, 0), E_NOTIMPL);
    let storage = Storage::new();
    assert!(storage.set_decompressor(Arc::new(Invert)).is_ok());
    assert!(storage.set_decompressor(Arc::new(Invert)).is_err());
    let with = queue(storage, 0x80);
    with.enqueue_read(read_into(
        &mut out,
        Source::Memory(source.as_ptr() as u64),
        32,
        ZLIB | MEMORY_SOURCE,
    ));
    with.enqueue_status(Arc::clone(&entries), 1);
    with.submit();
    assert_eq!(settled(&entries, 1), S_OK);
    assert!(out.iter().zip(&source).all(|(o, s)| *o == !s));
}

#[test]
fn bad_requests_fail_without_touching_memory() {
    let queue = queue(Storage::new(), 0x80);
    let entries = Arc::new(StatusEntries::new(1));
    let mut out = vec![0_u8; 8];
    let source = pattern(16);
    // A raw read larger than its destination.
    queue.enqueue_read(read_into(
        &mut out,
        Source::Memory(source.as_ptr() as u64),
        16,
        MEMORY_SOURCE,
    ));
    queue.enqueue_status(Arc::clone(&entries), 0);
    queue.enqueue_status(Arc::clone(&entries), 7);
    queue.submit();
    assert_eq!(settled(&entries, 0), E_INVALIDARG);
    assert!(out.iter().all(|&b| b == 0));
}

#[test]
fn compression_options_decode() {
    assert_eq!(compression(0), None);
    assert_eq!(compression(ZLIB), Some(Compression::Zlib));
    assert_eq!(compression(7 << 1), Some(Compression::BcPack(7)));
    assert_eq!(
        compression(ZLIB | 4 << 1),
        Some(Compression::ZlibThenBcPack(4))
    );
}
