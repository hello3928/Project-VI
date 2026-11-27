//! Whole files mapped into memory, for the host pipeline library.
//!
//! A file's pages in a view are backed by the file itself: they are not
//! charged to the process's commit, are read in when touched, and leave
//! memory under pressure. The library read into a `Vec` instead held its
//! whole size in commit for the run (about 1.7 GB on NVIDIA), and each save
//! asked for as much again, which a machine near its commit limit could
//! not give.

use std::fs::File;
use std::io;
use std::os::windows::io::AsRawHandle;
use std::path::Path;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP, FILE_MAP_READ, FILE_MAP_WRITE, FlushViewOfFile,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_PROTECTION_FLAGS, PAGE_READONLY,
    PAGE_READWRITE, UnmapViewOfFile,
};

/// A whole file, mapped until dropped.
pub(crate) struct Mapped {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    writable: bool,
}

// SAFETY: a view is plain memory, valid on every thread until it is unmapped
// (`drop`); writes go through `&mut self` only.
unsafe impl Send for Mapped {}
// SAFETY: as above; `&self` only reads.
unsafe impl Sync for Mapped {}

impl Mapped {
    /// The file at `path`, mapped read-only. An empty file is an error: a
    /// view of no bytes cannot be made.
    pub(crate) fn open(path: &Path) -> io::Result<Mapped> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        map(&file, len, PAGE_READONLY, FILE_MAP_READ, false)
    }

    /// A new file at `path` (any file there is replaced) of `len` zero
    /// bytes, mapped writable.
    pub(crate) fn create(path: &Path, len: usize) -> io::Result<Mapped> {
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        file.set_len(len as u64)?;
        map(&file, len, PAGE_READWRITE, FILE_MAP_WRITE, true)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the view maps `len` bytes until it is dropped.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast::<u8>(), self.len) }
    }

    /// The bytes of a view made by [`Mapped::create`], to write.
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        assert!(self.writable, "a read-only view");
        // SAFETY: a writable view of `len` bytes until it is dropped, borrowed
        // mutably through `self`.
        unsafe { std::slice::from_raw_parts_mut(self.view.Value.cast::<u8>(), self.len) }
    }

    /// Starts writing the view's changed pages to the file (the system
    /// finishes on its own; a reader of the file sees them at once).
    pub(crate) fn flush(&self) -> io::Result<()> {
        // SAFETY: a live view of `len` bytes.
        if unsafe { FlushViewOfFile(self.view.Value, self.len) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: the view this was made with, unmapped once.
        unsafe { UnmapViewOfFile(self.view) };
    }
}

fn map(
    file: &File,
    len: usize,
    protect: PAGE_PROTECTION_FLAGS,
    access: FILE_MAP,
    writable: bool,
) -> io::Result<Mapped> {
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an empty file cannot be mapped",
        ));
    }
    // SAFETY: a live file handle and no name or attributes; the mapping
    // object is closed once the view holds the file (the view keeps it).
    unsafe {
        let mapping = CreateFileMappingW(
            file.as_raw_handle() as HANDLE,
            std::ptr::null(),
            protect,
            0,
            0,
            std::ptr::null(),
        );
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = MapViewOfFile(mapping, access, 0, 0, len);
        let error = io::Error::last_os_error();
        CloseHandle(mapping);
        if view.Value.is_null() {
            return Err(error);
        }
        Ok(Mapped {
            view,
            len,
            writable,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_written_through_a_view_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.bin");
        let mut out = Mapped::create(&path, 3 << 16).unwrap();
        out.bytes_mut()
            .iter_mut()
            .enumerate()
            .for_each(|(i, b)| *b = i as u8);
        out.flush().unwrap();
        drop(out);
        let back = Mapped::open(&path).unwrap();
        assert_eq!(back.bytes().len(), 3 << 16);
        assert!(back.bytes().iter().enumerate().all(|(i, &b)| b == i as u8));
        assert_eq!(std::fs::read(&path).unwrap(), back.bytes());
    }

    #[test]
    fn an_empty_or_missing_file_is_not_mapped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.bin");
        std::fs::write(&path, b"").unwrap();
        assert!(Mapped::open(&path).is_err());
        assert!(Mapped::open(&dir.path().join("none.bin")).is_err());
    }
}
