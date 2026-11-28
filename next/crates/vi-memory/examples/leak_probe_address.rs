//! Measures whether `OpenExistingHeapFromAddress` on a section view leaks
//! the section's commit past the end of the process, as
//! `OpenExistingHeapFromFileMapping` does (`SPIKE.md`, "Leak").
//!
//! The parent samples system commit, runs itself as a child that maps a
//! 1 GiB committed section, opens the view's address as a D3D12 heap,
//! releases the heap, the view and the section, and exits; then it samples
//! system commit again, at once and after [`SETTLE_SECONDS`]. A leak shows
//! as about +1 GiB that stays after the child has exited.
//!
//! `cargo run --release -p vi-memory --example leak_probe_address`
//!
//! Run it on a freshly restarted machine with several GiB of commit free:
//! if the path leaks, each run keeps 1 GiB charged until Windows restarts.

use core::ffi::c_void;
use std::process::Command;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12CreateDevice, ID3D12Device, ID3D12Device3, ID3D12Heap,
};
use windows::core::{IUnknown, Interface};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

/// The section's size: large enough to stand out of other processes'
/// noise in system commit.
const SIZE: usize = 1 << 30;

/// The argument that makes the process the child.
const CHILD: &str = "--child";

/// How long the parent waits after the child exits before sampling again.
const SETTLE_SECONDS: u64 = 3;

/// System commit and available physical memory, in MiB.
fn status() -> Res<(i64, i64)> {
    // SAFETY: a plain struct of integers.
    let mut s: MEMORYSTATUSEX = unsafe { core::mem::zeroed() };
    s.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>())?;
    // SAFETY: fills `s`, whose length is set.
    if unsafe { GlobalMemoryStatusEx(&raw mut s) } == 0 {
        return Err("GlobalMemoryStatusEx".into());
    }
    let mib = |v: u64| (v >> 20).cast_signed();
    Ok((
        mib(s.ullTotalPageFile - s.ullAvailPageFile),
        mib(s.ullAvailPhys),
    ))
}

/// A section handle, closed when dropped.
struct Section(HANDLE);

impl Section {
    /// A committed, pagefile-backed section of [`SIZE`] bytes.
    fn new() -> Res<Self> {
        let size = u64::try_from(SIZE)?;
        let (high, low) = (
            u32::try_from(size >> 32)?,
            u32::try_from(size & 0xffff_ffff)?,
        );
        // SAFETY: an anonymous committed section; no pointers but nulls.
        let h = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                core::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                high,
                low,
                core::ptr::null(),
            )
        };
        if h.is_null() {
            return Err("CreateFileMappingW".into());
        }
        Ok(Self(h))
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: the handle this value owns.
        unsafe { CloseHandle(self.0) };
    }
}

/// A view of a whole section, unmapped when dropped.
struct View(*mut c_void);

impl View {
    fn new(section: &Section) -> Res<Self> {
        // SAFETY: a view of the whole live section.
        let view = unsafe { MapViewOfFile(section.0, FILE_MAP_ALL_ACCESS, 0, 0, SIZE) };
        if view.Value.is_null() {
            return Err("MapViewOfFile".into());
        }
        Ok(Self(view.Value))
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: the view this value owns, no longer used.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.0 }) };
    }
}

/// The child: section, view, heap from the view's address; everything
/// released in reverse order before it returns.
fn child() -> Res<()> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a device on the default adapter.
    unsafe { D3D12CreateDevice(None::<&IUnknown>, D3D_FEATURE_LEVEL_12_0, &raw mut device) }?;
    let device: ID3D12Device3 = device.ok_or("no device")?.cast()?;
    let section = Section::new()?;
    let view = View::new(&section)?;
    // SAFETY: `view.0` is a live view of SIZE bytes, kept until after the
    // heap is released.
    let heap: ID3D12Heap = unsafe { device.OpenExistingHeapFromAddress(view.0.cast_const()) }?;
    // SAFETY: a live heap; reads its description only.
    let size = unsafe { heap.GetDesc() }.SizeInBytes;
    println!(
        "child: heap of {} MiB opened from the view's address",
        size >> 20
    );
    drop(heap);
    drop(device);
    drop(view);
    drop(section);
    Ok(())
}

/// The parent: samples, runs the child, samples twice more.
fn parent() -> Res<()> {
    let (c0, a0) = status()?;
    let exe = std::env::current_exe()?;
    let result = Command::new(exe).arg(CHILD).status()?;
    let (c1, a1) = status()?;
    std::thread::sleep(Duration::from_secs(SETTLE_SECONDS));
    let (c2, a2) = status()?;
    println!("child exited: {result}");
    println!("| sample | commit MiB | available MiB |");
    println!("|---|---|---|");
    println!("| before | {c0} | {a0} |");
    println!(
        "| after exit | {c1} ({:+}) | {a1} ({:+}) |",
        c1 - c0,
        a1 - a0
    );
    println!(
        "| after {SETTLE_SECONDS} s | {c2} ({:+}) | {a2} ({:+}) |",
        c2 - c0,
        a2 - a0
    );
    Ok(())
}

fn main() -> Res<()> {
    if std::env::args().any(|a| a == CHILD) {
        child()
    } else {
        parent()
    }
}
