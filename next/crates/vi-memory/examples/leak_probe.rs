//! Reproduces the commit leak `SPIKE.md` reports: a heap opened from a
//! pagefile-backed section and released leaves the section's size charged
//! to system commit, past the end of the process. Compares the ways D3D12
//! can open existing memory as a heap, 64 MiB each, by the change in
//! system commit and available memory after everything is released.
//!
//! `cargo run --release -p vi-memory --example leak_probe`
//!
//! Each leaking case leaves 64 MiB of system commit charged after the
//! probe exits. `--case N` runs case N alone, for measuring across exit.

use core::ffi::c_void;

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12CreateDevice,
    ID3D12Device, ID3D12Device3, ID3D12Device13, ID3D12Heap,
};
use windows::core::{IUnknown, Interface};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile,
    VirtualAlloc, VirtualFree,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

const SIZE: usize = 64 << 20;

/// System commit and available physical memory, in MiB.
fn status() -> (i64, i64) {
    // SAFETY: a plain struct of integers.
    let mut s: MEMORYSTATUSEX = unsafe { core::mem::zeroed() };
    s.dwLength = u32::try_from(size_of::<MEMORYSTATUSEX>()).unwrap_or(0);
    // SAFETY: fills `s`, whose length is set.
    unsafe { GlobalMemoryStatusEx(&raw mut s) };
    let mib = |v: u64| (v >> 20).cast_signed();
    (
        mib(s.ullTotalPageFile - s.ullAvailPageFile),
        mib(s.ullAvailPhys),
    )
}

fn section() -> Res<HANDLE> {
    let size = u32::try_from(SIZE)?;
    // SAFETY: an anonymous committed section.
    let h = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            core::ptr::null(),
            PAGE_READWRITE | SEC_COMMIT,
            0,
            size,
            core::ptr::null(),
        )
    };
    if h.is_null() {
        Err("CreateFileMappingW".into())
    } else {
        Ok(h)
    }
}

fn close(h: HANDLE) {
    // SAFETY: a handle this probe made.
    unsafe { CloseHandle(h) };
}

fn from_mapping(device: &ID3D12Device3, h: HANDLE) -> Res<ID3D12Heap> {
    // SAFETY: a live section handle.
    Ok(unsafe { device.OpenExistingHeapFromFileMapping(windows::Win32::Foundation::HANDLE(h)) }?)
}

/// One case: runs `body`, which releases everything it makes, and prints
/// the change in commit and available memory.
fn case(label: &str, body: impl FnOnce() -> Res<()>) {
    let (c0, a0) = status();
    let result = body();
    let (c1, a1) = status();
    let outcome = result.map_or_else(|e| format!("failed: {e}"), |()| "ok".to_string());
    println!("| {label} | {outcome} | {:+} | {:+} |", c1 - c0, a1 - a0);
}

fn main() -> Res<()> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a device on the default adapter.
    unsafe { D3D12CreateDevice(None::<&IUnknown>, D3D_FEATURE_LEVEL_12_0, &raw mut device) }?;
    let device: ID3D12Device3 = device.ok_or("no device")?.cast()?;
    // `--case N` runs one case, for measuring across the process's exit.
    let only: Option<usize> = std::env::args()
        .skip_while(|a| a != "--case")
        .nth(1)
        .and_then(|n| n.parse().ok());
    println!("| case (64 MiB, all released) | result | commit MiB | available MiB |");
    println!("|---|---|---|---|");
    for index in 0..CASES {
        if only.is_none_or(|n| n == index) {
            run_case(&device, index);
        }
    }
    Ok(())
}

const CASES: usize = 7;

fn run_case(device: &ID3D12Device3, index: usize) {
    match index {
        0 => case("section, no heap (control)", || {
            close(section()?);
            Ok(())
        }),
        1 => case("CreateHeap, custom L0 write-back (control)", || {
            create_heap(device)
        }),
        2 => case("section opened as a heap", || {
            let h = section()?;
            let heap = from_mapping(device, h);
            close(h);
            heap.map(drop)
        }),
        3 => case("one section opened as a heap twice", || {
            let h = section()?;
            let heaps = (from_mapping(device, h), from_mapping(device, h));
            close(h);
            heaps.0.and(heaps.1).map(drop)
        }),
        4 => case("VirtualAlloc memory opened from its address", || {
            from_virtual_alloc(device)
        }),
        5 => case("section view opened from its address", || {
            from_view(device, false)
        }),
        _ => case(
            "section view opened from its address and size (Device13)",
            || from_view(device, true),
        ),
    }
}

fn create_heap(device: &ID3D12Device3) -> Res<()> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: u64::try_from(SIZE)?,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: a heap from a valid description.
    unsafe { device.CreateHeap(&raw const desc, &raw mut heap) }?;
    drop(heap);
    Ok(())
}

fn from_virtual_alloc(device: &ID3D12Device3) -> Res<()> {
    // SAFETY: fresh committed memory.
    let at = unsafe {
        VirtualAlloc(
            core::ptr::null(),
            SIZE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if at.is_null() {
        return Err("VirtualAlloc".into());
    }
    // SAFETY: `at` is a live allocation of SIZE bytes.
    let heap: windows::core::Result<ID3D12Heap> = unsafe { device.OpenExistingHeapFromAddress(at) };
    drop(heap?);
    // SAFETY: the allocation made above, no longer used.
    unsafe { VirtualFree(at, 0, MEM_RELEASE) };
    Ok(())
}

fn from_view(device: &ID3D12Device3, with_size: bool) -> Res<()> {
    let h = section()?;
    // SAFETY: a view of the whole live section.
    let view = unsafe { MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, SIZE) };
    close(h);
    if view.Value.is_null() {
        return Err("MapViewOfFile".into());
    }
    let at: *const c_void = view.Value;
    let heap: Res<ID3D12Heap> = if with_size {
        let d13: ID3D12Device13 = device.cast()?;
        // SAFETY: `at` is a live view of SIZE bytes.
        unsafe { d13.OpenExistingHeapFromAddress1(at, SIZE) }.map_err(Into::into)
    } else {
        // SAFETY: `at` is a live view of SIZE bytes.
        unsafe { device.OpenExistingHeapFromAddress(at) }.map_err(Into::into)
    };
    let result = heap.map(drop);
    // SAFETY: the view mapped above, no longer used.
    unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value }) };
    result
}
