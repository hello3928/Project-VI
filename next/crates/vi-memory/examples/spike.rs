//! Milestone M2's spike: what `OpenExistingHeapFromFileMapping` accepts,
//! whether CPU and GPU see each other's writes through a section with no
//! copy, and how fast each side moves bytes through it. Prints its
//! results; `SPIKE.md` records them.
//!
//! `cargo run --release -p vi-memory --example spike -- [--warp] [--skip-sizes] [--debug]`
//!
//! `--warp` runs on WARP; `--skip-sizes` leaves out the size and heap-count
//! sweeps (which hold up to 12 GiB); `--debug` enables the D3D12 debug
//! layer for the last part, which prints why D3D12 refuses what it does.

use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

use vi_memory::gpu::{AdapterChoice, BufferKind, GpuBuffer, GpuDevice};
use vi_memory::{Backing, PAGE_SIZE, Section, SectionOffset, TitleAddress, TitleSpace};
use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

type Res<T> = Result<T, Box<dyn Error>>;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// The bandwidth test's size.
const BANDWIDTH_BYTES: u64 = 256 * MIB;
/// Runs per measurement; the median is reported.
const RUNS: usize = 5;
/// The most 1 GiB heaps the count probe opens.
const MAX_PROBE_HEAPS: usize = 12;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let choice = if args.iter().any(|a| a == "--warp") {
        AdapterChoice::Warp
    } else {
        AdapterChoice::Hardware
    };
    let mut device = GpuDevice::new(choice)?;
    println!(
        "adapter: {} (warp: {})",
        device.adapter_name(),
        device.is_warp()
    );
    let budget = device.memory_budget()?;
    println!(
        "budget: local {} MiB, non-local {} MiB",
        budget.local_budget / MIB,
        budget.non_local_budget / MIB
    );
    if !args.iter().any(|a| a == "--skip-sizes") {
        sizes(&device);
        heap_count(&device);
    }
    coherence(&mut device)?;
    bandwidth(&mut device)?;
    drop(device);
    // The debug layer, once enabled, applies to every later device.
    refusals(choice, args.iter().any(|a| a == "--debug"))?;
    Ok(())
}

/// The process's commit and working set, in MiB.
fn process_memory() -> (u64, u64) {
    // SAFETY: plain struct of integers.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { core::mem::zeroed() };
    let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>()).unwrap_or(0);
    // SAFETY: fills `counters` for this process.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: as above; `counters` is `size` bytes.
    let ok = unsafe { GetProcessMemoryInfo(process, &raw mut counters, size) };
    if ok == 0 {
        return (0, 0);
    }
    let mib = |v: usize| u64::try_from(v).unwrap_or(0) / MIB;
    (mib(counters.PagefileUsage), mib(counters.WorkingSetSize))
}

/// Which section sizes and backings open as heaps and take a full-size
/// placed buffer, with the time to open and the memory it costs.
fn sizes(device: &GpuDevice) {
    println!("\n## sizes: section -> heap -> placed buffer of the whole section");
    println!(
        "| size | backing | heap | placed buffer | open ms | commit +MiB | ws +MiB | non-local +MiB |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let sizes = [
        PAGE_SIZE,
        3 * PAGE_SIZE,
        2 * MIB,
        2 * MIB + PAGE_SIZE,
        64 * MIB,
        GIB,
        2 * GIB - PAGE_SIZE,
        2 * GIB,
        2 * GIB + PAGE_SIZE,
        3 * GIB,
        4 * GIB - PAGE_SIZE,
        4 * GIB,
        6 * GIB + 128 * MIB,
        8 * GIB,
    ];
    for size in sizes {
        size_row(device, size, Backing::Committed);
    }
    for size in [PAGE_SIZE, 2 * MIB, GIB] {
        size_row(device, size, Backing::Reserved);
    }
}

/// How many 1 GiB section heaps one device holds open at once, against
/// the non-local budget.
fn heap_count(device: &GpuDevice) {
    println!(
        "
## 1 GiB section heaps held open at once (up to {MAX_PROBE_HEAPS})"
    );
    let mut heaps = Vec::with_capacity(MAX_PROBE_HEAPS);
    for n in 1..=MAX_PROBE_HEAPS {
        let opened = Section::new(GIB, Backing::Committed)
            .map_err(|e| e.to_string())
            .and_then(|s| device.open_section(Arc::new(s)).map_err(|e| e.to_string()));
        match opened {
            Ok(h) => heaps.push(h),
            Err(e) => {
                println!("heap {n}: {e}");
                break;
            }
        }
        let b = device.memory_budget().unwrap_or_default();
        let (commit, ws) = process_memory();
        println!(
            "{n} GiB open: non-local usage {} / budget {} MiB, commit {commit} MiB, working set {ws} MiB",
            b.non_local_usage / MIB,
            b.non_local_budget / MIB
        );
    }
}

fn size_row(device: &GpuDevice, size: u64, backing: Backing) {
    let label = if size.is_multiple_of(MIB) {
        format!("{} MiB", size / MIB)
    } else {
        format!("{} KiB", size >> 10)
    };
    let section = match Section::new(size, backing) {
        Ok(s) => Arc::new(s),
        Err(e) => {
            println!("| {label} | {backing:?} | section: {e} | | | | | |");
            return;
        }
    };
    let (commit0, ws0) = process_memory();
    let nl0 = device.memory_budget().map_or(0, |b| b.non_local_usage);
    let start = Instant::now();
    let heap = match device.open_section(section) {
        Ok(h) => h,
        Err(e) => {
            println!("| {label} | {backing:?} | {e} | | | | | |");
            return;
        }
    };
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let placed = device.place_buffer(&heap, SectionOffset::new(0), size);
    let (commit1, ws1) = process_memory();
    let nl1 = device.memory_budget().map_or(0, |b| b.non_local_usage);
    let info = heap.info();
    println!(
        "| {label} | {backing:?} | ok (flags {:#x}, type {}, cpu page {}, pool {}) | {} | {ms:.1} | {} | {} | {} |",
        info.flags,
        info.heap_type,
        info.cpu_page_property,
        info.memory_pool,
        placed
            .as_ref()
            .map_or_else(ToString::to_string, |_| "ok".to_string()),
        commit1.saturating_sub(commit0),
        ws1.saturating_sub(ws0),
        nl1.saturating_sub(nl0) / MIB,
    );
}

/// A pattern byte for offset `i`.
fn pattern(i: usize, salt: u8) -> u8 {
    u8::try_from((i.wrapping_mul(131) ^ (i >> 16)) & 0xff).unwrap_or(0) ^ salt
}

fn usize_of(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// A 2 MiB section at two addresses: CPU writes through one view reach
/// the GPU, and GPU writes are read back through both views after the
/// fence, with nothing in between.
fn coherence(device: &mut GpuDevice) -> Res<()> {
    println!("\n## coherence (2 MiB section, two views at different addresses)");
    let size = 2 * MIB;
    let section = Arc::new(Section::new(size, Backing::Committed)?);
    let mut space = TitleSpace::reserve(None, 4 * size)?;
    let (a, b) = (
        space.base(),
        TitleAddress::new(space.base().get() + 3 * size),
    );
    space.map(a, &section, SectionOffset::new(0), size)?;
    space.map(b, &section, SectionOffset::new(0), size)?;
    let heap = device.open_section(section)?;
    let placed = device.place_buffer(&heap, SectionOffset::new(0), size)?;
    let vram = device.create_buffer(BufferKind::Default, size)?;
    let readback = device.create_buffer(BufferKind::Readback, size)?;
    let upload = device.create_buffer(BufferKind::Upload, size)?;

    let cpu: Vec<u8> = (0..usize_of(size)).map(|i| pattern(i, 0x11)).collect();
    space.write(a, &cpu)?;
    copy(device, &vram, &placed, size)?;
    copy(device, &readback, &vram, size)?;
    let mut seen = vec![0u8; usize_of(size)];
    readback.read(0, &mut seen)?;
    println!(
        "CPU write via view A -> GPU copy from section: {}",
        verdict(seen == cpu)
    );

    let gpu: Vec<u8> = (0..usize_of(size)).map(|i| pattern(i, 0x5a)).collect();
    upload.write(0, &gpu)?;
    copy(device, &placed, &upload, size)?;
    space.read(a, &mut seen)?;
    let at_a = seen == gpu;
    space.read(b, &mut seen)?;
    println!(
        "GPU copy into section -> CPU read after fence: view A {}, aliased view B {}",
        verdict(at_a),
        verdict(seen == gpu)
    );
    Ok(())
}

fn verdict(ok: bool) -> &'static str {
    if ok { "matches" } else { "DIFFERS" }
}

/// One submission copying `len` bytes from `src` to `dst`, waited for.
fn copy(device: &mut GpuDevice, dst: &GpuBuffer, src: &GpuBuffer, len: u64) -> Res<()> {
    let mut rec = device.record()?;
    rec.copy(dst, 0, src, 0, len)?;
    rec.submit()?;
    Ok(())
}

/// One timed copy: (GPU seconds from timestamps, wall seconds).
fn timed_copy(
    device: &mut GpuDevice,
    dst: &GpuBuffer,
    src: &GpuBuffer,
    len: u64,
) -> Res<(f64, f64)> {
    let start = Instant::now();
    let mut rec = device.record()?;
    rec.timestamp(0)?;
    rec.copy(dst, 0, src, 0, len)?;
    rec.timestamp(1)?;
    rec.submit()?;
    let wall = start.elapsed().as_secs_f64();
    let mut ticks = [0u64; 2];
    device.read_timestamps(&mut ticks)?;
    let gpu = to_f64(ticks[1].saturating_sub(ticks[0])) / to_f64(device.timestamp_frequency());
    Ok((gpu, wall))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "timing figures, not exact values"
)]
fn to_f64(v: u64) -> f64 {
    v as f64
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

fn gbps(bytes: u64, secs: f64) -> f64 {
    if secs > 0.0 {
        to_f64(bytes) / secs / 1e9
    } else {
        0.0
    }
}

/// GPU copy throughput between a section, video memory, and ordinary
/// upload and readback memory; CPU write and read throughput of a view.
fn bandwidth(device: &mut GpuDevice) -> Res<()> {
    let size = BANDWIDTH_BYTES;
    println!(
        "\n## bandwidth ({} MiB, median of {RUNS}, GB/s = 1e9 B/s)",
        size / MIB
    );
    let section = Arc::new(Section::new(size, Backing::Committed)?);
    let mut space = TitleSpace::reserve(None, 2 * size)?;
    let (a, b) = (space.base(), TitleAddress::new(space.base().get() + size));
    space.map(a, &section, SectionOffset::new(0), size)?;
    space.map(b, &section, SectionOffset::new(0), size)?;
    cpu_bandwidth(&mut space, a, size)?;
    let (commit0, ws0) = process_memory();
    let heap = device.open_section(section)?;
    let placed = device.place_buffer(&heap, SectionOffset::new(0), size)?;
    let (commit1, ws1) = process_memory();
    println!(
        "opening the touched 256 MiB heap: commit +{} MiB, working set +{} MiB",
        commit1.saturating_sub(commit0),
        ws1.saturating_sub(ws0)
    );
    let vram = device.create_buffer(BufferKind::Default, size)?;
    let upload = device.create_buffer(BufferKind::Upload, size)?;
    let readback = device.create_buffer(BufferKind::Readback, size)?;
    println!("| copy | GPU GB/s | wall GB/s |");
    println!("|---|---|---|");
    gpu_row(device, "section -> VRAM", &vram, &placed, size)?;
    // The section is cleared so the read below sees what the GPU wrote.
    space.fill(a, usize_of(size), 0)?;
    gpu_row(device, "VRAM -> section", &placed, &vram, size)?;
    gpu_row(device, "upload heap -> VRAM", &vram, &upload, size)?;
    gpu_row(device, "VRAM -> readback heap", &readback, &vram, size)?;
    // VRAM holds the pattern again, for the reads below.
    copy(device, &vram, &placed, size)?;
    read_after_gpu_write(device, &mut space, (a, b), (&placed, &vram))?;
    Ok(())
}

/// CPU reads of a section the GPU just wrote, against reads of one the
/// CPU just wrote.
fn read_after_gpu_write(
    device: &mut GpuDevice,
    space: &mut TitleSpace,
    (a, b): (TitleAddress, TitleAddress),
    (placed, vram): (&GpuBuffer, &GpuBuffer),
) -> Res<()> {
    let size = placed.size();
    let expect: Vec<u8> = (0..usize_of(size)).map(|i| pattern(i, 0x22)).collect();
    // Touched before timing, so only the source's cost is measured.
    let mut out = vec![1u8; usize_of(size)];
    let mut timed_read = |space: &TitleSpace, at: TitleAddress| -> Res<(f64, bool)> {
        let start = Instant::now();
        space.read(at, &mut out)?;
        Ok((gbps(size, start.elapsed().as_secs_f64()), out == expect))
    };
    let (first_b, ok_b) = timed_read(space, b)?;
    println!(
        "first CPU read ever through aliased view B, after the GPU wrote: {first_b:.1} GB/s, content {}",
        verdict(ok_b)
    );
    let (mut gpu_then_read, mut again, mut cpu_then_read) = (Vec::new(), Vec::new(), Vec::new());
    let mut all_ok = ok_b;
    for _ in 0..RUNS {
        space.fill(a, usize_of(size), 0)?;
        copy(device, placed, vram, size)?;
        let (g, ok) = timed_read(space, a)?;
        let (r, _) = timed_read(space, a)?;
        all_ok &= ok;
        gpu_then_read.push(g);
        again.push(r);
        space.write(a, &expect)?;
        cpu_then_read.push(timed_read(space, a)?.0);
    }
    println!(
        "CPU read of view A: first after a GPU write {:.1} GB/s, second {:.1} GB/s, first after a CPU write {:.1} GB/s; content {}",
        median(gpu_then_read),
        median(again),
        median(cpu_then_read),
        verdict(all_ok)
    );
    Ok(())
}

fn gpu_row(
    device: &mut GpuDevice,
    label: &str,
    dst: &GpuBuffer,
    src: &GpuBuffer,
    len: u64,
) -> Res<()> {
    let mut gpu = Vec::with_capacity(RUNS);
    let mut wall = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let (g, w) = timed_copy(device, dst, src, len)?;
        gpu.push(gbps(len, g));
        wall.push(gbps(len, w));
    }
    println!("| {label} | {:.2} | {:.2} |", median(gpu), median(wall));
    Ok(())
}

/// CPU write (first touch, then rewrites) and read throughput of a view;
/// leaves the view holding pattern 0x22.
fn cpu_bandwidth(space: &mut TitleSpace, at: TitleAddress, size: u64) -> Res<()> {
    let src: Vec<u8> = (0..usize_of(size)).map(|i| pattern(i, 0x22)).collect();
    let start = Instant::now();
    space.write(at, &src)?;
    let first = gbps(size, start.elapsed().as_secs_f64());
    let mut writes = Vec::with_capacity(RUNS);
    let mut fills = Vec::with_capacity(RUNS);
    let mut reads = Vec::with_capacity(RUNS);
    let mut out = vec![0u8; usize_of(size)];
    for _ in 0..RUNS {
        let start = Instant::now();
        space.fill(at, usize_of(size), 0)?;
        fills.push(gbps(size, start.elapsed().as_secs_f64()));
        let start = Instant::now();
        space.write(at, &src)?;
        writes.push(gbps(size, start.elapsed().as_secs_f64()));
        let start = Instant::now();
        space.read(at, &mut out)?;
        reads.push(gbps(size, start.elapsed().as_secs_f64()));
    }
    println!(
        "CPU into a view: first-touch copy {first:.1} GB/s; copy {:.1}, fill {:.1}, read {:.1} GB/s",
        median(writes),
        median(fills),
        median(reads)
    );
    let mut heap_dst = vec![0u8; usize_of(size)];
    let start = Instant::now();
    heap_dst.copy_from_slice(&src);
    std::hint::black_box(&mut heap_dst);
    println!(
        "CPU copy between ordinary heap buffers (reference, first touch): {:.1} GB/s",
        gbps(size, start.elapsed().as_secs_f64())
    );
    Ok(())
}

/// What D3D12 refuses, with the debug layer's reason when `debug`:
/// sections whose pages views commit (`SEC_RESERVE`), opened before and
/// after a view commits them.
fn refusals(choice: AdapterChoice, debug: bool) -> Res<()> {
    println!("\n## refusals (a fresh device each; debug layer: {debug})");
    for heap_first in [false, true] {
        let mut device = if debug {
            GpuDevice::with_debug_layer(choice)?
        } else {
            GpuDevice::new(choice)?
        };
        let label = if heap_first {
            "reserved section, heap opened then view mapped"
        } else {
            "reserved section, view mapped then heap opened"
        };
        match reserved_case(&mut device, heap_first) {
            Ok(()) => println!("{label}: works"),
            Err(e) => println!("{label}: {e}"),
        }
        for message in device.debug_messages() {
            println!("  debug layer: {message}");
        }
    }
    Ok(())
}

/// A section with [`Backing::Reserved`], its pages committed by a view,
/// opened as a heap before or after the view; then a CPU write is copied
/// out by the GPU.
fn reserved_case(device: &mut GpuDevice, heap_first: bool) -> Res<()> {
    let size = 2 * MIB;
    let section = Arc::new(Section::new(size, Backing::Reserved)?);
    let mut space = TitleSpace::reserve(None, size)?;
    let early = if heap_first {
        Some(device.open_section(section.clone())?)
    } else {
        None
    };
    space.map(space.base(), &section, SectionOffset::new(0), size)?;
    let cpu: Vec<u8> = (0..usize_of(size)).map(|i| pattern(i, 0x33)).collect();
    space.write(space.base(), &cpu)?;
    let heap = match early {
        Some(h) => h,
        None => device.open_section(section)?,
    };
    let placed = device.place_buffer(&heap, SectionOffset::new(0), size)?;
    let readback = device.create_buffer(BufferKind::Readback, size)?;
    copy(device, &readback, &placed, size)?;
    let mut seen = vec![0u8; usize_of(size)];
    readback.read(0, &mut seen)?;
    if seen == cpu {
        Ok(())
    } else {
        Err("the GPU read other bytes".into())
    }
}
