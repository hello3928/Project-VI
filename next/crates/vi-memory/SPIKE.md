# M2 memory spike: sections as D3D12 heaps

Milestone M2 of [`docs/architecture.md`](../../docs/architecture.md): one section, seen by the CPU through views at chosen addresses and by the GPU as a D3D12 heap. These are the measurements. The code is `examples/spike.rs`, `examples/leak_probe.rs` and `tests/gpu.rs`.

## Host

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060, 12 GB, PCIe 4.0 x16 (link gen 4, width 16) |
| Driver | 616.92 (`nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`) |
| OS | Windows 11, 10.0.26200.9974 |
| CPU, RAM | AMD Ryzen 5 5600, 32 GB |
| DXGI budget | local 11,345 MiB, non-local 15,567 MiB |
| Build | `cargo run --release -p vi-memory --example spike` |

## Verdict: go, with caveats (the leak is resolved: open heaps from a view's address)

The mechanism works. A section mapped at chosen addresses, mapped twice (aliased), and opened as a heap shows the same bytes to the CPU and the GPU in both directions, with no copy and no flush. The GPU reaches it at the PCIe rate, the same as through D3D12's own upload and readback heaps.

Four facts constrain the design:

1. **Leak, resolved.** A heap opened from a pagefile-backed section (`OpenExistingHeapFromFileMapping`) and then released does not give back the section's commit, even after the process exits, until Windows restarts. A heap opened from a view of the section (`OpenExistingHeapFromAddress`) does give it back, across process exit too, at the same bandwidth. `GpuDevice::open_section` opens heaps that way (see "Leak" below).
2. **Only committed sections, and they become resident.** `SEC_RESERVE` sections are refused. Opening a section makes all of it resident and counts it against the non-local budget. So GPU-visible memory is committed and resident when it is opened, never lazily.
3. **At most 4 GiB − 64 KiB per heap.** An allocation larger than that (the title asks for about 6.1 GiB of physical pages at once) has to be split across several sections.
4. **No tile mappings.** These heaps are cross-adapter shared, and `UpdateTileMappings` refuses such heaps. A GPU-contiguous range exists only inside one section at contiguous offsets. Pages mapped out of order, or a range that crosses two sections, have to be reached through the page table (one descriptor per section, with the offset looked up per access), or copied.

## What works

| Check | Result |
|---|---|
| CPU writes 2 MiB through view A, then the GPU copies section → VRAM → readback | matches |
| GPU copies upload → section, then the CPU reads after the fence through view A and through aliased view B (no `Map`, no flush) | both match |
| Buffer placed at heap offset 128 KiB (a page offset) | shows that page (`tests/gpu.rs`) |
| Heap properties of an opened section | flags `0x421` (shared, cross-adapter, shader atomics), custom type, CPU page write-back, pool L0 |

## Sizes: what `OpenExistingHeapFromFileMapping` accepts

Each row is a section, opened as a heap, with one buffer placed over the whole section. The +MiB columns are the change caused by opening the heap: process private commit, working set, and DXGI non-local usage.

| Size | Backing | Heap | Placed buffer | Open ms | Commit +MiB | Working set +MiB | Non-local +MiB |
|---|---|---|---|---|---|---|---|
| 64 KiB | committed | ok | ok | 0.3 | 0 | 0 | 0 |
| 192 KiB | committed | ok | ok | 0.3 | 0 | 1 | 0 |
| 2 MiB | committed | ok | ok | 0.4 | 0 | 2 | 2 |
| 2 MiB + 64 KiB | committed | ok | ok | 0.4 | 0 | 3 | 2 |
| 64 MiB | committed | ok | ok | 4.5 | 1 | 64 | 64 |
| 1 GiB | committed | ok | ok | 92.5 | 2 | 1,024 | 1,024 |
| 2 GiB − 64 KiB | committed | ok | ok | 377.5 | 4 | 2,048 | 2,047 |
| 2 GiB | committed | ok | ok | 349.5 | 4 | 2,048 | 2,048 |
| 2 GiB + 64 KiB | committed | ok | ok | 334.6 | 4 | 2,049 | 2,048 |
| 3 GiB | committed | ok | ok | 509.6 | 6 | 3,072 | 3,072 |
| 4 GiB − 64 KiB | committed | ok | ok | 677.0 | 8 | 4,096 | 4,095 |
| 4 GiB | committed | `E_INVALIDARG` (0x80070057) | | | | | |
| 6 GiB + 128 MiB | committed | `E_INVALIDARG` | | | | | |
| 8 GiB | committed | `E_INVALIDARG` | | | | | |
| 64 KiB, 2 MiB, 1 GiB | reserved (`SEC_RESERVE`) | `E_INVALIDARG` | | | | | |

- Any size that is a multiple of 64 KiB works, powers of two or not, up to 4 GiB − 64 KiB. `vi_memory::gpu::MAX_HEAP_BYTES` refuses anything larger before calling D3D12.
- `SEC_RESERVE` is refused whether a view has committed its pages or not. The debug layer gives the reason: *"hFileMapping must be a committed memory region that is not uncached. … SEC_RESERVE = 1"*.
- Opening a heap makes the whole section resident: working set and non-local usage both grow by its size, including pages never touched. That costs about 90 ms per GiB at large sizes (about 170 ms per GiB from 2 GiB up). The section's commit is charged when the section is created (`SEC_COMMIT`), not by opening, and does not appear in the process's private commit.

Twelve 1 GiB heaps held open at once all work. At 12 GiB, non-local usage is 12,311 of a 15,567 MiB budget. Working set grows 1 GiB per heap. Going past the budget was not tried.

## Bandwidth

256 MiB per copy, median of 5 runs. GPU time comes from timestamps around the copy; wall time includes submission and the fence wait. GB/s means 10⁹ bytes per second.

| GPU copy | GPU GB/s | Wall GB/s |
|---|---|---|
| section → VRAM | 25.75 | 25.43 |
| VRAM → section | 26.20 | 25.87 |
| D3D12 upload heap → VRAM (reference) | 26.15 | 25.82 |
| VRAM → D3D12 readback heap (reference) | 25.65 | 25.09 |

A second run gave 25.47 / 25.91 / 25.54 / 25.85 GPU GB/s. A section is as fast for the GPU as D3D12's own system-memory heaps, close to the PCIe 4.0 x16 rate in both directions.

| CPU, through a view of the 256 MiB section | GB/s |
|---|---|
| copy into the view, first touch (demand-zero faults) | 3.2 (other runs: 2.5–2.8) |
| copy into the view (`memcpy`) | 16.7 |
| fill the view (`memset`) | 26.2 |
| copy out of the view | 16.5 |
| copy out, first read after a GPU write, through a view already touched | 16.5 (second read 17.5, first after a CPU write 16.3) |
| copy out, first read ever through a second, never-touched view, after a GPU write | 3.6 |
| reference: first-touch copy between two ordinary heap buffers | 6.9 (other run: 4.7) |

Reading what the GPU wrote costs nothing extra: the first read after a GPU write is as fast as any other. The slow cases are first touches of address space (page-table faults), for the first write into a section and the first read through a new view. A view the title will use heavily can be touched up front.

## Tile mappings

To get one GPU-contiguous range across several sections, the spike placed a reserved buffer (`CreateReservedResource`, created fine with or without `ALLOW_CROSS_ADAPTER`) and mapped its tiles to section-heap pages with `UpdateTileMappings`. The device was removed (`DXGI_ERROR_INVALID_CALL`, 0x887A0001). The debug layer gives the reason: *"UpdateTileMappings does not work with cross-adapter shared heaps."* Heaps opened from file mappings are always cross-adapter shared (flags 0x421), so this path is closed. The probe was taken out of the crate.

Heaps opened from a view's address are cross-adapter shared too (flags 0x421), and refused the same way (tiled resources tier 4, driver 616.92; `vi-gpu`'s `section_tiles_tests.rs`, ignored by default because it removes the device). A heap opened from a view of only part of a section works like one over all of it, so `vi-gpu` reaches title memory spread over sections through one heap per run of consecutive pages (`vi-gpu/src/paged.rs`).

## Leak

A heap opened from a pagefile-backed committed section and then released leaves the section's commit charged, on this driver, even after the process exits:

| Separate process, measured by system `Committed Bytes` before and after it ran | Commit after exit |
|---|---|
| create a 1 GiB committed section, exit (run twice) | +0.03, −0.06 GiB |
| create it, open it as a heap, place a buffer, release everything, exit (run twice) | **+1.03, +0.97 GiB** (still +0.97 three seconds later) |

- **Not this crate's code:** after the release, the D3D12 debug layer's live-object report (`GpuDevice::report_live_objects`) lists only the device's own queue, allocator, list, fence, query heap and timestamp buffer. No heap is alive.
- **Physical memory too:** in-process on the RTX 3060, available physical memory dropped by about the same amount as commit, so the resident pages are kept as well.
- **WARP:** in-process the commit also stays charged on WARP, but in-process numbers are not conclusive: an ordinary `CreateHeap` heap also stays charged until later, which looks like D3D12 deferring destruction. Only the across-exit numbers above prove the leak.
- **This session:** the spike runs added up to about 70 GB of commit that stayed charged (47 GB of commit free at the start, 5 GB at the end), with no process holding it.

`examples/leak_probe.rs` compares the ways D3D12 opens existing memory, at 64 MiB each. In-process, `OpenExistingHeapFromAddress` on a section view (one view of a section, so aliasing still works) left no commit charged, while both file-mapping cases did. Whether it holds across process exit was not measured: by then the machine had almost no commit left, and other processes moved system commit by hundreds of MiB between samples. `examples/leak_probe_address.rs` measures it across exit: a 1 GiB section opened from its view's address in a child process, system commit sampled before and after the child exits (`cargo run --release -p vi-memory --example leak_probe_address`).

### After a restart (2026-11-28, same machine, driver 616.92)

System commit back at 12.3 of 63.9 GB after the restart, so the earlier leak is the driver's and a restart clears it.

| Separate process, 1 GiB section, released, exit | Commit at exit | Commit 3 s later |
|---|---|---|
| opened from its view's address, run 1 | +11 MiB | +129 MiB |
| run 2 | +63 MiB | +403 MiB |
| run 3 | +22 MiB | −145 MiB |
| control, `examples/leak_probe.rs` (64 MiB each), opened from the file mapping | +68 MiB | (stays) |

A leak shows as the section's whole size, +1,024 MiB, staying charged; the address path leaves noise only (the later samples move with programs starting after the restart, in both directions). The control confirms the probe sees a leak. With `open_section` on the address path, three full runs of the crate's tests, GPU tests included, moved system commit by +260 MiB with builds in between, against the size of every heap they open.

Bandwidth through an address-opened heap (`examples/spike.rs`, 256 MiB, median of 5): section → VRAM 25.90 GB/s, VRAM → section 23.65 GB/s; coherence through two aliased views as before.

## What this changes in the architecture

- The section-and-view side (`TitleSpace`, the page table, aliasing) stands as designed.
- The GPU side opens section memory as heaps from a view of the whole section (`OpenExistingHeapFromAddress`), which does not leak; never from the file mapping.
- GPU memory is committed and resident when it is opened: the memory goal ("the title's own memory plus a bounded overhead") holds, but nothing GPU-visible can be committed lazily the way the old runtime's `SEC_RESERVE` sections were.
- Title allocations over 4 GiB − 64 KiB are split into several sections. GPU-side contiguity across sections, or across pages mapped out of order, comes from the page table, not from the heap.

## Not measured

- Whether `OpenExistingHeapFromAddress` on a view avoids the leak across process exit, and whether a restart returns the leaked commit.
- Behaviour past the non-local budget, and whether `Evict` releases a section heap's residency.
- Shader reads and writes (only copies were used), and atomics on the heap.
- WARP bandwidth, and other GPU vendors.
