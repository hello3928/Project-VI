# Project VI `next`: architecture

`next/` is Project VI written from scratch: a new runtime for the Xbox Series X|S build of Grand Theft Auto VI on Windows, designed around what the first one taught us. The code in `crates/` stays in the repository, runnable, as the reference that `next` is measured against, until `next` matches it. Then it is deleted.

This document says what `next` is for, what it does differently and why, and in what order it gets built. A decision here changes only with a measurement that shows it is wrong.

## Why from scratch

These are the problems we measured or found in the current runtime, on an RTX 3060 (driver 616.92, Windows 11, title 1.0.2.1) and in four code audits:

| Problem | Where it comes from |
|---|---|
| A frame costs about 220 ms on a fast machine, and the CPU part is the larger share: preparing submissions ~76 ms, copying GPU writes back ~58 ms (measured on the old runtime) | Every GPU buffer the title uses has a **host copy** that is kept in sync by page guards, faults, refreshes and copy-back |
| 2–6 GB of extra memory commit, and video memory that grows over a session | The host copies, pools that keep their peak size, descriptor slots that keep released textures alive |
| CPU and GPU never work at the same time | Each submission waits for the GPU, then copies back while holding a lock |
| The title writes descriptors past index 1,000,000, NVIDIA's limit; 374,000 such writes are dropped in the first 30 seconds of a run | Host descriptor heaps mirror the title's heaps slot for slot, so they must be as large as the title's |
| The GPU hangs on the loading screen, and the release build cannot say which command | No command-level breadcrumbs outside diagnostics builds |
| Out of commit on a 32 GB machine with a 12 GB paging file | Everything above, on top of the title's own ~13.5 GB |
| One 460 KB source file translates every shader instruction | The translator grew one instruction at a time, written by many agents |

Most of these come from one decision in the current runtime: title GPU memory is ordinary process memory, and the host GPU gets a copy of it. `next` removes that decision instead of optimising around it.

## Goals

1. **Correct before fast**, and fast by design rather than by patches: no work per frame that is proportional to how much memory the title has, only to what it changed.
2. **Stable:** a GPU hang or a crash always says what was running, in every build.
3. **Memory:** the title's own memory plus a bounded, measured overhead. Every pool has a ceiling and a log line.
4. **NVIDIA and AMD as equals:** 32-lane and 64-lane waves, heap limits and ReBAR are designed for, not discovered later.
5. **Readable:** every crate has one job, every module says what it is for, and no file grows past a size a reviewer can hold in their head.

## Non-goals

- Other titles. Platform code stays title-neutral where that costs nothing, but GTA VI is the only target.
- Running on Linux or under Wine. Windows 10/11 x64 only, as today.
- Being a general Xbox emulator. The title's x86-64 code runs natively; we supply the platform underneath it, as today.

## The central decision: one memory, seen by CPU and GPU

On the console, CPU and GPU share one memory, and the title writes vertex data, constants, descriptors and textures with plain CPU stores. On a PC they are two memories.

**The current runtime** gives the title ordinary memory and keeps a host copy for the GPU. Knowing what changed needs read-only guards and a fault handler; using it needs a refresh before each submission; shader writes need a copy back after it. That is the 76 + 58 ms and the 2–6 GB.

**`next`** allocates the title's GPU memory itself, because the console memory API is ours (`XMemAlloc`, physical pages, their mappings). It backs that memory with **sections** (pagefile-backed file mappings):

- **CPU side:** the title sees views of the sections at the addresses it asked for (`MapViewOfFile3` into placeholders). Physical pages mapped at several addresses are several views of one section, which is exactly what aliasing means on the console.
- **GPU side:** each section is also a D3D12 heap (`ID3D12Device3::OpenExistingHeapFromFileMapping`), and buffers placed in it are the title's memory. The GPU reads and writes the bytes the CPU sees: no copy, no change tracking, no copy-back.
- **Address translation:** a title GPU address is a section and an offset. Shaders that compute addresses look up a small table (one entry per 64 KiB page, as now), but every entry points into the real memory.

The cost is that the GPU reads this memory over PCIe (about 25 GB/s on PCIe 4.0 x16) instead of from video memory (360 GB/s on an RTX 3060). That is acceptable for what the CPU writes every frame (constants, dynamic vertices, descriptors), which PC games keep in upload memory anyway. It is not acceptable for what only the GPU touches: render targets, GPU-written buffers, static geometry and textures. Those get a **video-memory home**:

- **Textures** are stored in the console's tiled layouts, which a PC GPU cannot sample, so they need a host texture anyway. A compute pass detiles them on the GPU from the section, not on the CPU. A texture is detiled again only when its memory is written: by the title through the APIs we implement (file reads, DirectStorage, copies), or, for direct CPU stores, by write tracking limited to texture memory. Where this stands, and what is missing: [textures.md](textures.md).
- **Render targets and GPU-only buffers** live in video memory, and the section holds their bytes only when the CPU or a different view needs them, found by the same rule.

Which resources move to video memory is a policy measured in the world, not a guess. The mechanism is fixed by milestone M2.

**This decision has to be proven before anything is built on it.** Milestone M2 is a spike on the RTX 3060: a section mapped at chosen addresses and aliased, opened as a D3D12 heap, written by the CPU and read by a shader, written by a shader and read by the CPU, with bandwidth numbers. If it fails, this document changes before any other code is written.

**M2 result (RTX 3060, driver 616.92; `crates/vi-memory/SPIKE.md`): it works.** CPU and GPU see each other's writes through a section in both directions, through aliased views too, with no copy and no flush, and the GPU reaches it at the PCIe rate (25.8 GB/s in, 26.2 GB/s out, the same as D3D12's own upload and readback heaps). What the design must take into account:

- **Heaps are opened from a view's address** (`OpenExistingHeapFromAddress` on a view of the whole section), which gives the commit back on release, across process exit too. Opening the section's file mapping (`OpenExistingHeapFromFileMapping`) keeps its commit charged after release, even after the process exits, until Windows restarts, so it is never used.
- Only fully committed sections can be heaps, and opening one makes it resident: title GPU memory is committed and resident when the title allocates it, never lazily.
- A heap holds at most 4 GiB − 64 KiB, so a larger title allocation is several sections.
- Tile mappings are refused on these heaps, opened from a file mapping or from a view's address alike (both are cross-adapter shared; the device is removed), so GPU-side contiguity exists only within one section. Shaders reach title memory through the page table (one descriptor per section, the offset looked up per access), which the design already uses.
- A view cannot be cut, joined or replaced in place (placeholders join, views do not: `src/os.rs` tests it), so memory the title remaps a page at a time is one view per 64 KiB page: physical pages. Pages mapped side by side as views never become one view again without showing nothing in between, however long they stay as they are. A view costs about 300 bytes of nonpaged pool; mapping a page is a placeholder split and a map of about 1.6 us each, no faster in any order or across threads, and unmapping one 2 to 4 us (`examples/view_cost.rs`; a million views at once still map), so console memory holds at most 2^18.
- In the title's first minutes the views peak at about 113,700 (`MemoryStats::views_made` counts what made them). 99,776 are one mapping of a whole physical allocation at one address, in page order, which takes about 0.33 s of the boot; most of the rest are aliases of its pages elsewhere, mapped and unmapped a few to a few thousand pages at a time. Mapping each run of consecutive pages as one view would hold fewer than 100 views, but in one run the title then changed nine such runs in part, which cuts them; even keeping it to runs of 1,024 pages or more, which the title did not change in that run, nothing but its behaviour so far says it never will, so physical pages stay one view each. Committed allocations, where the title's GPU buffers lie, stay one view each (about 40 views), so such a buffer is one heap. Buffers in physical pages (one of 174 MiB is read every frame) are a heap per run of consecutive pages of one section, a view of that part of the section opened as a heap, and are copied only for a range no run holds whole ([textures.md](textures.md), "Copied buffers").

## Other decisions

### Descriptors: sized to what is used, not to the title's heap

The title writes descriptors as raw 32-byte words into heaps in its memory, and shaders index them. The current runtime mirrors each heap slot for slot, so a title heap of 1.1 million slots cannot fit NVIDIA's 1,000,000.

`next` translates descriptors **on use**: a host heap is a cache of the descriptors draws actually reference, and a table maps each title index to its host slot. Shaders index through the table (one extra load, cached). The host heap is as large as the working set, which is far below a million, and replaced textures release their slots when no table entry names them, so a slot can never keep a texture alive.

A program that computes the index it reads does not say which descriptor it will use. Sampler heaps are small (the title's has 128 samplers), so a sampler table read at computed indices is made whole, once per recording; the title's text and menu backgrounds sample that way. Views read at computed indices are not made by the binding yet: they read what earlier draws made.

### Submission: the CPU never waits for the GPU

Title command lists are translated into host command lists on the title's thread, as now, and submitted to a queue that **returns at once**. Title fences become host fences. The CPU waits only where the title itself waits (a fence or a query it reads). With no copy-back there is nothing to do after a submission completes.

What a list may read (a descriptor slot, a released resource's host object, the page table's views, a staging buffer) is kept for it, and reclaimed with no wait: each item carries an epoch and the set of pool lists that may read it (the lists that used it, plus, for what the title released, those in flight then), and it is free once none of those lists holds a recording at or below its epoch, being recorded or not yet complete on the GPU (`crates/vi-gpu/src/submit/reclaim.rs`). A single epoch for the whole pool would be simpler, but the title keeps one recording open for the whole run, which would hold everything after it.

### Every GPU failure names its command

All builds record breadcrumbs: one marker per draw and dispatch with the pipeline's shader hashes, written to a buffer that survives a device removal (`WriteBufferImmediate`), plus DRED auto-breadcrumbs and page-fault reporting. A hang always reports the last completed command and the first unfinished one.

### Shaders: GFX10 to HLSL, compiled by DXC

The current translator writes DXIL bitcode itself: correct (98.6 % of programs make a pipeline on the RTX 3060), but about 50,000 lines and hard to change. `next` translates the console's GFX10 machine code into **HLSL** and compiles it with DXC:

- The output is readable, so a wrong translation can be inspected, edited and tested by hand.
- DXC optimises, validates and signs; we do not maintain a DXIL writer.
- Wave size is explicit (`[WaveSize]`), and 32-lane hosts get their own lowering of 64-lane programs from the start.

The cost is compile time: tens of minutes for the title's ~26,000 programs on a 6-core CPU, once, into the cache, and ahead of time with `translate --cache`. Milestone M4 measures it. If a program needs something HLSL cannot say, that program gets a DXIL-level fix, not the whole translator.

The pipeline is fixed: decode → SSA IR → control-flow structuring (lane masks become per-lane conditions) → resource tracing → HLSL. Each stage is its own module with its own tests, and no file holds more than one stage.

### Ahead of time first, just in time as the fallback

The title's CPU code needs no translation: it is x86-64 and runs natively. Shaders and pipelines do, and a DXC compile plus a pipeline build takes tens of milliseconds, more than a 33 ms frame can spare. So:

1. **Ahead of time** (`translate --cache --pipelines`, before playing): every shader in the title's pack is translated and compiled, and every pipeline whose state is known is built, into the cache and the pipeline library.
2. **Just in time, never on the render thread**: a shader or pipeline the cache does not have (built by the title at run time, or a render state first seen in the game) is compiled on worker threads. Its draws are skipped until it is ready, a frame or two, and the title never waits for a compile.
3. **Learning**: every pipeline built in the game is recorded, and the next ahead-of-time build includes it, so later sessions compile almost nothing in the game.

Skipped draws are counted per frame (rate-limited), so a miss shows up in the diagnostics instead of as a stutter.

### Console APIs: one module per API family, each with its contract

`vi-hle` implements the console's system APIs (kernel, memory, threads, files, time, audio, input, the GDK runtime). Every exported function is listed in one table with its module and its status (implemented, host pass-through, stub). Each module starts with the contract it implements, in its own words, and says what is unknown and what it does then.

### Threads and locks

Title threads are host threads, as now. Our own work runs on a fixed set of threads: one submission thread, a worker pool for shader compiles and texture detiling, and a file I/O pool for DirectStorage. Nothing of ours is called from a fault handler, with one exception, for one path: Windows cannot cut a mapped view in place, so unmapping part of a view unmaps all of it and maps the parts that stay back, and a title thread touching those parts in between faults. Physical pages are mapped one view per page, so unmapping or replacing them never cuts a view. A committed allocation stays one view, and decommitting part of one, or mapping physical pages over part of one, still cuts it; for that path only, a vectored handler in `vi-memory` (`console::gaps`), registered by the first such cut, waits out a fault in the cut view and retries it. It takes no lock, allocates nothing, and passes on every other fault. The title made no such cut in 13 runs of its first two minutes, so no handler was registered. No lock is held across a system call. Data that many threads read and few write is copied on write, not locked.

### Errors, logs and limits

- Every pool has a ceiling and reports its size in one diagnostics line per second.
- A warning that can repeat is counted and logged once per second with its count, never once per occurrence (the 374,000 heap warnings in 30 seconds are a lesson).
- A crash, a panic or a GPU failure is written to `crashes.log` with the module and offset, and the last GPU commands.
- `PVI_FRAME_TIMING=1` adds the frame breakdown to the ten-second lines, in every build: frame lengths (median, 90th percentile, longest), spans of our own work per frame (present, submission, binding, texture checks, hashes and uploads, pipeline builds, mapping lookups), the GPU's time on our lists from timestamps, every console export and D3D12.X method by time, and a sampling profiler's view of which threads use the CPU and in which module (`vi_core::timing`, `vi_gpu::timing`, `apps/vi-cli/src/profile.rs`). Unset, it costs one load per span.

## What carries over

`next` is new code. What it keeps is knowledge, and the current code is where that knowledge is written down. As the same GPL-3.0 project we may read and borrow from it, credited in the commit when we do:

- the console's formats: texture tiling, BCPack, XMA and Opus framing, the shader container layout;
- the behaviour the current HLE learned by running the title (call order, what it expects returned);
- its tests: they run on the old code, and their inputs and expected results are a specification `next` must also meet;
- the measuring tools: the shader census, the frame budget, PGO.

Rule #1 does not change: nothing from the game enters the repository, in `next/` as everywhere ([docs/asset-policy.md](../../docs/asset-policy.md)).

## Crates

| Crate | Job |
|---|---|
| `vi-core` | Config, paths, the asset-policy guard, logging with rate-limited warnings |
| `vi-image` | PE32+ parsing, mapping, import binding, TLS, the crash reporter |
| `vi-memory` | Title memory: sections, views at title addresses, aliasing, the page table GPU and CPU share |
| `vi-hle` | Console APIs, one module per family |
| `vi-gpu` | D3D12.X objects and command lists → host D3D12: descriptors on use, submission, breadcrumbs |
| `vi-shader` | GFX10 → HLSL, compiled with DXC, cached |
| `vi-formats` | Texture layouts and detiling (CPU reference and GPU compute), BCPack, audio codecs |
| `vi-game` | GTA VI: build identities, formats, hooks |
| `apps/vi-cli` | The command line; its binary is `pvi-next` until it replaces `pvi` |

`vi-memory` is new and sits under both `vi-hle` (which allocates) and `vi-gpu` (which reads), because memory is the one thing both sides share.

## How we know it works

- **The old runtime is the oracle.** For the same input, `next` must give the same answer: the same shader result on the GPU for the same synthetic program, the same API results for the same calls, the same translated texture bytes.
- **Synthetic tests** in every crate build their own inputs (console instruction words, descriptors, PE images). Tests that need the user's files read their paths from the environment and skip when unset, as now.
- **The census** (`translate --validate --pipelines`) runs over the user's shader pack for every translator change. `next` replaces the old translator only at a pipeline coverage of at least the old one's 98.58 %.
- **Game runs** measure the frame budget, memory commit and video memory every 10 seconds, in the same form for old and new, medians of 3 runs.

## Milestones

| | Milestone | Done when |
|---|---|---|
| M0 | Workspace | `next/` builds, lints and tests in CI; this document is agreed |
| M1 | Load | `pvi-next run` maps the title and its DLLs and binds every import, with 0 missing, as `pvi run` does today |
| M2 | Memory spike | On the RTX 3060: a section aliased at chosen addresses, opened as a D3D12 heap, written and read by CPU and GPU, bandwidth measured. **Go or no-go for the central decision** |
| M3 | Boot | The title runs to its first window on `vi-hle`, and its API calls match the old runtime's up to there |
| M4 | Shaders | The HLSL translator reaches the old translator's census on the user's pack; compile time measured |
| M5 | First frames | Menus render at the title's 30 fps |
| M6 | World | Past the loading screen where the old runtime hangs, into the prologue; frame budget and memory measured against the old runtime |
| M7 | Replace | `pvi-next` becomes `pvi`, and `crates/` is deleted |

M1 and M2 do not depend on each other and can be worked on at the same time.

## Open questions

These are measured, not argued:

1. Does `OpenExistingHeapFromFileMapping` accept sections at the sizes and alignments the title asks for (M2)?
2. How fast does an RTX 3060 read and write a section over PCIe, and do GPU writes reach the CPU's view without a flush (M2)?
3. Which resources does the title write from the CPU after creation, and how often? This decides what may live only in video memory (M5, M6).
4. How long does DXC take for the title's shaders, and is its output as fast as the old translator's (M4)?
5. Does the title read back GPU-written memory with the CPU outside the cases we can see through its API calls (M6)?
