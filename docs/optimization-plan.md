# Optimization plan: frame rate and memory

**Goal:** 30 fps (33.3 ms a frame) in the world, in under 16 GB of commit and under 8 GB of VRAM.

**Today:**
- **Frame time:** about 1,000 ms on `main`. The best measured stack elsewhere reaches 223 ms (RTX 5090, Linux/Wine). That frame is ~76 ms preparing, ~84 ms GPU and ~58 ms copy-back, run one after the other.
- **Memory:** ~33 GB commit and ~10 GB VRAM, and VRAM creeps upward over long sessions.

This plan merges four audits made at commit `6c488c4`:
1. CPU frame time;
2. RAM and VRAM;
3. GPU-side costs and build settings;
4. a survey of upstream PRs with measured results.

Upstream numbers link to Marvisak/VIctory. Figures marked *est.* come from reading code; everything else was measured by someone, somewhere. **Nothing counts as a win here until it is measured on our own reference machine** (see [Measuring](#measuring)).

## Measuring

Every change in tiers 2–5 needs a before/after: the same scene, a warm cache, medians of at least 3 runs, and the run-to-run spread reported (≥25 ms on every host in upstream threads).

- [ ] **A benchmark scene:** a fixed spot in the prologue reached by `PVI_KEYS`, timed for N frames. A frame-time CSV plus a memory line (commit, VRAM, and our own accounted bytes) every 10 s.
- [ ] **An unaccounted-VRAM counter:** DXGI local usage minus (`TEXTURE_BYTES` + twins + placement heaps + buffer copies). It makes leaks visible.
- [x] **A memory-held line** (diag builds, every 5 s, after the video memory line): title memory copies and the windows outside buffers (count and MB), the snapshot pool, texture staging chunks and buffers, and textures released by the last pass.
- [ ] **Run settings:** `PVI_D3D12_DRED` unset (it costs ~2.5× per frame); `PVI_GPU_TIMING` only for breakdowns (it serialises lists).

## Tier 1: build and runtime settings (no game needed)

| | Change | Effect | Status |
|---|---|---|---|
| 1.1 | Release: fat LTO, `codegen-units = 1`; diag: thin LTO | 5–15% CPU *est.* on the cross-crate frame path | **done**, not yet measured in game |
| 1.2 | `target-cpu=x86-64-v3` (AVX2 is already required); `xtask pgo` adds its flags through `--config`, so they join this one instead of replacing it | auto-vectorised byte loops | **done**, not yet measured in game |
| 1.3 | PGO trained on game runs: write the profile before the process is terminated | +5–15% CPU *est.* | **done:** `pvi_core::write_pgo_profile` runs before every self-termination in instrumented builds; tested in an instrumented test build. The gain is not yet measured in game |
| 1.4 | Opt out of EcoQoS execution-speed throttling | keeps title threads off E-cores | **done** |

What 1.1 and 1.2 measured (RTX 3060 machine, Ryzen 5 5600, 3 runs each):
- **Synthetic benchmarks** (texture layouts, shader guard runs, DXIL bitcode writes): no change beyond run-to-run noise, with identical output checksums. These are small single-crate loops, so LTO has nothing to inline across. The expected gain is on the frame path, which needs a game run to measure.
- **Release build time:** ~60 s → 148 s.
- **Binary size:** 7.9 → 7.5 MB.
| 1.5 | `panic = "abort"` in release | 0–3% | after 1.1–1.4 are measured |
| 1.6 | tracing `release_max_level_info` | small | blocked: the cargo feature would also strip debug logging from `diag` builds |
| 1.7 | `--console series-s` as the default on cards ≤ 12 GB | fork: 257→169 ms, commit 28→23.7 GB | needs a decision |

## Tier 2: proven upstream work

Measured by several testers. Take each one in order, re-measure, and keep it only if it helps on our machine.

1. **Correctness on NVIDIA**, needed to reach a lit world on a 32-lane card: [#3147](https://github.com/Marvisak/VIctory/issues/3147), [#2723](https://github.com/Marvisak/VIctory/issues/2723), [#2703](https://github.com/Marvisak/VIctory/issues/2703). [#2461](https://github.com/Marvisak/VIctory/issues/2461) is already in.
2. **Merged:** [#2958](https://github.com/Marvisak/VIctory/issues/2958): one lane per wave sets the shared mark bit. Faster on four vendors: 871→673, 411→283, 4,734→1,299 ms. Its GPU test (coalesced marks equal per-lane marks) passes on an RTX 3060; not yet measured in game here.
3. [#3312](https://github.com/Marvisak/VIctory/issues/3312) → [#3318](https://github.com/Marvisak/VIctory/issues/3318): buffer copies, page tables and bitmaps in VRAM, with async read-back. 553→~315 ms. Watch for device removal and the VRAM budget.
4. [#2472](https://github.com/Marvisak/VIctory/issues/2472) → [#3197](https://github.com/Marvisak/VIctory/issues/3197) plus the read-mark rule `aef55c74`: batched indirect clamps. 316→223 ms; GPU 155→65 ms.
5. [#3289](https://github.com/Marvisak/VIctory/issues/3289): a refresh takes whole 64 KiB pages. 700→400 ms (4060 Ti).
6. [#3246](https://github.com/Marvisak/VIctory/issues/3246): one page buffer per thread in copy-back.
7. [#2051](https://github.com/Marvisak/VIctory/issues/2051) plus fix `0b22c702`: parallel refresh copies.
8. [#3484](https://github.com/Marvisak/VIctory/issues/3484), then [#3512](https://github.com/Marvisak/VIctory/issues/3512): skip clean bindless textures; heap sync skips slots past the cap.
9. [#3177](https://github.com/Marvisak/VIctory/issues/3177): 2 MiB physical sections. Remap 42.8→5.0 ms a frame.
10. **Opt-ins to A/B before turning them on:**
    - [#3120](https://github.com/Marvisak/VIctory/issues/3120) (overlap);
    - [#3069](https://github.com/Marvisak/VIctory/issues/3069) or [#3199](https://github.com/Marvisak/VIctory/issues/3199) (copy-back; pick one);
    - [#2478](https://github.com/Marvisak/VIctory/issues/2478) (texture refresh interval);
    - [#3438](https://github.com/Marvisak/VIctory/issues/3438) (lazy commit, −23% commit);
    - [#2389](https://github.com/Marvisak/VIctory/issues/2389) (levels on demand, −5 GB VRAM).

**Hold, measured as no gain, worse, or racy:** #3341, #3356, #3139, #3320, #2848, #3343, #3387, #3487, #3102, #3375.

## Tier 3: our own CPU work (preparing and copy-back)

| | Change | Where (`pvi-gpu/src`) | *est.* win | Risk |
|---|---|---|---|---|
| 3.1 | **Done:** each heap's views and page table are walked once per submission until title memory is written (a page table again when the copies change, since the walk rewrites it), and the upload walk takes each heap once. Not yet measured in game (`StepHeapUs`, `StepMemoryUs`, `UploadsUs`). Later: walk only dirty copies | host.rs | 8–15 ms | low |
| 3.2 | Copy-back rewrite: skip the title read on unchanged pages; write only differing 4 KiB sub-pages; open guards in runs; a reused buffer; workers | shadow.rs, watch.rs | 51 → 20–25 ms | low–med |
| 3.3 | Two-phase refresh: guard everything under one `GUARDS` hold, then copy in parallel with no lock | host.rs, watch.rs | 24 → 8 ms | medium |
| 3.4 | A fault-safe user-mode memcpy instead of `ReadProcessMemory`/`WriteProcessMemory` (#1215 measured 1,713→85 ms copy-back) | host.rs:2810 | 15–30 ms | medium |
| 3.5 | Heap mirroring from a CPU descriptor cache with `CopyDescriptorsSimple`; batched bookkeeping | descriptor/host.rs | 18 → 5–8 ms | medium |
| 3.6 | `GUARDS` redesign: atomic protected bitmap, `RwLock` holders, no allocation or kernel calls in the fault handler | watch.rs | most of the 49 ms title-thread queuing | high |
| 3.7 | Write-watch polling for pages written every frame | descriptor.rs, watch.rs | a few ms | medium |
| 3.8 | Per-draw allocations and the global `BUFFERS` lock off the recording path | list.rs, draw.rs | 1–5 ms | low |
| 3.9 | **CPU and GPU overlap:** a completion thread does copy-back; wait only on copies with pending GPU writes | host.rs, queue.rs | up to ~136 ms off the critical path | high |

## Tier 4: GPU time

| | Change | Where | Risk |
|---|---|---|---|
| 4.1 | Copies and tables in VRAM (tier 2.3 first; then GPU_UPLOAD for read-only copies on ReBAR) | host.rs:3911 | medium |
| 4.2 | Write marks: test before the atomic; one lane per distinct word (builds on #2958) | emit/lower.rs | low |
| 4.3 | Read marks once per handle; skipped when no views are left unmade | emit/lower.rs | cache key |
| 4.4 | `nonuniform` only for VGPR addresses (avoids waterfalls on NVIDIA) | emit/lower.rs | low |
| 4.5 | Narrower barriers: real `Barrier()` scopes; drop redundant global UAV barriers | list.rs | medium |
| 4.6 | Depth twins copied in one pass; skip the copy when the target is overwritten | twin.rs | medium |
| 4.7 | Canonical root signatures (samplers in heap slots) | pipeline/host.rs, draw.rs | medium |
| 4.8 | Root CBVs for aligned uniform constant reads | emit/mod.rs | medium |

## Tier 5: memory

| | Change | Where | *est.* saving | Risk |
|---|---|---|---|---|
| 5.1 | **Leak, done:** heap slots still viewing a texture the title released get null views at the next per-frame pass (`resource::release_slots`), so its VRAM goes. Reproduced by `a_slot_viewing_a_released_texture_lets_it_go`, which failed before the fix. Not yet measured in game: confirm on a 10-minute VRAM curve, and time the extra heap walk on frames that release textures | resource.rs | the creep | medium |
| 5.2 | **Leak:** drop slot-held buffer copies on unregister; release `PLACED_TEXTURES` and `LOOSE` entries. Looked at, not fixed yet: (a) a replaced `PLACED_TEXTURES` entry keeps its old title resource, but `texture_at` hands out raw pointers without a reference, used by several threads at once, so releasing the old one can free it under another thread; it needs reference-counted handles first. Eviction already reclaims the old host texture when it's fed from title memory. (b) `LOOSE` 4 MiB windows are never freed, and overlapping windows of different lengths copy the same bytes twice; count them in a game run before choosing a fix | descriptor/host.rs, bindless.rs, resource.rs (`texture_at`), shadow.rs (`loose`) | growth | medium |
| 5.3 | **Done:** the pipeline library is mapped from its file, not read into RAM, and each save is serialized straight into a new version's mapped file, named in `host-pipelines.current` (Windows can't replace a mapped file); older versions go at the next start. Not yet measured in game: commit with a full NVIDIA library, before and after | pipeline/library.rs, pipeline/mapped.rs | 1.7–2.7 GB + the save spike | low–med |
| 5.4 | Trim pools when idle: staging, snapshots, per-list scratch, spare lists | texture.rs, shadow.rs, host.rs, list.rs | ~1–2 GB | low |
| 5.5 | Our own descriptor heap sized to what it holds | descriptor/host.rs, memory.rs | 150–250 MB | medium |
| 5.6 | Lazy depth-twin planes; drop idle twins | twin.rs | ~300 MB | medium |
| 5.7 | Best-fit placement; honest pressure accounting | placement.rs, resource.rs | fragmentation | low |
| 5.8 | Buffer copies committed per tile on first use, or zero-copy via `OpenExistingHeapFromAddress` | shadow.rs, host.rs | 2–6 GB | high |
| 5.9 | Commit title memory on first touch (tier 2.10's #3438 first) | pvi-hle xmem.rs | −23% measured | high |
| 5.10 | Aliased render targets placed in a mirrored heap | resource.rs | 0.1–2 GB VRAM | high |

## Order of work
1. Tier 1.1–1.4 and 1.6 now (no game needed), and the counters from Measuring.
2. Tier 5.1–5.3: leaks and the pipeline library; unit-testable now, confirmed in game.
3. With the game: the benchmark scene, then tier 2 in order, measuring each step.
4. Tier 3.1–3.3, then 3.4–3.5, then 4.2–4.4. Then the high-risk structural work: 3.6, 3.9, 5.8.
