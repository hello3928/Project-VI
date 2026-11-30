<div align="center">

<img src="docs/assets/project-vi-logo.png" alt="Project VI" width="560">

**Grand Theft Auto VI (Xbox Series X|S), running natively on Windows, from your own dump.**

Rewritten for speed and stability: NVIDIA GPUs, frame rate and memory first.

[![Status](https://img.shields.io/badge/status-pre--alpha-orange?style=for-the-badge)](#-status)
[![World FPS](https://img.shields.io/badge/world-~1%E2%80%934.5%20fps-red?style=for-the-badge)](#-performance)
[![Shaders](https://img.shields.io/badge/shaders-98.6%25%20on%20NVIDIA-brightgreen?style=for-the-badge)](#-translation-coverage)
[![Rewrite](https://img.shields.io/badge/rewrite-M3%20booting-yellow?style=for-the-badge)](#-the-rewrite-next)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue?style=for-the-badge)](LICENSE)

[![Rust](https://img.shields.io/badge/rust-1.98.1-dea584?logo=rust&logoColor=white)](rust-toolchain.toml)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-0078d4?logo=windows&logoColor=white)](#-getting-started)
[![D3D12](https://img.shields.io/badge/Direct3D%2012-SM%206.6%20%2B%20mesh%20shaders-76b900)](#requirements)

[Status](#-status) •
[Rewrite](#-the-rewrite-next) •
[Coverage](#-translation-coverage) •
[Performance](#-performance) •
[Roadmap](#-roadmap) •
[Getting started](#-getting-started) •
[Project VI additions](#-what-project-vi-adds) •
[Contributing](#-contributing)

</div>

> [!IMPORTANT]
> **Not playable yet.** The game boots, runs its menus at 30 fps, loads the world and reaches the prologue with the graphics fully drawn, but the world runs at about **1 to 5 frames per second**, depending on the GPU and the patches applied.

> [!NOTE]
> Project VI contains **no game files** and never will ([asset policy](docs/asset-policy.md)). You need your own dump of the game. This project is not affiliated with Rockstar Games, Take-Two Interactive or Microsoft. *Grand Theft Auto* is a trademark of Take-Two Interactive.

---

## 📊 Status

*As of 2026-11-28. This section is the current runtime (`crates/`); the from-scratch rewrite has [its own section](#-the-rewrite-next).*

The title's own x86-64 code runs unchanged inside our process. Project VI supplies the Xbox platform underneath it and converts the title's data for the PC: shaders and pipelines ahead of time where it can, everything else on first use. See [docs/architecture.md](docs/architecture.md).

### Game progress

| Stage | State | Notes |
|---|:---:|---|
| Boot and first-boot screens (accessibility, language, settings, legal) | ✅ | 30 fps |
| Intro video with sound | ✅ | |
| Start screen, profile and saves | ✅ | Saves survive a kill at any step |
| Loading into the world | ✅ | About a minute from an SSD |
| Intro cutscene | 🟡 | About 1 fps. Textured, lit characters, buildings, sky, depth of field, credits. Missing: ray-traced shadows and indirect light |
| Prologue | 🟡 | Reached and fully drawn, at about 1 fps |
| Playable frame rate (30 fps) | ❌ | See [Performance](#-performance) and [Roadmap](#-roadmap) |

### Subsystems

| Subsystem | State | Works today | Still missing |
|---|:---:|---|---|
| Loader | ✅ | The title's exe and DLLs run in-process; crash reports in `crashes.log` | — |
| Runtime services | 🟡 | Offline user, licences, packages, saves, text entry | Speech is silent; the text dialog and relaunch are untested live |
| Network | ✅ | Offline by design | — |
| Files and streaming | 🟡 | Archives and streamed data; zlib and BCPack decoded in parallel | Loading is limited by writes into title memory |
| Input | 🟡 | XInput pads, keyboard as a pad | Trigger rumble |
| Audio | 🟡 | Menu, video and loading sound; XMA and Opus decode | Reverb is silent |
| GPU: menus | ✅ | Draws, compute and presentation on D3D12 | Frame pacing drifts on one screen |
| GPU: world | 🟡 | Mesh pipelines, indirect execution, bindless heaps, pipelines prebuilt and cached on disk | Ray-tracing structures are never built; about 1 s a frame; real queries, HDR |
| Shaders | 🟡 | Console GPU code recompiled to DXIL, cached on disk | See [Translation coverage](#-translation-coverage) |
| Textures | ✅ | Console tiling and detiling for the modes the title uses | Render-target metadata planes |
| Series S mode | 🟡 | Runs with the PC FidelityFX upscaler | The title's own upscaler DLLs: six passes untranslated |

✅ works  🟡 works with gaps  ❌ not yet

---

## 🧱 The rewrite (`next/`)

Project VI is being rewritten from scratch in [`next/`](next/), designed around what the current runtime taught us. The central change: the CPU and the GPU share **one copy** of the game's memory, so the shadow copies, change tracking and copy-back that cost the current runtime most of its frame time and gigabytes of memory are gone. Every line follows a strict [coding standard](next/docs/coding-standard.md) in the spirit of NASA/JPL's *Power of Ten*: no recursion, bounded loops, no allocation on hot paths, no leaks. See [next/docs/architecture.md](next/docs/architecture.md).

*As of 2026-11-30, on an RTX 3060 (driver 616.92) and title 1.0.2.1. About 108,000 lines of Rust and 1,059 tests, all passing under `clippy -D warnings` with pedantic lints.*

### Milestones

| | Milestone | State | Where it stands |
|---|---|:---:|---|
| M0 | Workspace, architecture, coding standard | ✅ | CI builds, lints and tests `next/` on its own |
| M1 | Load: map the title, bind every import | ✅ | All 924 imports of the title and its DLLs bind |
| M2 | Memory: one copy shared by CPU and GPU | ✅ | Works at full PCIe speed (25.9 GB/s in, 23.7 GB/s out), no leak across process exit; remaps never leave a gap another thread can fault in |
| M3 | Boot: the title runs to its first window | ✅ | The title runs its frame loop and presents steadily at about 29 fps (3,298 frames over 113 s, no device removal), crash-free over 12 runs in a row |
| M4 | Shaders: translate the title's programs | 🟡 | Decode 100 %, structuring 99.2 %, HLSL emitted for 87.8 % (below; mesh outputs packed to what the pixel program reads where they pass the host's 32 KiB, group barriers counted per thread through exchanges and the lanes' joins, image descriptors a path takes from table entries bound, ballots of lanes not running taken where they run, scalars left by loops and joined after them taken from the wave) |
| M5 | First frames: menus at 30 fps | ✅ | The title's first menu screen shows after its first scene load, which now comes 8 to 12 s in (it took 2.5 to 3 minutes at 6 fps), and holds the title's 30 fps: frames 33.3 ms at the median and 33.6 ms at the 90th percentile, 20 ms of each spent waiting for the frame clock, 21 draws and a compute dispatch a frame (`PVI_FRAME_TIMING`, 3 runs). 6-minute runs end with no crash or exception, teardown included. What it took is in `next/docs/textures.md` ("Why the presented frame was black"); page mappings into the tiled heap are made in title memory |
| M6 | The world, measured against the current runtime | 🟡 | With presses from `PVI_INPUT_SCRIPT`, the title gets through every first-boot screen (intro video, settings, legal notices, privacy and terms) at 30 fps with its text whole, saves its settings (game saves), and from then on boots straight into its first load and the opening scene, about 100 s in, whose audio plays. 400-second runs there end only at Ctrl+C, with no device removal or exception, teardown included, at about 13 GiB of private memory. The scene presents black at 3 to 5 fps (frames 180 to 260 ms): about 25,000 of its draws and dispatches a second have no host pipeline (refused shader programs). Mesh pipelines are made (pipeline state streams, of containers and of raw programs), the translator emits most mesh programs (group barriers counted per console wave), and the scene draws them: 58 and 109 mesh dispatches a frame on average over two 300-second runs, with no device removal, at 5.5 and 2.7 fps over the scene (3.4 fps with mesh pipelines off). What removed the device was a raw buffer view off a 16-byte boundary, which D3D12 does not allow; such a view now gets a null view. Why the frame is black (`PVI_TRACE_PRESENT`): before the scene, the one draw that composites into the back buffer has a refused vertex program; in the scene, nothing the host runs writes the back buffer at all, so its writer is one of the refused dispatches. Indirect mesh dispatches now run (their group counts checked on the GPU first), indirect arguments a copy wrote are read in the state D3D12 asks, and whole-texture copies between targets of other uses are made. What it took is in `next/docs/textures.md` and the commits: computed-index sampler tables, the store, game save and feature areas, sRGB textures written through views, list upload memory, copies, queries and mesh dispatches, and a command list pool of 512 |
| M7 | Replace the current runtime | ❌ | |

### Progress

| Area | Done | Progress |
|---|---:|---|
| Imports bound (`pvi-next run`) | 924 / 924 | `████████████████████` 100 % |
| Shader programs decoded | 26,698 / 26,698 | `████████████████████` 100 % |
| Shader programs structured | 26,495 / 26,698 | `███████████████████░` 99.2 % |
| Shader programs translated to HLSL | 22,399 / 25,516 | `██████████████████░░` 87.8 % |

The shader counts come from the user's own shader pack, over every program in it: 22,399 emit in an emission census of this tree, 904 of them mesh programs over the host's 32 KiB of outputs by rows, counted as packed for a pixel program that reads everything they export. DXC has not been run over all of them on this tree: each change's newly emitting programs validated when it was made (28 for the copied dwords of table descriptors, 904 for the packed mesh outputs, 797 for the group barriers, 104 for the ballots of lanes not running, 177 for the image descriptors, 13 for the loops every lane leaves together), as did samples of the rest, and one pixel program failed in an earlier pass (a loop DXC finds no exit from). Per stage, emitting: compute 633 of 1,529 (wave32) and 844 of 1,151 (wave64), mesh 7,877 of 8,291, pixel 994 of 1,121 (wave32) and 10,167 of 10,916 (wave64), vertex 1,884 of 2,118, and none of the 390 geometry and export ones. A scalar a loop leaves that only a helper lane of a pixel wave may hold is refused (154 programs); 111 pixel programs that run helper lanes and take a scalar joined after a branch from the wave emit with the same limit, and up to 6,572 pixel programs have both a whole-quad region and a wave operation, whose host form does not see helper lanes (how many it changes is being measured). A lane read of a lane that is not running (about 1,400 programs) can still give an undefined value; the fix is in work. A group barrier the group's console waves reach apart (in most mesh programs, the first lane's output request) is counted per wave, as the console counts it: every host thread meets one host barrier per barrier of its console wave, a barrier one lane reaches is run by its whole wave, and a thread that ends keeps meeting barriers until the group has ended (`next/docs/shader-abi.md`, "Group barriers"). A wave exchange after such barriers is taken where every thread has met as many of them, the arms of a producing and a consuming wave's branch written in the order that makes it so; a barrier every thread reaches once (after a loop its lanes leave apart) is the group's; and whether a block's lanes reach it alike is decided from the last such block. Of the title's raw programs saved at boot, 5,745 of 7,498 distinct mesh programs emit (none before the barriers; a sample of 40, and the 7 whose refusal skipped the most draws in the opening scene, validate). Of the title's ray-tracing structure builder's DLL, whose programs are not in the pack, 36 of 52 emit and validate (none before: float atomics, root arguments past the user SGPRs, 64-bit multiply-adds). The largest refusals left are a `v_writelane_b32` to a lane that may not run whose register a vector read later sees (553), a sampler built in code (243) and a `s_andn2_b64` ballot of lanes not running (167); 17 mesh programs are over 32 KiB packed too.

### Crates

| Crate | State | What it has |
|---|:---:|---|
| `vi-core` | ✅ | Config, the repository guard, rate-limited warnings |
| `vi-image` | ✅ | PE parsing, mapping, relocation, import binding, TLS, crash reporter. Every image of the title maps and binds |
| `vi-memory` | ✅ | Sections shared by CPU and GPU, the console memory API, the page table |
| `vi-hle` | 🟡 | Threads, sync, files, memory, audio, input, offline networking, DirectStorage, the GDK runtime areas, run-time DLL loading, an always-responsive window |
| `vi-formats` | ✅ | Texture layouts and tiling, BCPack, zlib, XMA2, Opus, each checked against a reference |
| `vi-shader` | 🟡 | Container, GFX10 decoder, CFG, SSA, structuring, resource tracing, HLSL, DXC |
| `vi-gpu` | 🟡 | Descriptors on use, submission without waiting, breadcrumbs, zero-copy buffers, pipelines, textures, render targets, present |
| `pvi-next` | 🟡 | `run` maps, binds and runs the title |

---

## 🧩 Translation coverage

*The current runtime (`crates/`). The rewrite's shader progress is [above](#progress).*

Shaders are the part most likely to break a picture: a program that doesn't translate means its draws are dropped.

### On a 32-lane GPU (NVIDIA, Intel)

NVIDIA and Intel GPUs run 32 lanes per wave. Console compute programs that need 64 run as two 32-lane halves (the wave64 work); vertex, pixel and mesh waves are sized by the driver.

Measured on an RTX 3060 (driver 616.92, Windows 11, title 1.0.2.1): `pvi translate --validate --pipelines` over `shaders.rpf`, the executable and the title DLLs, every program checked by the validator and created as a pipeline on the GPU.

| Stage | Before wave64 halves | Now: validated | Now: pipelines | Coverage (pipelines) |
|---|---:|---:|---:|---|
| Vertex + pixel | 14,258 | 14,258 | 14,258 / 14,259 | `████████████████████` 99.99 % |
| Mesh | 8,765 | 8,694 | 8,765 / 8,765 | `████████████████████` 100 % |
| Compute | 2,328 | 2,398 | 2,398 / 2,763 | `█████████████████░░░` 86.8 % |
| **All programs** | **25,351 (98.31 %)** | **25,350 (98.31 %)** | **25,421 / 25,787** | `████████████████████` **98.58 %** |

- **Compute:** +70 pipelines over the previous `main`, program by program, and none lost. Every compute program that emits now also validates (1,985 did before).
- **Still refused, compute:** 345 programs exchange data across the two halves (149 one-wave LDS without a barrier point, 114 64-bit masks read as data, 82 cross-half operations). `PVI_WAVE32_APPROX=1` translates them approximately (a ballot counts 32 lanes, not 64), so it stays off by default. 20 more need other translation work.
- **Mesh:** 71 programs fail validation (vertex plus primitive output over 32 KB, a D3D12 limit), though the driver creates their pipelines.
- 195 geometry programs (not counted above) address a resource through an SGPR that is no root parameter.
- The validator is the Windows SDK's (10.0.26100).

---

## ⚡ Performance

The title caps itself at **30 fps**, so the target is **33.3 ms a frame**. Measured in the world:

| GPU | OS | Build | Frame time | FPS | Source |
|---|---|---|---:|---:|---|
| **NVIDIA RTX 3060 12 GB** | **Windows 11** | **Project VI** | *measuring* | — | Project VI |

### Memory

| Resource | Needed in the world |
|---|---|
| Windows commit (RAM + paging file) | ~33 GB. With 32 GB of RAM, enlarge the paging file |
| Video memory | ~10 GB. 8 GB cards slow down as it fills |

---

## 🗺️ Roadmap

> [!TIP]
> Frame rate and memory work has its own ranked plan: **[docs/optimization-plan.md](docs/optimization-plan.md)**. It covers build settings, CPU and GPU rewrites, and memory leaks, each with its measured or estimated effect.

### Done

- [x] Boot, first-boot screens, menus at 30 fps, saves
- [x] Intro video and audio (XMA, Opus)
- [x] Load the world, play the intro cutscene, reach the prologue
- [x] Ahead-of-time shader translation and pipeline prebuilds, cached on disk

### Project VI: now

- [x] Toolchain and test baseline on an RTX 3060 (Ampere, Windows 11)
- [x] `cargo xtask pgo`: profile-guided builds trained on your own machine ([details](#-profile-guided-builds-pgo))
- [x] **NVIDIA heap cap.** NVIDIA allows 1,000,000 descriptors, and 2,097,152 were asked for; view heaps are now sized to the host's limit, tested on an RTX 3060
- [ ] **Two NVIDIA shader-test failures** no PR fixes: the stride read by element, and gathers at a level
- [x] **Validated 32-lane shader census** on native Windows: `translate --validate --pipelines` (see [Translation coverage](#-translation-coverage))
- [x] **Wave64 compute on 32-lane GPUs:** +70 compute pipelines, none lost
- [ ] **Native Windows frame budget** on the RTX 3060
- [x] **PGO trained on game runs:** the profile is written before the title's process ends
- [x] **Rewrite from scratch** in [`next/`](next/): architecture, coding standard, the workspace (M0); one memory shared by CPU and GPU, proven on the RTX 3060 (M2)
- [x] **Rewrite: load and boot** (M1, M3): every import binds; the title boots crash-free and presents steadily
- [ ] **Rewrite: shaders** (M4): structuring at 99.2 %, HLSL emitted for 87.8 %, mesh outputs packed past 32 KiB, group barriers counted per thread through exchanges and joins; the remaining refusals next

### Project VI: next

- [x] **Rewrite: menus at 30 fps** (M5): the first menu screen renders and holds the title's 30 fps cap
- [ ] **Rewrite: the world** measured against the current runtime (M6)
- [x] **Raw pipelines:** the title's 28,139 pipelines of bare machine code with register blobs (device slots 0x1c8 and 0x218, 25,450 graphics and 2,689 compute, all refused before) are made, their programs translated like container ones and bound by the same contract (`next/docs/shader-abi.md`, "Raw programs"); none is drawn on the first menu screen. `PVI_NATIVE_CENSUS=1` builds them all at boot and counts the results: 1,754 of the 8,043 distinct compute, vertex and pixel programs translate and compile, and 1,303 pipelines are made
- [x] **Mesh barriers:** a group barrier the group's console waves reach apart (7,730 of 8,291 container mesh programs, and most of the opening scene's) is counted per wave: every host thread meets as many barriers as its console wave does, and waits at more once it ends; 6,182 mesh programs emit and validate, 1,335 still refused where a wave's lanes reach the barrier on a compare that depends on per-lane data
- [ ] **Raw pipelines, the rest:** mesh programs are read (all 12,062), and translate as the containers' do (their barriers counted, above); vertex programs fetch their vertices through the console's vertex buffer table, which the host writes from the buffers a list sets, pixel programs read their integer position (`POS_FIXED_PT`), and table descriptors made raw in registers are read from the heap: 1,613 of the 1,830 distinct raw vertex programs and 5,185 of the 10,417 pixel programs translate (from 490 and 2,063), and a census makes 9,917 of the 13,388 vertex-and-pixel pipelines (from 1,113). Left: the translator's other refusals
- [x] **Frame-rate setting** in `pvi-next`, for testing only: `PVI_FRAME_INTERVAL=60` (any rate from 10 to 1000) or `uncapped` replaces the title's 30 fps, since the frame clock it waits on is ours. The title's physics follow its frame rate, so anything but 30 runs the game faster or slower
- [ ] **Exact cross-half compute on 32-lane GPUs:** the 345 programs that exchange across the halves, translated exactly instead of refused or approximated
- [ ] **Video memory growth** over long sessions: find what grows and fix it
- [ ] **Our own shader translation:** the 21 programs refused for other reasons (lane-mask joins of untracked masks, lane masks read as data, `v_permlanex16_b32`, a partial-channel image store, barycentrics read directly), and the 71 mesh programs over the 32 KB output limit
- [ ] **Rewrite the CPU hot paths** (copy-back, change checks, heap mirroring, lock contention), measured against today's code

### Later

- [ ] **Frame generation (FSR 3):** 60 fps on screen while the title still runs at 30. The title already hands colour, depth and motion vectors to its FidelityFX upscaler every frame; that call feeds FSR 3's frame interpolation, which runs on any recent GPU (DLSS Frame Generation needs RTX 40 or newer). Latency stays at the 30 fps level
- [ ] Ray-traced shadows and indirect light: the title's BVH builder
- [ ] Merged geometry stages (195 programs)
- [ ] Audio reverb, trigger rumble, HDR, real GPU queries
- [ ] **30 fps in the world**

---

## 🚀 Getting started

### Requirements

| | |
|---|---|
| OS | Windows 10 or 11, x64 |
| CPU | AVX2 |
| GPU | Direct3D 12, shader model 6.6, mesh shaders (for the world) |
| Memory | 32 GB RAM plus a large paging file (about 33 GB of commit in the world) |
| Disk | About 200 GB for the dump, plus a few GB of cache. An SSD is strongly recommended |
| Tools | Rust (pinned in [`rust-toolchain.toml`](rust-toolchain.toml)), and the MSVC C++ build tools (the "Desktop development with C++" workload) |
| Game | **Your own dump** of the Xbox Series release |

### Build

```powershell
winget install --id Rustlang.Rustup -e         # once; the pinned toolchain installs itself
git clone https://github.com/hello3928/Project-VI.git
cd Project-VI
$env:CARGO_TARGET_DIR = 'C:\vt'                # keep build paths short (see below)
cargo xtask install-hooks                      # asset-policy check on every commit
copy pvi.example.toml pvi.toml                 # then set your paths (outside the repo)
cargo test --workspace                         # needs no game data
cargo run -p pvi -- config                     # check your paths
cargo build --release -p pvi
```

> [!TIP]
> Keep build paths short. From a checkout about 170 characters deep, the `blake3` build script fails in `ml64.exe` with `A1009: line too long`. Setting `CARGO_TARGET_DIR` to something like `C:\vt` avoids it, and `pvi.exe` then lands in `C:\vt\release`.

### Run

```powershell
C:\vt\release\pvi.exe translate --cache --pipelines <game dir>\shaders.rpf <game dir>\<the title's exe> <game dir>\XboxBvhBuilder.dll <game dir>\amd_fidelityfx_upscaler_xbox.dll
C:\vt\release\pvi.exe run <game dir>\<the title's exe> --execute
```

- **`translate --cache`** translates every shader the title can ask for into the cache, about 1.3 GB. It takes minutes, and you run it again after any change to the translator.
- **`--pipelines`** then builds the roughly 27,000 host pipelines (4 MB). The result belongs to the GPU and driver it was made on. Stopping early keeps what it made.
- **In the game:** press A (Enter) on each first-boot screen and on the start screen. The world loads in about a minute.

<details>
<summary><b>Controls, window size and upscaling</b></summary>

<br>

With no XInput pad connected, the keyboard acts as a pad while the title's window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

- **Window size:** `PVI_WINDOW_MAX=1920x1080` limits the window to that box. It scales the displayed image only, not the render resolution.
- **Upscaling (Series S mode):** to run the PC build of AMD FidelityFX instead of the console one, point `PVI_FIDELITYFX_DIR` (or `[paths].fidelityfx_dir`) at the [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)'s `Kits/FidelityFX/signedbin` folder.
- **Files:** the window caption shows the frame rate. Saves, settings and `crashes.log` live in `%LOCALAPPDATA%\pvi\data`; derived data lives in the cache folder.

</details>

<details>
<summary><b>Commands</b></summary>

<br>

```
pvi inspect <exe|dll> [--imports] [--exports]
pvi census [paths...] [--missing] [--strict]
pvi lib-exports <import.lib> [--list]
pvi shader-info [paths...] [--verbose] [--disasm] [--effects]
pvi translate [paths...] [--validate] [--pipelines] [--list] [--jobs N]
pvi translate [paths...] --cache [--pipelines] [--jobs N]
pvi run <exe> [--execute] [--unimplemented trap|zero] [--strict]
            [--console series-x|series-s] [-- <title arguments>]
pvi config
```

Logging: `PVI_LOG=pvi_loader=trace,info` (a release build logs info and above).

</details>

<details>
<summary><b>Shader-test validator (<code>dxil.dll</code>)</b></summary>

<br>

The shader tests validate shader model 6.6 containers with `dxil.dll`. An older Windows SDK validator can load but then reject them with `Unknown shader model 'ps_6_6'`. In that case, use a current one from [DirectX Shader Compiler releases](https://github.com/microsoft/DirectXShaderCompiler/releases):

```powershell
$env:PVI_DXIL = 'C:\tools\dxc\bin\x64\dxil.dll'
cargo test -p pvi-shader --lib --locked -- --test-threads=1
```

Without the override, the newest installed Windows SDK's `bin/<version>/x64/dxil.dll` is used. The translated shaders don't need it at runtime.

</details>

<details>
<summary><b>Debugging: the diagnostics build and its switches</b></summary>

<br>

```powershell
cargo build --profile diag -p pvi --features diagnostics   # C:\vt\diag\pvi.exe
```

The on/off switches (`...=1`) are off when unset or set to `0`.

| Variable | Effect |
|----------|--------|
| `PVI_LOG=<target>=debug,...` | debug and trace output |
| `PVI_STACKS=20,60` | every thread's stack at those seconds |
| `PVI_WATCH=<rva>,...` | logs a title u32 when it changes |
| `PVI_POKE=<rva>:<byte>,...` | writes a title byte twice a second (a hang watchdog's tick, say) |
| `PVI_KEYS=30:Enter,35:X` | presses keys at those seconds, focus or not |
| `PVI_INPUT_SCRIPT=<file>` | `pvi-next`: pad 0 is a virtual pad, connected from the start, that plays the file: one `<seconds> <control> [<hold ms>]` per line, `#` comments. Seconds count from the title's first `GameInputCreate`; the hold is 150 ms unless given. Controls: `A B X Y MENU VIEW UP DOWN LEFT RIGHT LB RB L3 R3 LT RT`, and sticks pushed fully, `LUP LDOWN LLEFT LRIGHT RUP RDOWN RLEFT RRIGHT`. Each step is logged as it starts. Nothing reaches the desktop. The file must lie outside the repository |
| `PVI_FPS_OVERLAY=0` | `pvi-next`: turns off the performance panel, which is on by default in the top-left corner of every presented frame: the adapter and its video memory in use of its budget, CPU use (this process of all cores, and the system), memory (this process's commit, and the system's in use of its total), frames a second and the frame time (the title's presents), a graph of the latest frame times with the fastest and slowest, and the draws, dispatches and mesh dispatches recorded per frame. The counters change twice a second, the graph ten times. GPU load, temperatures and clocks are not shown. Frame captures (`PVI_CAPTURE`) are taken before it is drawn |
| `PVI_CRASH_BREAKPOINTS=1` | appends first-chance breakpoints to `crashes.log`, including ones a handler may recover from |
| `PVI_CRASH_SAVE=<rva>:<len>,...` | saves title memory to the cache folder on a crash |
| `PVI_CAPTURE=<dir>` | saves presented frames (powers of two, or `PVI_CAPTURE_FRAMES=<list>`) |
| `PVI_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `PVI_CAPTURE_WORLD=<list>` | with `PVI_CAPTURE`, also the frames at these offsets from the world's first frame (the first to run 500 draws) |
| `PVI_TRACE_PRESENT=1` | `pvi-next`: every ten seconds, one frame's draws, dispatches, copies and clears summed per texture they write, walked back from the presented texture through what its writers read, with the pipelines skipped (and their programs' refusals) that write it, nearest first (`next/docs/textures.md`, "Why the opening scene is black") |
| `PVI_DUMP_WRITERS=<hash>,...` | with the two above, also the textures a pipeline containing a listed shader hash writes |
| `PVI_PEEK=<hex address>[:<bytes>],...` | in listed frames, those bytes of title memory logged after each submission, plus small targets, table views and buffers |
| `PVI_D3D12_DEBUG=1` | host debug layer |
| `PVI_D3D12_GBV=1` | with the above, GPU-based validation (slow) |
| `PVI_D3D12_DRED=1` | on a GPU failure, the allocation hit and the commands in flight |
| `PVI_SKIP_PIPELINES=<hash>,...` | skip pipelines containing a listed shader hash, and the draws and dispatches that use them |
| `PVI_GPU_TIMING=1` | with the above, each list of a submission run and timed on its own; slow lists logged with their slowest commands |
| `PVI_TRACE_SHADERS=<hash>,...` | with `PVI_D3D12_DRED`, every draw and dispatch of a listed shader logged with what it binds |
| `PVI_D3D12_WARP=1` | host device on the software adapter (slow; cannot reset the driver) |
| `PVI_PIPELINE_LOG=<file>` | a line per title pipeline created, first used, and made or loaded |
| `PVI_PREBUILD_KEYS=<file>` | `translate --cache --pipelines` makes nothing and lists each pack record's key, shaders and state |
| `PVI_SHADER_LOOP_LIMIT=<n>` | translated shader loops stop after `n` iterations per lane instead of 2^20 |
| `PVI_AUDIO_CAPTURE=<file.wav>` | records what the title plays |
| `PVI_XMA_DUMP=<dir>` | saves the first 32 XMA voices' context and input |

Every build appends unhandled exceptions, panics and host GPU failures to `crashes.log` in the data folder.

- **A startup breakpoint (`0x80000003`):** run the diagnostics build with `PVI_CRASH_BREAKPOINTS=1`, and keep the console output along with the new `crashes.log` entries.
- **On Series 1.0.2.1:** a missing `appdata0.rpf` causes a breakpoint at `+0x2237178` before the first window. Restore it from the same package.
- **Hardware vs. software rendering:** compare a run against one with `PVI_D3D12_WARP=1`.

</details>

---

## 🛠️ What Project VI adds

### 🔥 Profile-guided builds (PGO)

PGO builds `pvi.exe` once with instrumentation and runs it on a real workload. The compiler then rebuilds it using the measured branch and call counts. The profile is trained on **your** machine and **your** files, so it never enters the repository. By default it lives in the cache folder; pass `--dir` to put it elsewhere.

```powershell
rustup component add llvm-tools                                         # once
cargo xtask pgo instrument
$pgo = 'C:\vt\pgo-instrumented\x86_64-pc-windows-msvc\release\pvi.exe'
& $pgo translate --cache <game dir>\shaders.rpf                         # train the shader translator
& $pgo run <game dir>\<the title's exe> --execute                       # and the game: play a few minutes
cargo xtask pgo build
# optimized: C:\vt\pgo\x86_64-pc-windows-msvc\release\pvi.exe
```

Both kinds of run train the profile. A game run writes its profile right before the process ends, even though the game ends it with `TerminateProcess`. An instrumented build runs noticeably slower, which doesn't matter for training. Train on the scenes you want fast: the profile follows what ran.

### 🟩 NVIDIA testing

Project VI tests on an **RTX 3060 (Ampere, Windows 11)** and keeps track of which NVIDIA fixes work.

| Test suite on the RTX 3060 | Before (`63bcca4`) | Project VI `main` |
|---|---|---|
| All other crates | ✅ pass | ✅ pass |
| `pvi-gpu` | 229 passed, **2 failed**: the heap-cap tests | ✅ **232 passed** |
| `pvi-shader` | 298 passed, 3 failed; **1 crashes the test process** | 300 passed, **2 failed**, no crash |

Fixed: view heaps sized to the host's limit, and the root-constants crash.

Still failing on NVIDIA: `a_heap_buffer_read_by_element_takes_the_views_stride` and `gathers_at_a_level_match_the_hardware`.

Three failures seen only on Windows 10 **pass on Windows 11**.

---

## 🤝 Contributing

| Read | For |
|---|---|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Commit messages, branches, rewrites, pull requests |
| [AGENTS.md](AGENTS.md) | Rules for AI coding agents (and a good checklist for people): asset policy, build and test, rewrites, translation work |
| [docs/asset-policy.md](docs/asset-policy.md) | Rule #1: **nothing from the game ever enters the repository** |
| [docs/architecture.md](docs/architecture.md) | How the crates fit together |

In short:
1. Run `cargo xtask install-hooks` once.
2. Write commits as `Area: what is true now`.
3. Never commit anything from the game.
4. Back performance claims with measurements.

---

## 📜 License

GPL-3.0-or-later. See [LICENSE](LICENSE).
