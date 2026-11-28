<div align="center">

<img src="docs/assets/project-vi-logo.png" alt="Project VI" width="560">

**Grand Theft Auto VI (Xbox Series X|S), running natively on Windows, from your own dump.**

Started from [Marvisak/VIctory](https://github.com/Marvisak/VIctory), and going its own way: rewriting, optimizing and translating more of the game, with NVIDIA GPUs, frame rate and memory first.

[![Status](https://img.shields.io/badge/status-pre--alpha-orange?style=for-the-badge)](#-status)
[![World FPS](https://img.shields.io/badge/world-~1%E2%80%934.5%20fps-red?style=for-the-badge)](#-performance)
[![Shaders](https://img.shields.io/badge/shaders-98.6%25%20on%20NVIDIA-brightgreen?style=for-the-badge)](#-translation-coverage)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue?style=for-the-badge)](LICENSE)

[![Rust](https://img.shields.io/badge/rust-1.98.1-dea584?logo=rust&logoColor=white)](rust-toolchain.toml)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011%20x64-0078d4?logo=windows&logoColor=white)](#-getting-started)
[![D3D12](https://img.shields.io/badge/Direct3D%2012-SM%206.6%20%2B%20mesh%20shaders-76b900)](#requirements)
[![Upstream](https://img.shields.io/badge/upstream-Marvisak%2FVIctory-181717?logo=github)](https://github.com/Marvisak/VIctory)

[Status](#-status) •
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

*As of 2026-11-27. Upstream `main` is `63bcca4`.*

The title's own x86-64 code runs unchanged inside our process. VIctory supplies the Xbox platform underneath it and converts the title's data for the PC: shaders and pipelines ahead of time where it can, everything else on first use. See [docs/architecture.md](docs/architecture.md).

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

## 🧩 Translation coverage

Shaders are the part most likely to break a picture: a program that doesn't translate means its draws are dropped.

### On a 64-lane GPU (AMD)

| Stage | Translated | Coverage |
|---|---:|---|
| Menus | all | `████████████████████` 100 % |
| World (all stages) | all but < 300 of 24,387 | `████████████████████` ≥ 98.8 % |

<sub>Source: upstream README, RX 6700 XT.</sub>

### On a 32-lane GPU (NVIDIA, Intel)

NVIDIA and Intel GPUs run 32 lanes per wave. Console compute programs that need 64 run as two 32-lane halves (the wave64 PRs, merged); vertex, pixel and mesh waves are sized by the driver.

Measured on an RTX 3060 (driver 616.92, Windows 11, title 1.0.2.1): `pvi translate --validate --pipelines` over `shaders.rpf`, the executable and the title DLLs, every program checked by the validator and created as a pipeline on the GPU.

| Stage | Before the wave64 PRs | Now: validated | Now: pipelines | Coverage (pipelines) |
|---|---:|---:|---:|---|
| Vertex + pixel | 14,258 | 14,258 | 14,258 / 14,259 | `████████████████████` 99.99 % |
| Mesh | 8,765 | 8,694 | 8,765 / 8,765 | `████████████████████` 100 % |
| Compute | 2,328 | 2,398 | 2,398 / 2,763 | `█████████████████░░░` 86.8 % |
| **All programs** | **25,351 (98.31 %)** | **25,350 (98.31 %)** | **25,421 / 25,787** | `████████████████████` **98.58 %** |

- **Compute:** +70 pipelines over `main` before the merge, program by program, and none lost. Every compute program that emits now also validates (1,985 did before).
- **Still refused, compute:** 345 programs exchange data across the two halves (149 one-wave LDS without a barrier point, 114 64-bit masks read as data, 82 cross-half operations). `PVI_WAVE32_APPROX=1` translates them approximately (a ballot counts 32 lanes, not 64), so it stays off by default. 20 more need other translation work.
- **Mesh:** 71 programs fail validation (vertex plus primitive output over 32 KB, a D3D12 limit), though the driver creates their pipelines.
- 195 geometry programs (not counted above) address a resource through an SGPR that is no root parameter.
- The validator is the Windows SDK's (10.0.26100). Upstream's emitted-only census is in [#3502](https://github.com/Marvisak/VIctory/issues/3502).

---

## ⚡ Performance

The title caps itself at **30 fps**, so the target is **33.3 ms a frame**. Measured in the world:

| GPU | OS | Build | Frame time | FPS | Source |
|---|---|---|---:|---:|---|
| AMD RX 6700 XT 12 GB | Windows 11 | VIctory `main` | 900–1000 ms | ~1.0 | upstream README |
| Intel Arc B580 12 GB | Windows 11 | `main` + [#2958](https://github.com/Marvisak/VIctory/issues/2958) | 981 ms | 1.0 | [#3425](https://github.com/Marvisak/VIctory/issues/3425) |
| NVIDIA RTX 5090 32 GB | Linux + Wine | `main` + ~15 perf PRs | 223 ms | 4.5 | [#3425](https://github.com/Marvisak/VIctory/issues/3425) |
| NVIDIA RTX 4060 Laptop 8 GB | Windows 11 | a community fork, Series S profile, 1080p | ~83 ms (median) | ~12 | [#3505](https://github.com/Marvisak/VIctory/issues/3505) |
| **NVIDIA RTX 3060 12 GB** | **Windows 11** | **Project VI** | *measuring* | — | Project VI |

<details>
<summary><b>Where a frame's time goes</b> (RTX 5090, 223 ms)</summary>

<br>

The CPU side and the GPU side still run one after the other, so the CPU work is the bigger target:

| Part | ms / frame | Side |
|---|---:|---|
| GPU commands | ~84 | GPU |
| Preparing submissions (heap mirroring, change checks, uploads) | ~76 | CPU |
| Copying GPU writes back into title memory | ~58 | CPU |

Source: [#3425](https://github.com/Marvisak/VIctory/issues/3425). That issue also lists the open PRs aimed at each part.

</details>

### Memory

| Resource | Needed in the world |
|---|---|
| Windows commit (RAM + paging file) | ~33 GB. With 32 GB of RAM, enlarge the paging file |
| Video memory | ~10 GB. 8 GB cards slow down as it fills ([#3505](https://github.com/Marvisak/VIctory/issues/3505)) |

---

## 🗺️ Roadmap

> [!TIP]
> Frame rate and memory work has its own ranked plan: **[docs/optimization-plan.md](docs/optimization-plan.md)**. It covers build settings, proven upstream PRs, our own CPU and GPU rewrites, and memory leaks, each with its measured or estimated effect.

### Done (upstream VIctory)

- [x] Boot, first-boot screens, menus at 30 fps, saves
- [x] Intro video and audio (XMA, Opus)
- [x] Load the world, play the intro cutscene, reach the prologue
- [x] Ahead-of-time shader translation and pipeline prebuilds, cached on disk

### Project VI: now

- [x] Toolchain and test baseline on an RTX 3060 (Ampere, Windows 11)
- [x] `cargo xtask pgo`: profile-guided builds trained on your own machine ([details](#-profile-guided-builds-pgo))
- [x] **NVIDIA heap cap.** NVIDIA allows 1,000,000 descriptors, and VIctory asked for 2,097,152. Six candidate fixes were tested on an RTX 3060; [#2461](https://github.com/Marvisak/VIctory/issues/2461) is merged, plus [#2937](https://github.com/Marvisak/VIctory/issues/2937)'s test-crash fix
- [ ] **Two NVIDIA shader-test failures** no PR fixes: the stride read by element, and gathers at a level
- [x] **Validated 32-lane shader census** on native Windows: `translate --validate --pipelines` (see [Translation coverage](#-translation-coverage))
- [x] **Wave64 compute on 32-lane GPUs** ([#2176](https://github.com/Marvisak/VIctory/issues/2176) → [#2711](https://github.com/Marvisak/VIctory/issues/2711) → [#2925](https://github.com/Marvisak/VIctory/issues/2925), with [#2118](https://github.com/Marvisak/VIctory/issues/2118), [#2999](https://github.com/Marvisak/VIctory/issues/2999) and [#2363](https://github.com/Marvisak/VIctory/issues/2363)): +70 compute pipelines, none lost
- [ ] **Native Windows frame budget** on the RTX 3060, in the same form as [#3425](https://github.com/Marvisak/VIctory/issues/3425)
- [x] **PGO trained on game runs:** the profile is written before the title's process ends

### Project VI: next

- [ ] **Exact cross-half compute on 32-lane GPUs:** the 345 programs that exchange across the halves, translated exactly instead of refused or approximated
- [ ] **Video memory growth** over long sessions ([#3505](https://github.com/Marvisak/VIctory/issues/3505)): find what grows and fix it
- [ ] **Our own shader translation:** the 21 programs refused for other reasons (lane-mask joins of untracked masks, lane masks read as data, `v_permlanex16_b32`, a partial-channel image store, barycentrics read directly), and the 71 mesh programs over the 32 KB output limit
- [ ] **Rewrite the CPU hot paths** (copy-back, change checks, heap mirroring, lock contention), measured against today's code
- [ ] Merge upstream perf PRs where they measure best on our hardware

### Later

- [ ] Ray-traced shadows and indirect light: the title's BVH builder ([#614](https://github.com/Marvisak/VIctory/issues/614), [#3277](https://github.com/Marvisak/VIctory/issues/3277))
- [ ] Merged geometry stages (195 programs)
- [ ] Audio reverb ([#2483](https://github.com/Marvisak/VIctory/issues/2483)), trigger rumble ([#2095](https://github.com/Marvisak/VIctory/issues/2095)), HDR ([#212](https://github.com/Marvisak/VIctory/issues/212)), real GPU queries ([#3138](https://github.com/Marvisak/VIctory/issues/3138))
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

> [!NOTE]
> **Coming from VIctory?** Everything is renamed with the `pvi` prefix:
>
> | VIctory | Project VI |
> |---|---|
> | `victory.exe` | `pvi.exe` |
> | `VICTORY_*` switches | `PVI_*` |
> | `victory.toml` | `pvi.toml` |
> | `%LOCALAPPDATA%\victory` | `%LOCALAPPDATA%\pvi` |
> | `victory-*` crates | `pvi-*` |
>
> Move your `data` folder across if you want to keep your saves.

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
| `PVI_CRASH_BREAKPOINTS=1` | appends first-chance breakpoints to `crashes.log`, including ones a handler may recover from |
| `PVI_CRASH_SAVE=<rva>:<len>,...` | saves title memory to the cache folder on a crash |
| `PVI_CAPTURE=<dir>` | saves presented frames (powers of two, or `PVI_CAPTURE_FRAMES=<list>`) |
| `PVI_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `PVI_CAPTURE_WORLD=<list>` | with `PVI_CAPTURE`, also the frames at these offsets from the world's first frame (the first to run 500 draws) |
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

Upstream development happens mostly on AMD. Project VI tests on an **RTX 3060 (Ampere, Windows 11)** and keeps track of which NVIDIA fixes work.

| Test suite on the RTX 3060 | Upstream `main` (`63bcca4`) | Project VI `main` |
|---|---|---|
| All other crates | ✅ pass | ✅ pass |
| `pvi-gpu` | 229 passed, **2 failed**: the heap-cap tests ([#3344](https://github.com/Marvisak/VIctory/issues/3344)) | ✅ **232 passed** |
| `pvi-shader` | 298 passed, 3 failed; **1 crashes the test process** ([#2571](https://github.com/Marvisak/VIctory/issues/2571)) | 300 passed, **2 failed**, no crash |

Two upstream PRs fixed this:
- [#2461](https://github.com/Marvisak/VIctory/issues/2461): view heaps sized to the host's limit;
- [#2937](https://github.com/Marvisak/VIctory/issues/2937): only its root-constants crash fix.

Still failing on NVIDIA: `a_heap_buffer_read_by_element_takes_the_views_stride` ([#1835](https://github.com/Marvisak/VIctory/issues/1835)) and `gathers_at_a_level_match_the_hardware` ([#3261](https://github.com/Marvisak/VIctory/issues/3261)).

The three Windows 10-only failures from [#3344](https://github.com/Marvisak/VIctory/issues/3344) **pass on Windows 11**.

---

## 🤝 Contributing

| Read | For |
|---|---|
| [CONTRIBUTING.md](CONTRIBUTING.md) | Commit messages, branches, rewrites, taking upstream PRs, pull requests |
| [AGENTS.md](AGENTS.md) | Rules for AI coding agents (and a good checklist for people): asset policy, build and test, rewrites, translation work |
| [docs/asset-policy.md](docs/asset-policy.md) | Rule #1: **nothing from the game ever enters the repository** |
| [docs/architecture.md](docs/architecture.md) | How the crates fit together |

In short:
1. Run `cargo xtask install-hooks` once.
2. Write commits as `Area: what is true now`.
3. Never commit anything from the game.
4. Back performance claims with measurements.

### Upstream

Project VI takes upstream's work selectively. Where we've rewritten something, our version wins unless upstream's measures better.

```powershell
git remote add upstream https://github.com/Marvisak/VIctory.git   # once
git fetch upstream
git merge upstream/main                                            # or merge single upstream PRs
```

---

## 📜 License and credits

GPL-3.0-or-later. See [LICENSE](LICENSE).

Project VI is built entirely on **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its contributors, who did nearly all of the work described here. The figures from other people's hardware are credited to the issues they come from.
