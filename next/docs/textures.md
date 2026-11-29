# Project VI `next`: title textures on the host

How a title texture (its memory in the console's layout: swizzle mode, mips, arrays, block compression, `BCPack`) becomes something a host shader can sample, what is missing, and what is wrong. Measured on an RTX 3060 (driver 616.92, Windows 11, title 1.0.2.1). [architecture.md](architecture.md) says why textures get a video-memory home at all.

## The path today

1. **Layout.** When the title makes a texture (`vi-gpu/src/xbox/resource.rs`), its console layout comes from the description (`xbox/layout.rs`): the layout field is `0x100 | mode`, 1 for linear, or 0 for the library's pick (linear for 1D, `64KB_Z_X` for depth, `64KB_R_X` for render targets, `4KB_S` otherwise, the old runtime's rule; `vi-hle`'s `XGSuggestSwizzleMode` gives the same). `vi-formats::Layout` places every mip and slice as addrlib does: block sizes, mip tails, arrays, thick and thin 3D, BC formats as 4x4 blocks of 8 or 16 bytes. It addresses every single-sampled mode but `4KB_R_X`, the pipe and bank XOR modes included, by the hardware's swizzle patterns (`vi-formats/src/swizzle`): those depend on the GPU's pipe and packer configuration, stated once in `swizzle/xor.rs` (Series X unless a caller names Series S). Depth formats with stencil (32-bit float depth 19 to 22, 24-bit 44 to 47, the console's 16-bit 118 to 120) are two planes, as GFX10 keeps them and as `vi-hle`'s XG lays them out: the depth plane in 4-byte elements (2 for 16-bit depth), then a stencil plane of one-byte elements in the same mode at the depth plane's end, aligned to its own alignment. Formats it does not lay out (video formats) are packed and never uploaded.
2. **Home.** The texture gets a committed host texture of the same shape (`xbox/textures.rs::host_desc`): the console's format number where PC has one, depth formats as typeless, render-target, depth and UAV flags. A format the host cannot render to or write is held wider (`xbox/formats.rs`, `widen.rs`). An sRGB texture the title also writes through views (D3D12 refuses sRGB unordered access views, and removes the device for one) is made in its group's typeless format: its other views read it as sRGB, its unordered access views write it as UNORM, with no sRGB encoding, which is what is taken of the console. A depth texture that also asks for UAV (D3D12 refuses both; 315 of the title's 16-bit shadow maps do) gets a colour twin, made at its first UAV view, which its UAV views write; copies through a buffer keep the two the same where the use changes (`texture/twin.rs`). In a 6-minute run none of them was yet used either way. Its title memory stays where the title put it.
3. **When it is uploaded.** Before a list uses it (a view a draw binds, a target, a present copy), `TextureStates::require` asks `HostTexture::check`: a new texture, or one whose memory the host wrote for the title (file reads and `DirectStorage` report through the write observer), is uploaded; any other is hashed at most once a frame, within 32 MiB of hashing a frame, on a thread of its own (`texture/hasher.rs`), and uploaded at a use after the hash moved. That thread also takes the hash of what each upload uploaded: the threads recording lists never hash. A texture the GPU wrote is not compared again until the title's memory is reported written. An upload that cannot be made (a layout the CPU detiler does not address, footprints past the limits, or title rows the host texture's rows do not hold) is refused until the title's memory changes again, logged once, and the texture is used as it is: before, such a texture was tried again at every use, and a render or depth target that failed was left unbound. Uploads are recorded on the title's thread, on the list that uses the texture, through upload memory made once and reused (`texture/upload_pool.rs`): a lease of whole 1 MiB chunks of a 256 MiB staging buffer or a 256 MiB buffer of rows in video memory, held until the list has run. An upload that finds no free chunks is put off to a later use (counted in the counter line, logged once a second); one larger than a pool is not made. A texture the title copies into on a list (`CopyTextureRegion`, `CopyResource` and their console forms, `xbox/list_copies.rs`) is written by the GPU like a target: the copy runs between host homes, from a buffer's home or another host texture.
4. **Detiling.** By the GPU pass (`vi-gpu/src/detile.rs`, `vi-formats/src/detile.rs`) when the texture's memory lies in a section a title buffer has opened as a heap: a compute program reads the tiled bytes in place over PCIe and writes linear rows into a video-memory buffer, which `CopyTextureRegion` copies into the texture. Otherwise on the CPU (`vi-formats/src/copy.rs`) into staging memory.
5. **Views.** An image view (`T#`) becomes an SRV or UAV of the host texture with the view's dimension, mips, slices and component selects, in the *texture's* format (`xbox/image_views.rs`).

`BCPack` never reaches this path: it is a `DirectStorage` compression, undone on the CPU in `vi-hle` (`storage/codecs.rs`, decoder in `vi-formats/src/bcpack`) before the bytes land in title memory, where they are plain BC blocks in the texture's layout.

## What the title makes (boot to its first frames)

A 100-second run, counted at creation (a census line kept out of the tree): 482 textures, 3 draws a frame, 30 fps, and **no upload at all** in either path. By mode: 323 `64KB_Z_X` (depth, 312 of them asking for depth and UAV together), 51 `64KB_R_X` (render targets), 76 `256B_D` (UAV), 17 linear, 15 `4KB_S`. Every one but the linear ones is a render target, depth or UAV texture, so the GPU writes it; no BC format appears yet, and no `DirectStorage` `BCPack` request arrives. Four textures in XOR modes are read before the GPU writes them and held zeros, as XOR modes had no addresses then; they are now uploaded from title memory like any other, which no run has shown yet. The presented frame is a 3840x2160 RGBA8 `64KB_R_X` render target, and it is black (`PVI_CAPTURE`).

So nothing on screen depends on texture data yet; the streamed textures of the menus will be the first that do.

### Why the presented frame was black

Traced with read-backs of every target and pipeline statistics around each draw (RTX 3060, a probe kept out of the tree). The title presents one of two 3840x2160 RGBA8 back buffers (render target and UAV), alternately, one plane, one resource. Each frame it clears both to 0, draws a full-screen triangle (no vertex inputs; it fetches its corners from memory itself) and a full-screen rectangle list into a scene target with a depth target bound and tested off, runs one compute program (`0ac477b6fc9f9216`, translated since ABI 4, before that refused and skipped), and composites the scene target into the back buffer with a rectangle list blended `ONE`, `INV_SRC_ALPHA`. After the first scene load a second scene target takes the first one's place and 18 alpha-blended indexed draws (the menu) go into it. Nothing is copied or resolved into what is presented, and no compute pass writes it. Viewports and scissors are the whole target, targets and pipelines agree on formats, no write mask is 0, and no depth test runs.

Every draw shaded no pixel, or wrote nothing that showed, for five reasons, each now fixed:

1. **Positions and colours became numbers, not bits** (`vi-shader`). The HLSL stage assigned a position or colour export's channel, a `uint` holding a float's bits, to the `float4` output as it was, so HLSL converted the integer's value: 1.0 became 1065353216, `w` with it, and every vertex landed outside the view. Fixed in `vi-shader`: exports take their bits by the target's component type.
2. **The menu's vertices and indices lie in no resource.** They are in a mapping a title buffer opened as a heap, beside its buffers; the console reads any address. The host bound no index or vertex buffer for them (the debug layer said so). Fixed: such addresses are read through the open mapping (`list_output.rs`).
3. **Rectangle lists drew one triangle**, half of every full-screen pass (4,147,200 of 8,294,400 pixels). Fixed: a geometry program of ours adds the fourth corner (`rectangles.rs`).
4. **Buffers with copied homes reached no program but as vertex and index data.** The full-screen triangle fetches its corners through the page table from the title's first buffer, whose memory opens as no heap, and the page table did not map copies; views of such buffers read copies never filled. Fixed: such a buffer is copied in for a list whose views or root addresses name it, and a copy that starts on a page is in the page table (`page_views.rs`, `bind.rs`).
5. **Constant buffer views had no stride.** `CreateConstantBufferView` wrote a raw descriptor (stride 0, records in bytes), and the menu's vertex program reads a transform per vertex from a constant buffer by row index (`buffer_load_dwordx4 ... idxen`, the index times the descriptor's stride): every vertex read row 0 and landed on the line x = y, the one diagonal the frame showed. Its input layout was right (two `R8G8B8A8_UNORM` colours and an `R32G32_FLOAT` position, floats as the program declares them). Fixed: a constant buffer view is a structured view of 16-byte rows (`xbox/views.rs`).

**What the frame shows now** (a 300-second run, captures every 60 s, every second pixel counted): before the first scene load, black (1 colour; the title's first full-screen passes write black there); after it, the title's first menu screen: 312 colours, 99.8 % of pixels not black, at 28 to 30 fps.

**Past the first menu screen** (presses from `PVI_INPUT_SCRIPT`), the first-boot screens drew their body text with most letters missing (every one within the x-height) and their backgrounds flat. Their pixel programs pick a sampler from a table by an index they compute, and the binding made only samplers at fixed indices, so the rest sampled zeros. A sampler table read that way is now made whole (`xbox/bind.rs`), and every screen up to the legal terms draws whole, at 30 fps.

### Why the opening scene is black

`PVI_TRACE_PRESENT=1` traces it (`xbox/present_trace.rs`, summed by `xbox/present_report.rs`): every draw, dispatch, mesh dispatch, indirect execution, texture copy and clear a frame records is noted with what became of it (recorded, or skipped and why), its pipeline's shader hashes, the targets it writes and the textures its views read and write. Every ten seconds one frame is summed per texture written and walked back from each presented plane through the textures its recorded writers read; the log then names the chain, the other textures written, and the skipped pipelines, those that write the chain first, nearest the presented texture first, each with its program's refusal. It also counts the views the title writes of each presented texture, the target handles that name no texture, and the recorded commands whose writes it does not see. Views a program reads or writes at computed indices are counted, not named, and a skipped dispatch's writes are not seen at all (its program was refused, so nothing says which views it writes); for those it logs the group counts, so a pass over a whole target shows by its size.

Measured in seven runs of 230 to 300 s (RTX 3060, driver 616.92, `PVI_INPUT_SCRIPT`), the scene starting 80 to 150 s in. The title presents one plane, one of the two 3840x2160 RGBA8 back buffers. Every presented frame was one colour, `(0, 0, 0)`, before the scene and in it (every second pixel of 27 captures over three runs, counted).

- **Before the scene** (the first-boot and loading screens), each frame clears the back buffer and composites the scene target into it with one rectangle-list draw, whose vertex program (`0fdcec2a98cd8c43`, pixel `33fa061bcecfb9b7`) is refused: "a descriptor loaded from memory". The draws into the scene target (9 to 20 a frame) are recorded but for one of the same kind (`7cda99c851f1e213`, the same refusal). So the chain ends at its first link: the back buffer holds only the clear. The once-a-second line of skipped draws names that pipeline in none of ten runs before 23:20 UTC on 2026-11-28, which drew these screens (13 draws a frame), and in every run since, so a translator change of about then (`vi-shader`) is likely to have made it refused; that line names one pipeline a second, so this is not proof.
- **In the scene** nothing the trace sees writes either back buffer: no draw targets it, no copy or clear names it, and no recorded dispatch writes it through a view. No target handle fails to resolve. Of a frame's 3,000 to 9,000 commands, 40 to 60 % are skipped, nearly all for refused programs (a few hundred are still pending in the builder's queue until about three minutes into the scene). The textures the frame draws are the 2560x1440 scene targets (depth `R32G8X24`, colour targets of formats 27 to 28, 34, 3, 17), each with 100 to 250 draws recorded and 400 to 1,300 skipped, mostly mesh draws; three of them are copied each frame into textures nothing then reads. So the pass that writes the back buffer is one of the skipped dispatches whose writes are unseen, and every one of those is refused or pending.

What `vi-gpu` had wrong on the way, and now does:

1. **`ExecuteIndirect` read its arguments in `COPY_DEST`.** Buffers stay common and are promoted by their first use in a list; one a copy wrote stays in the copy destination state for the rest of the list, so an indirect execution after the copy read arguments in a state D3D12 refuses (the debug layer says so), and nothing ordered the copy before the read. Each list now keeps the buffers copies, query resolves, `WriteBufferImmediate` and indirect executions move (`xbox/buffer_states.rs`): a later use in another state is a transition, and every draw or dispatch, and the list's submission, first moves them back to common, so the work after a copy waits for it. With the debug layer, a run before this one (2026-11-28) logged the error on 78 lines (each line counts up to a second's); a 400-second run with it, five and a half minutes of it in the scene, logged none.
2. **Indirect mesh dispatches were skipped:** the signature of one mesh dispatch argument (type 10, 12-byte records), which the scene makes, was refused. It is now made. Its group counts are the GPU's to read and may be anything while the programs that write them are refused, so before each such execution a program of ours zeroes every record the execution may read whose groups the host does not take (`xbox/indirect_mesh.rs`). The scene runs about 330 such executions a second, one record each (208,000 in that run); no run removed the device with them.
3. **Whole-texture copies between textures of other uses were dropped** (`CopyResource` asked for identical descriptions): three a frame in the scene, 2560x1440 colour targets into textures of the same shape made with other flags or held typeless. They now copy when shape and typeless format group agree, as D3D12 asks.

None of the three changes the presented frame: what writes it is a refused program's. The debug layer still reports two kinds of error in the scene, neither the frame's cause: a buffer a list writes while a list of another queue still writes it (39 in that run), and draws that read their own depth target through a view while it is bound for depth (143: the binding moves it to the shader resource state, and the draw needs `DEPTH_READ` with a read-only depth view). What `vi-shader` would have to translate first, by how much of the chain each blocks:

1. `0fdcec2a98cd8c43` (vertex), the back buffer's composite before the scene, "a descriptor loaded from memory"; with it `7cda99c851f1e213` (vertex), the same refusal, drawing into the scene target.
2. The scene's writer of the back buffer: one of the refused dispatches whose writes are unseen. The largest a frame, in groups: `d94f7fd27d5ff4c0` (144,654 groups, `global_atomic_fmax` has no lowering); the 320x180 passes (a 2560x1440 target in 8x8 tiles) `f956aa765dfd74d0` (a sampler built in code), `bdbee9b7f5731ebf` (a group barrier the waves reach apart, which a wave's lanes reach apart), `a1a05e0f9f8fce4d` (`s_andn2_wrexec_b64`: a ballot of lanes not running), `1754ee2a184cd100` (`ds_read_u16_d16`: a 16-bit half), `0baab102e71a219d` (`v_mad_u32_u16` has no lowering); and those most frequent: `7756a73b819d54ae` and `5fd651564a99c1cd` (a value read before it has a form), `13bf32498d18f1d8` (a mask test that counts lanes not running), `d650bb973f0bca34` and `b3159ec493c24075` (a mask whose high dword has no value), `e7002fe63dfd11bf` (`global_atomic_fmax`), `2c9e02cdc2ec44d3` (Ballot across the halves of a 64-lane wave), `1253f025e0713723` (`s1` is read on entry).
3. The scene targets' draws, by draws skipped over a run: mesh programs refused for a group barrier the waves reach apart before an exchange across halves (`be6b381b7d2a4c9f`, `80cd7001f62259b6`, `51dbcac13cebfaf3`, `55a97738b8db54ff`, `358db33a5725a143`, `b13452462caa1a65`, `1baf84fd264992ef` and more), and for a scalar joined where the paths lanes take differ (`db1efbf22d496c6f`, `e4a97319e57cf913`, `4b3e632392b4a38e`); pixel `9a906dd828c2ee8f` (`v2` is read on entry); mesh `dd6945dc097dfd37` (`s_and_saveexec_b64`: a ballot of lanes not running).

## Done

| | Where |
|---|---|
| Layouts of every GFX10 mode (sizes, alignment, mips, tails, arrays, 3D, BC blocks), checked against the old runtime | `vi-formats/src/layout.rs`, `tests/oracle_layout.rs` |
| Element addresses and CPU tile/detile for linear and every single-sampled tiled mode but `4KB_R_X`: the plain modes, and the pipe and bank XOR modes (`4KB_S_X`, `4KB_D_X`, `64KB_S_X`, `64KB_D_X`, `64KB_R_X`, `64KB_Z_X`, `64KB_S_T`, `64KB_D_T`; on volumes the thin `64KB_R_X` and `64KB_Z_X` and the thick `4KB_S_X`, `64KB_S_X`, `64KB_S_T`, `64KB_D_X`). Every pattern of both console configurations matches one computed from addrlib's own tables, covers its block once wherever the block lies, and gives the addresses and copies of a direct per-element reading | `vi-formats/src/swizzle.rs`, `swizzle/`, `layout/xor_tests.rs`, `copy.rs` |
| A surface's own pipe and bank XOR, masked as addrlib masks it | `Layout::with_pipe_bank_xor` |
| GPU detiling: the program (each address bit the parity of the coordinate bits its pattern names), its constants, a CPU model checked element by element against the layout; on the RTX 3060 it matches the CPU reference in every mode and both configurations, and costs a quarter of it or less in the tiled modes (below; linear rows copy faster on the CPU) | `vi-formats/src/detile.rs`, `vi-gpu/src/detile.rs` |
| Change tracking: the write observer, a per-frame hash budget, GPU-written textures left alone | `vi-gpu/src/texture.rs` |
| Page mappings: a queue's `CopyPageMappingsBatchX` maps the page pool's pages into tiled memory, in title memory itself (below) | `vi-gpu/src/xbox/page_mapping.rs`, `vi-memory` `ConsoleMemory::map_shown` |
| `BCPack` decoding and `DirectStorage`'s codecs, tables from the user's files | `vi-formats/src/bcpack`, `vi-hle/src/storage/codecs.rs` |
| Depth with stencil as two planes (below) | `xbox/layout.rs`, `texture.rs`, `xbox/depth_planes_tests.rs` |
| Upload memory made once and reused, hashing off the recording threads (below) | `texture/upload_pool.rs`, `texture/hasher.rs` |

### Upload memory and hashing

Each upload made a committed buffer (staging, or rows for the GPU pass), and the recording thread hashed the whole texture, at every upload and at every change check. Now the buffers are two pools made at the first upload and handed out in 1 MiB chunks (`texture/upload_pool.rs`), and a thread of its own does every hash (`texture/hasher.rs`): after an upload it takes the hash of what was uploaded; a change check only queues a comparison, and a texture whose bytes moved is uploaded at a use after. A texture the title releases is hashed no more: the release waits for a hash under way. A CPU store the title makes between an upload and its hash is not seen until the memory changes again.

Measured in the first scene load: the 60 s from the first ten-second line past 60 s with 20 uploads or more, `PVI_FRAME_TIMING`, RTX 3060, driver 616.92, Windows 11, `PVI_FPS_OVERLAY=0`, while other processes built and tested. Before and after are both at the merge of main into this work (`615c5d2`, and `3f3ecab` with pools of 256 MiB), medians of 3 runs each; runs that did not reach the scene in 230 s are left out (2 of 5 before). Times are summed over the window, on the threads that record lists unless named.

| Span | Before | After |
|---|---|---|
| Upload buffers made (`staging_alloc`) | 276 buffers, 2,877 ms (7 to 17 ms each) | none; 308 leases (`upload_lease`), under 0.1 ms in all |
| `tex_hash` | 996 ms | none; 439 ms on the hashing thread |
| `tex_check` | 305 ms | 2.8 ms |
| `upload_gpu` (recording the GPU pass) | 1,173 ms (3.6 to 8.7 ms an upload) | 38 ms (0.07 to 0.66 ms) |
| `upload_cpu` (detiling included) | 8,509 ms | 4,723 ms |

`upload_cpu` moves most from run to run: one detile of 1.5 to 2.8 s, the largest texture, is in every window. One of the after runs reached the scene only 230 s in, so its window holds fewer uploads (186 by the pass against about 305); a fourth after run, which reached it 170 s in and was cut off, gave the same picture (no buffers, no hashing on the recording threads, 164 ms of `upload_gpu`). The same spans in 3 runs before the depth fix and the merge (`3c1077d`): 322 buffers in 2,264 ms, `tex_hash` 1,247 ms, `tex_check` 485 ms, `upload_gpu` 1,029 ms, `upload_cpu` 6,313 ms.

**At the ceiling.** With pools of 128 MiB (one run) both were all in flight at times and 72 uploads were put off. At 256 MiB, the largest upload made before the pools (the title's largest seen is 58 MiB, and its uploads add up to about 2 GiB in a 230-second run), the rows pool peaked at 73 to 122 chunks, but the staging pool still filled in 3 of 4 runs, putting off 20, 43 and 36 uploads (none in the fourth). A put-off upload is made at a later use of its texture. What holds the staging chunks that long (leases of recordings the title keeps open, or a burst of CPU uploads) is not measured yet.

### Depth with stencil

The title's 3840x2160 depth targets, bound every frame after the first scene load, are `R32G8X24_TYPELESS` (19) with depth allowed, in the library's pick, `64KB_Z_X`; a run of the title makes 17 textures of 19 and 2 of the console's 16-bit depth (118), up to 3840x2160. They were laid out as one plane of 8-byte elements (rows of 30,720 bytes) while their host textures, PC's two-plane depth with stencil, take 4 bytes a texel in the depth plane (rows of 15,360), so every upload was refused (`PitchTooSmall`) and the targets held nothing of the title's. The console keeps depth and stencil apart, as every GFX10 part does; PC's `X8X24` padding is a host packing that is never in title memory. Such a texture is now laid out as XG lays it out: a 4-byte depth plane, then a one-byte stencil plane at the depth plane's end (a 3840x2160 target takes 42,270,720 bytes: 33,423,360 of depth, 8,847,360 of stencil, where one 8-byte plane took 66,846,720). Each plane of the host texture is detiled from its own plane, on the CPU or by the GPU pass, which reads each plane from its offset; the console's 16-bit depth widens to 32-bit floats, `d / 65535` (`widen.rs`), and is detiled on the CPU. A test checks the footprints against XG's for every depth format and several shapes, and GPU tests upload 3840-texel-wide targets of each kind on both paths and read both planes back.

## Tiled memory and page mappings

The title streams texture data into pages of the page pool it registers at boot (about 6 GiB, `RegisterPagePoolX`) and maps them into its tiled heap with the queue's `CopyPageMappingsBatchX`: each batch a destination and ranges of pool pages to show there, one page repeated, or none. There are two ways to give the host the same picture:

- **In title memory** (chosen). The destination's pages become views of the sections the pool's pages are views of (`ConsoleMemory::map_shown`, one view per page as physical pages always are, so neighbours never show nothing). Title memory stays the one copy (architecture, "The central decision"): the CPU, the page table's views and a host texture's upload all read the pool pages where the title mapped them, and the textures over the destination are marked changed and uploaded at their next use, as after a file read.
- **In a host reserved resource** (`UpdateTileMappings` onto a heap over the pool). The GPU would see the pool pages with no upload, but only through a host texture that is a reserved resource in a tiled layout the host chooses, which is not the console's swizzled layout the pages hold: the bytes would still need detiling. And the host refuses tile mappings onto heaps opened from title memory (architecture, the M2 result), so the pages would first be copied into heaps of the host's own: a second copy.

Measured (300-second run, RTX 3060): 18 calls map 2,634 pages, none refused, at about 37 us a page; 60 ms in the busiest second (the first burst at boot), 16 ms around the first scene load, and no calls once the menu shows. The menu screen's pixels did not change with them (312 colours before and after): what it draws so far does not sample streamed textures.

## Copied buffers

A title buffer whose memory opens as no heap gets a copied home (`vi-gpu/src/buffer.rs`): a host buffer copied in whole before each submission that reads it. Buffers in physical pages no longer do (below, "Paged homes"); what follows was measured before. The copy-in line (`xbox/copy_in.rs`, every ten seconds) counts what is copied per frame. At the menus (RTX 3060, driver 616.92, Ryzen 5 5600, 3 runs of `PVI_FRAME_TIMING`):

- **One buffer is copied:** 182,452,224 bytes, once a frame. None of the frame's four list submissions copies it twice, and nothing else is copied. It costs the submitting thread 11.3 ms a frame (the `copy_in` span; main at `95441de`, medians of 3 runs taking turns with the copy-in line's build, which measured 11.6 ms, while another process's tests ran; 10.4 ms before that merge, on an idle machine). The same holds with the settings save in place, at 75 to 330 s: those runs did not reach the opening scene, and drew what the first-boot runs drew (2 draws and a dispatch a frame).
- **It lies in physical pages**, one view per 64 KiB page (its first allocation is one 64 KiB mapping), from two sections. The pages under it did not change over 1,500 frames (a probe, not kept). Architecture's "every GPU buffer lies in committed memory" does not hold for this one.
- **Almost none of it changes:** 3 to 17 KiB a frame, counted in 4 KiB pages by comparing all of it before the copy (a probe; 114 KiB a frame just after the scene load). The line samples 1 MiB of each copy while timing is on, so it shows the rate without the probe's cost.

What does not make it cheaper:

| Way | Measured | Why not |
|---|---|---|
| Copy each buffer once per frame or batch | 0 repeats a frame | It already is |
| Copy only the pages written since the last copy, found by write watch | `VirtualAlloc2` refuses `MEM_WRITE_WATCH` with `MEM_RESERVE_PLACEHOLDER` (`ERROR_INVALID_PARAMETER`); `GetWriteWatch` fails on a view of a section | All of console memory is placeholders and views of sections |
| The same, found by comparing with the home | Compare and copy: 20.5 ms a frame in the game; comparing alone 13.4 ms against the copy's 12.3 ms (`buffer::tests::copy_in_cost`) | Reading both costs more than the copy: both run at the memory's bandwidth |
| Split the copy over threads | 2 threads 10.1 ms, 4 threads 9.8 ms, against 12.3 ms on one (`copy_in_cost`); slower than one thread while other processes load the memory | A fifth less time for the submitting thread, at two to four times the CPU time |
| Streaming (non-temporal) stores | 12.5 ms against `memcpy`'s 11.7 ms (SSE2 stores, medians of 7 taking turns, median of 3 runs; a measurement not kept) | `memcpy` already copies at the memory's bandwidth |

`copy_in_cost`'s figures are medians of 7, 3 runs, with another process's tests running; the copy is memory-bound, so they move with the machine's load, by up to double.

What removes it: the GPU reading the title's pages where they are, as for committed memory.

### One host resource over the pages: refused

A reserved buffer (`CreateReservedResource`) the buffer's size, its 64 KiB tiles mapped (`UpdateTileMappings`) onto heaps over the sections its pages lie in, would be one host resource over pages of several sections. The host refuses it: heaps over title memory are cross-adapter shared (flags `0x421`), opened from a file mapping (`vi-memory`'s `SPIKE.md`) or from a view's address alike, and mapping a tile onto one removes the device (`DXGI_ERROR_INVALID_CALL`; the debug layer: tile mappings do not work with cross-adapter shared heaps). Measured on the RTX 3060, tiled resources tier 4, with a probe that must see the section's tiles in the mapped order or a refusal (`vi-gpu/src/section_tiles_tests.rs`, ignored by default since it removes the process's one device).

### Paged homes (what is done)

Pages mapped in the order they were allocated show one section's pages in order, so a buffer in physical pages is a few **runs** of consecutive pages of one section (`ConsoleMemory::runs`). Each run gets a heap of its own, opened from a view of just that part of its section (`Section::view`, `OpenExistingHeapFromAddress`, the call that gives the commit back), with a buffer placed over it: the buffer's **paged home** (`vi-gpu/src/paged.rs`). On the RTX 3060 the GPU reads the CPU's bytes and the CPU reads the GPU's writes through such a heap, as through a whole section's (`paged_tests.rs`).

- **What reads it.** Vertex and index data and root addresses (`list_output.rs`), buffer views (`view_maker.rs`) and buffer copies (`list_commands.rs`) ask the home for their range and get the run that holds it whole. The page table maps each run's pages to its run, so programs reading by address read the pages in place. A range across two runs, a view whose first byte is not a whole number of elements into its run, and every use that names the whole buffer (indirect arguments, copies to and from textures, queries) get the home's **copy** instead, which from then on is copied in before each submission that uses the buffer, as a copied home is.
- **Remaps.** The runs hold while what the pages show does not change. Console memory counts the views it unmaps (`ViewChanges`, one load before each submission); when the count moved, every paged home's runs are looked up again, and a home whose runs changed is made stale: its copy takes its place in the page table, its views are made again on the copy, and it is copied in from then on (logged once a second). Commands recorded before the look still read the runs as they were.
- **Limits.** At most 16 runs a buffer and 512 paged homes (`MAX_RUNS`, `MAX_PAGED_HOMES`); past them a buffer is a copied home. The copy is made with the home, so memory is as before.

Measured at the first-boot screens with the save in place (2 draws and a dispatch a frame; RTX 3060, driver 616.92, Ryzen 5 5600, `PVI_FRAME_TIMING`, 150-second runs, medians of the ten-second lines after the first three, then the median of 3 runs each: three of main at `95fb5cc`, then three with paged homes):

| | main | paged homes |
|---|---|---|
| copy in a frame (the `copy_in` span) | 12.07 ms (runs: 12.44, 12.07, 11.33) | under 0.01 ms (0.2 ms in 300 frames: the check of the count) |
| bytes copied in a frame | 178,176 KiB | 0 |
| frame, median / p90 | 33.3 / 33.6 ms | 33.3 / 33.6 ms |
| waiting for the next frame (`frame_wait`) | 20.45 ms | 32.70 ms |
| process commit at the end | 6,491 MiB | 6,487 MiB |

The 174 MiB buffer is two runs; 85 buffers in all get paged homes in the first 150 seconds, most one run each; no copy is copied in, and no runs moved. The presented frames were not compared, and the menus and the opening scene, which these runs did not reach, were not run. The frame stays at the title's 30 fps: the 12 ms the copy took is now spent waiting for the next frame.

Write tracking with page protection was the other road: `vi-memory` would protect every view of a page (aliases included), hear of kernel writes before they happen (`ReadFile` and `DirectStorage` already announce theirs to the write observer), and handle a second kind of fault, which the architecture's "Threads and locks" rule does not allow yet.

## Missing

1. **What the XOR modes assume.** Their addresses are exact for a given GPU configuration, but the console's own configuration is not published; `swizzle/xor.rs` states what is taken and how sure it is, and making an XOR layout logs it at `debug`:
   - RB+ patterns, as on every GFX10.3 part (high); a 256-byte pipe interleave, as on every GFX10 part (certain).
   - 16 pipes, the value of every GFX10.3 `GB_ADDR_CONFIG` Mesa records (Navi 21 `0x444`, Navi 22 `0x344`) (medium).
   - 8 packers on Series X, two per shader array of its four (medium); 4 on Series S for its two (low). `next` has no console choice yet, so nothing selects Series S.
   - A surface's own pipe and bank XOR is 0: the console runtime is not known to give placed textures one, and nothing passes a view's base-address bits to `Layout::with_pipe_bank_xor` yet. A texture with a nonzero one would detile scrambled within each block.

   If the configuration is wrong, an XOR texture the title fills by hand or streams comes out scrambled within 4 KiB or 64 KiB blocks (whole blocks stay in place); render targets, depth and UAV textures, which the GPU writes, are unaffected either way. XOR textures are now uploaded like any other (CPU or GPU pass), and `vi-hle`'s XG copies and element offsets work in them; no run has checked either against the title.
2. **Multisampled surfaces** have no addresses, nor does `4KB_R_X`: addrlib has no GFX10 pattern for it and no title is known to use it.
3. **Formats with no layout** (video formats) are not uploaded.
4. **Compression metadata** (DCC, HTILE, CMASK, FMASK) is not laid out: render targets and depth buffers are smaller than on the console.
5. **GPU writes are not copied back** to title memory, so a CPU read of a render target (a screenshot, a readback the title does by hand) sees stale bytes.
6. **Aliasing.** Resources placed over the same memory each get their own host texture; a GPU write through one is not seen through the other. A frame graph with transient heaps aliases this way.
7. **View formats.** The view's own format is not used: an sRGB view of a UNORM texture samples without the sRGB decode, and a typeless reinterpretation is not made.
8. **The GPU pass covers only memory a title buffer has opened** (placed textures beside buffers in a heap). Opening a heap for a texture alone is not done yet; committed textures are detiled on the CPU. It no longer leaks: title memory freed while a heap is open on it waits for the heap to close (`section.rs`, `SectionHeaps::free_when_closed`).

## `BCPack` tables

The decoder needs the format's constant tables (entropy models, rank tables, BC7 control codes, per-format dictionaries; 77,982 bytes). They are not the project's work and cannot be derived. `next` never embeds them: `vi-hle` reads them at run time from the file `PVI_BCPACK_TABLES` names, else `bcpack-tables.bin` in the game folder, and refuses `BCPack` requests (counted, once-a-second warning) when there is none. That stays the rule.

- They are not in the title's executables in this form (a search of the dump's `.exe` and `.dll` files for four 32-byte windows of the file found none), so the user's dump cannot supply them as it is; they come from the user.
- The old crate's copy (`crates/pvi-formats/src/bcpack-tables.bin`, the asset policy's one exception) is what the user can point `PVI_BCPACK_TABLES` at today. `next`'s tests read that copy by path (`vi-formats` with `include_bytes!`, `vi-hle` with a path); when `crates/` is deleted at M7 they must read `PVI_BCPACK_TABLES` and skip without it.
- The game folder on the test machine has no tables file and the variable is unset, so every `BCPack` request would be refused there now; none has arrived yet.

## Measurements

GPU detiling against the CPU detiler (`cargo test -p vi-gpu --release detile -- --ignored --nocapture`), medians of 3 runs of medians of 5, RTX 3060, driver 616.92, Ryzen 5 5600 (one thread). The GPU time is a whole submission: detile from an upload heap (system memory, as a section is), copy the rows out to a readback buffer, wait.

| Texture | Bytes | CPU detile | GPU submission |
|---|---|---|---|
| 4096x4096 RGBA8 `64KB_S`, 13 mips | 85 MiB | 68.1 ms | 8.7 ms |
| 4096x4096 BC7 `4KB_S`, 13 mips | 21 MiB | 11.0 ms | 2.1 ms |
| 2048x2048 R8 `64KB_D`, 12 mips | 5 MiB | 5.3 ms | 1.2 ms |

Every mode on one 4096x4096 RGBA8 mip (64 MiB), and the thick modes on a 256x256x256 RGBA8 volume (64 MiB), Series X configuration (`detile::tests::every_mode`):

| Mode | CPU detile | GPU submission |
|---|---|---|
| linear | 8.0 ms | 10.6 ms |
| `256B_S`, `256B_D` | 34.7, 32.7 ms | 6.5, 5.8 ms |
| `4KB_S`, `4KB_D` | 49.6, 60.7 ms | 6.5, 5.9 ms |
| `64KB_S`, `64KB_D` | 66.6, 63.5 ms | 6.5, 5.9 ms |
| `64KB_S_T`, `64KB_D_T` | 69.3, 69.7 ms | 6.5, 5.9 ms |
| `4KB_S_X`, `4KB_D_X` | 64.8, 66.4 ms | 6.6, 5.9 ms |
| `64KB_S_X`, `64KB_D_X` | 68.9, 66.3 ms | 6.5, 5.9 ms |
| `64KB_R_X` | 67.2 ms | 5.9 ms |
| `64KB_Z_X` | 109.3 ms | 5.9 ms |
| volume `4KB_S`, `64KB_S` | 94.2, 98.7 ms | 5.7, 5.5 ms |
| volume `64KB_S_T`, `4KB_S_X`, `64KB_S_X` | 93.1, 97.7, 95.1 ms | 5.6, 5.5, 5.6 ms |
| volume `64KB_D_X` | 113.1 ms | 9.3 ms |

The CPU copies runs of elements contiguous in memory: four 4-byte elements in the thin `_S`, `_D` and `_R` tiles, two in the `_Z` and thick tiles, where another coordinate's bit follows the first X bit; hence the slower `64KB_Z_X` and volumes. On the GPU path the CPU only records 44 root constants and a dispatch per subresource, plus the change hash.
