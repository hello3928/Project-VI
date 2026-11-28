# Project VI `next`: title textures on the host

How a title texture (its memory in the console's layout: swizzle mode, mips, arrays, block compression, `BCPack`) becomes something a host shader can sample, what is missing, and what is wrong. Measured on an RTX 3060 (driver 616.92, Windows 11, title 1.0.2.1). [architecture.md](architecture.md) says why textures get a video-memory home at all.

## The path today

1. **Layout.** When the title makes a texture (`vi-gpu/src/xbox/resource.rs`), its console layout comes from the description (`xbox/layout.rs`): the layout field is `0x100 | mode`, 1 for linear, or 0 for the library's pick (linear for 1D, `64KB_Z_X` for depth, `64KB_R_X` for render targets, `4KB_S` otherwise, the old runtime's rule; `vi-hle`'s `XGSuggestSwizzleMode` gives the same). `vi-formats::Layout` places every mip and slice as addrlib does: block sizes, mip tails, arrays, thick and thin 3D, BC formats as 4x4 blocks of 8 or 16 bytes. Formats it does not lay out (two-plane depth with stencil, video formats) are packed and never uploaded.
2. **Home.** The texture gets a committed host texture of the same shape (`xbox/textures.rs::host_desc`): the console's format number where PC has one, depth formats as typeless, render-target, depth and UAV flags. Its title memory stays where the title put it.
3. **When it is uploaded.** Before a list uses it (a view a draw binds, a target, a present copy), `TextureStates::require` asks `HostTexture::check`: a new texture, or one whose memory the host wrote for the title (file reads and `DirectStorage` report through the write observer), is uploaded; any other is hashed at most once a frame, within 32 MiB of hashing a frame, and uploaded when the hash moved. A texture the GPU wrote is not compared again until the title's memory is reported written. Uploads are recorded on the title's thread, on the list that uses the texture.
4. **Detiling.** By the GPU pass (`vi-gpu/src/detile.rs`, `vi-formats/src/detile.rs`) when the texture's memory lies in a section a title buffer has opened as a heap: a compute program reads the tiled bytes in place over PCIe and writes linear rows into a video-memory buffer, which `CopyTextureRegion` copies into the texture. Otherwise on the CPU (`vi-formats/src/copy.rs`) into an upload buffer made for the upload.
5. **Views.** An image view (`T#`) becomes an SRV or UAV of the host texture with the view's dimension, mips, slices and component selects, in the *texture's* format (`xbox/image_views.rs`).

`BCPack` never reaches this path: it is a `DirectStorage` compression, undone on the CPU in `vi-hle` (`storage/codecs.rs`, decoder in `vi-formats/src/bcpack`) before the bytes land in title memory, where they are plain BC blocks in the texture's layout.

## What the title makes (boot to its first frames)

A 100-second run, counted at creation (a census line kept out of the tree): 482 textures, 3 draws a frame, 30 fps, and **no upload at all** in either path. By mode: 323 `64KB_Z_X` (depth, 312 of them asking for depth and UAV together), 51 `64KB_R_X` (render targets), 76 `256B_D` (UAV), 17 linear, 15 `4KB_S`. Every one but the linear ones is a render target, depth or UAV texture, so the GPU writes it; no BC format appears yet, and no `DirectStorage` `BCPack` request arrives. Four textures in XOR modes are read before the GPU writes them and hold zeros. The presented frame is a 3840x2160 RGBA8 `64KB_R_X` render target, and it is black (`PVI_CAPTURE`).

So nothing on screen depends on texture data yet; the streamed textures of the menus will be the first that do.

## Done

| | Where |
|---|---|
| Layouts of every GFX10 mode (sizes, alignment, mips, tails, arrays, 3D, BC blocks), checked against the old runtime | `vi-formats/src/layout.rs`, `tests/oracle_layout.rs` |
| Element addresses and CPU tile/detile for linear and the modes without pipe/bank XOR | `vi-formats/src/swizzle.rs`, `copy.rs` |
| GPU detiling: the program, its constants, a CPU model checked element by element against the layout; on the RTX 3060 it matches the CPU reference and costs a ninth of it (below) | `vi-formats/src/detile.rs`, `vi-gpu/src/detile.rs` |
| Change tracking: the write observer, a per-frame hash budget, GPU-written textures left alone | `vi-gpu/src/texture.rs` |
| `BCPack` decoding and `DirectStorage`'s codecs, tables from the user's files | `vi-formats/src/bcpack`, `vi-hle/src/storage/codecs.rs` |

## Missing

1. **Pipe and bank XOR modes** (`_X`, `_T`). They have a layout but no address equation: it depends on the GPU's pipe, bank and packer configuration, which differs between Series X and S and is not known here. A texture in one is never uploaded; it holds zeros until the GPU writes it. Today only render targets, depth and UAV textures use them, which is safe; a title copy into or out of one, a CPU write, or a streamed texture in an `_X` mode is not.
2. **Multisampled surfaces** have no addresses either.
3. **Formats with no layout** (two-plane depth with stencil 118-120, video formats) are not uploaded; stencil planes are not separate.
4. **Compression metadata** (DCC, HTILE, CMASK, FMASK) is not laid out: render targets and depth buffers are smaller than on the console.
5. **GPU writes are not copied back** to title memory, so a CPU read of a render target (a screenshot, a readback the title does by hand) sees stale bytes.
6. **Aliasing.** Resources placed over the same memory each get their own host texture; a GPU write through one is not seen through the other. A frame graph with transient heaps aliases this way.
7. **View formats.** The view's own format is not used: an sRGB view of a UNORM texture samples without the sRGB decode, and a typeless reinterpretation is not made.
8. **The GPU pass covers only memory a title buffer has opened** (placed textures beside buffers in a heap). Opening a heap for a texture alone is held back by the leak below; committed textures are detiled on the CPU.
9. **Per-upload allocations.** Each upload makes a committed buffer (staging or rows) and CPU-hashes the whole texture; both belong in a pool and a worker (coding standard rule 3, architecture "Threads").

## Wrong

- **Title memory freed while a D3D12 heap is open on it is not given back.** In the `vi-gpu` tests, a committed buffer's `vi-memory` section is still alive after the title releases the buffer and the device retires its home; a texture whose heap was closed before the free gives its section back. Each released title buffer is released while its home (and heap) is kept for the GPU, so each one keeps its section and its commit; the 4,096-section ceiling ends a long enough run. The fix belongs to resource lifetime: keep a resource's allocation with its entombed home, so `XMemFree` runs after the heap is closed (`xbox/resource.rs`, `xbox/resources.rs`).
- **Depth with UAV.** 312 of the title's depth textures ask for depth and unordered access together, which D3D12 refuses; the host drops UAV, so a UAV view of one fails. (Resource descriptions; noted for that work.)

## `BCPack` tables

The decoder needs the format's constant tables (entropy models, rank tables, BC7 control codes, per-format dictionaries; 77,982 bytes). They are not the project's work and cannot be derived. `next` never embeds them: `vi-hle` reads them at run time from the file `PVI_BCPACK_TABLES` names, else `bcpack-tables.bin` in the game folder, and refuses `BCPack` requests (counted, once-a-second warning) when there is none. That stays the rule.

- They are not in the title's executables in this form (a search of the dump's `.exe` and `.dll` files for four 32-byte windows of the file found none), so the user's dump cannot supply them as it is; they come from the user.
- The old crate's copy (`crates/pvi-formats/src/bcpack-tables.bin`, the asset policy's one exception) is what the user can point `PVI_BCPACK_TABLES` at today. `next`'s tests read that copy by path (`vi-formats` with `include_bytes!`, `vi-hle` with a path); when `crates/` is deleted at M7 they must read `PVI_BCPACK_TABLES` and skip without it.
- The game folder on the test machine has no tables file and the variable is unset, so every `BCPack` request would be refused there now; none has arrived yet.

## Measurements

GPU detiling against the CPU detiler (`cargo test -p vi-gpu --release detile -- --ignored --nocapture`), medians of 5, RTX 3060, driver 616.92, Ryzen 5 5600 (one thread). The GPU time is a whole submission: detile from an upload heap (system memory, as a section is), copy the rows out to a readback buffer, wait.

| Texture | Bytes | CPU detile | GPU submission |
|---|---|---|---|
| 4096x4096 RGBA8 `64KB_S`, 13 mips | 85 MiB | 109.4 ms | 11.6 ms |
| 4096x4096 BC7 `4KB_S`, 13 mips | 21 MiB | 13.9 ms | 2.2 ms |
| 2048x2048 R8 `64KB_D`, 12 mips | 5 MiB | 7.2 ms | 1.2 ms |

On the GPU path the CPU only records 25 root constants and a dispatch per subresource, plus the change hash.
