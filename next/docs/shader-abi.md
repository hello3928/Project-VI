# Project VI `next`: the shader binding contract

How a translated program (HLSL from `vi-shader`, compiled by DXC) expects the host to bind what the console program reads, and what `vi-gpu` binds. Both sides follow this document. A change to it is one commit that changes this file, the HLSL output and the GPU binding together, or a version bump both check.

## Principles

- **One root signature per stage set**, with a fixed layout. Pipelines do not embed their own root signatures; the GPU side makes a handful and reuses them. A program declares what it uses in its translation result (`vi_shader::Interface`, below), and the GPU side binds only that.
- **Descriptors through the heap.** SM 6.6 `ResourceDescriptorHeap[]` and `SamplerDescriptorHeap[]`, with the root signature flags `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`. The host heap is the on-use cache (`vi_gpu::descriptor`), so a program never indexes it with a title index directly: it looks the title index up in a slot table first.
- **Title memory through the page table**, reaching the sections themselves (architecture: the central decision).
- **Nothing in a program depends on host state it does not declare.**

## Bindings

All in `space0` unless named.

| What | Register | Contents |
|---|---|---|
| User data | `b0` (32 dwords): root constants for compute; a root CBV per stage for graphics and mesh, of the same 32 dwords | The console's user SGPRs for the stage, as the title set them, with one change: a root parameter that is a descriptor table holds the **title heap index** of the table's first descriptor (not an address). Root descriptor addresses stay title GPU addresses. Programs read it as a `cbuffer` at `b0`, which HLSL binds the same way from either. (Five stages of 32 root constants do not fit a root signature's 64 dwords.) |
| View slot table | root SRV `t0, space1`: `StructuredBuffer<uint>` | Title view index → host heap slot. A slot of `0xFFFFFFFF` means "not made": the program reads zeros and writes nothing (the GPU side counts the miss and makes the view for a later draw). |
| Sampler slot table | root SRV `t1, space1`: `StructuredBuffer<uint>` | Title sampler index → host sampler heap slot, same rule. |
| Page table | root SRV `t2, space1`: `StructuredBuffer<uint2>` | Per 64 KiB title page, indexed by `(address - base) >> 16` with `base` in the host constants: `x` = host heap slot of a raw view (`RWByteAddressBuffer`) of the memory holding it, `y` = the page's byte offset in that view. A raw view holds at most 2^27 dwords, so a section is viewed in windows of 256 MiB, and `y` is the offset in the section only for sections up to 256 MiB. `x = 0xFFFFFFFF`: unmapped, reads 0, writes dropped. The table covers 64 GiB of title addresses from `base`. |
| Constants the host adds | root constants `b1, space1` (8 dwords) | Per-draw values HLSL needs from the host, at fixed dwords: 0 and 1, the page table's `base` (low, high); 2, the draw's first vertex (base vertex for indexed draws); 3, its first instance; 4 to 7 unused. Each one used is listed in the `Interface`. |

A console descriptor loaded from a table (`s_load` of 8 dwords at `table + 32 × i`, traced by `vi-shader`'s resource stage) becomes `ResourceDescriptorHeap[ViewSlots[table_index + i]]`. A descriptor the program builds or reads from memory as data is read through the page table as words, and only buffer descriptors built that way are supported (a raw view of the section plus the descriptor's base offset); an image descriptor built in code is a refusal with a reason.

## What a translation result declares

`vi_shader::Interface` (written by the HLSL stage, read by `vi-gpu`):

- the stage and its HLSL entry point and profile (`vs_6_6`, `ps_6_6`, `cs_6_6`, `ms_6_6`);
- the wave size the program needs (`[WaveSize]`), if any;
- user-data dwords read, and for each the root argument it holds (dword `o` of root constants `p`, the table base of descriptor table `p`, or the low or high half of root descriptor `p`'s address), since the console's root signature lays them out in SGPRs and only the program's metadata says how;
- whether it uses the view slots, the sampler slots, the page table, and which host constants;
- each view it reads by kind (raw, structured with stride, typed, texture dimension, UAV) so the GPU side makes the right host view;
- vertex inputs, pixel outputs and their formats; mesh output limits;
- the source program's hash, for breadcrumbs and the cache.

## Versioning

`vi_shader::ABI_VERSION` is a number in the cache key and in every `Interface`. The GPU side refuses an `Interface` of another version (counted, never a crash), so an old cache entry can never be bound wrongly.

## Open points

Decided by the first working draws, then written here:

- host constants past the four above;
- the pixel shader's input interpolation and the vertex shader's output layout, which must match between stages;
- how 64-lane programs that exchange across halves run on 32-lane hosts.
