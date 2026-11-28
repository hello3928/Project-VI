# Project VI `next`: the shader binding contract

How a translated program (HLSL from `vi-shader`, compiled by DXC) expects the host to bind what the console program reads, and what `vi-gpu` binds. Both sides follow this document. A change to it is one commit that changes this file, the HLSL output and the GPU binding together, or a version bump both check.

This is version 4 (`vi_shader::ABI_VERSION`). Version 2 adds the view-stride table, the program's own host constants in dwords 4-7 (fixed samplers, the title heap addresses), the sampler-table entry size, and decides the stage-to-stage parameter layout and how 64-lane programs run on 32-lane hosts. Version 3 adds the fixed-sampler table (`t4, space1`) for the fixed samplers that do not fit in the host constants, and writable typed buffer views. Version 4 adds the written-view slot table (`t5, space1`), so a title view the programs both read and write has a shader resource view and an unordered access view side by side, each in its own table, and a draw recorded before the title switches between them reads the kind it was translated for.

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
| View slot table | root SRV `t0, space1`: `StructuredBuffer<uint>` | Title view index → host heap slot of its shader resource view (a texture read, a typed buffer of a program that writes none). A slot of `0xFFFFFFFF` means "not made": the program reads zeros and writes nothing (the GPU side counts the miss and makes the view for a later draw). Read only by programs whose `Interface` sets `view_slots`. |
| Sampler slot table | root SRV `t1, space1`: `StructuredBuffer<uint>` | Title sampler index → host sampler heap slot, same rule. |
| Page table | root SRV `t2, space1`: `StructuredBuffer<uint2>` | Per 64 KiB title page, indexed by `(address - base) >> 16` with `base` in the host constants: `x` = host heap slot of a raw view (`RWByteAddressBuffer`) of the memory holding it, `y` = the page's byte offset in that view. A raw view holds at most 2^27 dwords, so a section is viewed in windows of 256 MiB, and `y` is the offset in the section only for sections up to 256 MiB. `x = 0xFFFFFFFF`: unmapped, reads 0, writes dropped. The table covers 64 GiB of title addresses from `base`; the program treats addresses outside as unmapped. |
| View-stride table | root SRV `t3, space1`: `StructuredBuffer<uint>` | Title view index → the buffer view's stride in bytes, as the console descriptor says (dword 1, bits 16-29). Read only by programs whose `Interface` sets `view_strides` (indexed buffer accesses through table views). |
| Fixed-sampler table | root SRV `t4, space1`: `StructuredBuffer<uint>` | Entry `k`: the host sampler heap slot of `Interface::fixed_samplers[k]`, a sampler the program's code fixes (its four console dwords) that found no free host constant. Read only by programs whose `fixed_samplers` is not empty; per program, at most `vi_shader::MAX_FIXED_SAMPLERS` entries. Like `b1, space1`, a root parameter per translated stage, seen by that stage only, so each program of a pipeline reads its own table. |
| Written-view slot table | root SRV `t5, space1`: `StructuredBuffer<uint>` | Title view index → host heap slot of its unordered access view: what `ViewUse::unordered` says (raw buffers, written textures, a written program's typed buffers), same rule for `0xFFFFFFFF`. Read only by programs whose `Interface` sets `written_view_slots`. A view a program both reads and writes as a texture is two `ViewUse`s, one per table. |
| Constants the host adds | root constants `b1, space1` (8 dwords) | At fixed dwords: 0 and 1, the page table's `base` (low, high); 2, the base vertex of an indexed draw (0 for a non-indexed draw, whose `SV_VertexID` already counts from its first vertex); 3, its first instance. Dwords 4 to 7 hold the program's own values, as its `Interface` lists them (below). |

A console descriptor loaded from a table (`s_load` at the table base plus a constant or computed offset, traced by `vi-shader`'s resource stage) becomes `ResourceDescriptorHeap[ViewSlots[i]]`, with `i` the table's title heap index plus the byte offset / 32 for views (8-dword entries), / 16 for samplers (4-dword entries). The program does not load the descriptor: its dwords hold their own heap byte addresses, so the code's own address arithmetic (a constant entry, or a computed index into the dynamic-resource heap) finds the entry. A descriptor the program builds or reads from memory as data is read through the page table as words, and only buffer descriptors built that way are supported (the access goes through the page table at the descriptor's base address, bounds checked against its records); an image or sampler descriptor built in code is a refusal with a reason.

How views are read, so the GPU side makes the matching host view at the slot:

- raw buffer views (`ViewKind::Raw`): `RWByteAddressBuffer`, a raw unordered access view at the descriptor's base whatever its stride (the program scales a record index by the stride itself), so read-only and written buffers are one kind;
- typed buffer views (`ViewKind::Typed`): `Buffer<float4>` of the descriptor's format, read and written as floats the view converts, in elements of the format's size from the descriptor's base: the program reads element (record index × the descriptor's stride + byte offset) / the format's size, which it takes from the descriptor's format (dword 3, bits 12-18) read through the page table at the heap's address (`HostConstant::HeapAddress`), and reads a format of no known size as past the view's end; in a program that writes a typed view (`buffer_store_format_xyzw`), every typed view it uses is `RWBuffer<float4>`, an unordered access view, and its `ViewUse` says `writes`; the GPU side refuses such a view, counted, where the host cannot load and store its format through an unordered access view (`TypedUAVLoadAdditionalFormats` and the format's support) or the descriptor swizzles its channels (an unordered access view has no component mapping);
- textures (`ViewKind::Texture(dim)`): `Texture*<float4>` for sampling and loads, `RWTexture*<float4>` where `writes` is set; `ViewKind::TextureUint(dim)`: `RWTexture*<uint>` for atomics.

The vertex program's vertex index (the console's v0) is `SV_VertexID` plus host constant 2, as the console's includes the base vertex.

### The program's own host constants (dwords 4-7)

| `HostConstant` | Dword holds |
|---|---|
| `ImmediateSampler(words)` | The host sampler heap slot of a sampler the program's code fixes (the console sampler's four dwords, which the GPU side turns into a host sampler). |
| `HeapAddress { samplers, high }` | The low or high dword of the title GPU address of the title's view (or sampler) descriptor heap. A program that reads descriptor dwords as data (a texture's size from its descriptor, a null test) loads them through the page table at this address plus the entry's byte offset. |

A program's values take dwords 4-7 in the order its code first needs them. Fixed samplers that find no free dword go to the fixed-sampler table (above); a heap address that finds none is refused.

## Stage to stage

Every console parameter export (`exp param<n>`, the vertex or mesh program's output row `r` from the stage data) is one `nointerpolation uint4` with the semantic `ATTR<r>` (`r` the output signature register), holding the exported dwords as they are: 32-bit values, or two 16-bit halves. The pixel program declares the same `ATTR<r>` for its input signature register `r` and interpolates itself, as the console does: `P0 + i·P10 + j·P20` from the attribute at each vertex (`GetAttributeAtVertex`) and the barycentrics `SV_Barycentrics` (with the interpolation mode of the console's i/j registers). A mesh program's per-primitive outputs are `ATTR<r>` of its primitive signature. Linking is by these semantics: the register numbers must agree between the two programs' signatures, as they do for the title's pipelines. D3D12 links by hardware register, which DXC assigns in declaration order, so both sides declare the same layout whatever rows each uses: `SV_Position` first, then `ATTR0` up to the highest row the program writes or reads, every row in ascending order (a vertex program writes the rows it does not export as 0; a pixel program declares `SV_Position` even where it does not read it), and only then anything else (a mesh program's clip and cull distances, a pixel program's barycentrics and front face). A pixel program's rows are then a prefix of its vertex program's. Rows a program does not write are declared whole too (`uint4`): DXC packs narrower elements into other rows' registers. A mesh program whose outputs, declared so, take more than the validator's 32 KiB (each output's dwords times the vertex or primitive count rounded up to 32) is refused with that reason.

`SV_Position` is the console's `pos0` export; the pixel program reads `SV_Position` where it reads the position registers, and `SV_IsFrontFace` as 1 or 0.

A mesh program's `exp pos1`-`pos3` are, in this order, the vectors `PA_CL_VS_OUT_CNTL` enables: the misc vector (bit 21), distances 0-3 (bit 22) and distances 4-7 (bit 23). Distance `4d + c` is component `c` of `SV_ClipDistance<d>` where the register enables it as a clip distance (bits 0-7), and of `SV_CullDistance<d>` where it enables it as a cull distance (bits 8-15); each vector is as long as its highest enabled distance, its other components 0 (which neither clips nor culls). Of the misc vector only the point size may be written, and it is dropped (hosts have none); an edge flag, layer or viewport export is refused, as are more than eight distances.

## Wave size

`Interface::wave_size` is the wave size a compute program declares (`[WaveSize]`). Shader model 6.6 lets no other stage choose one, so a mesh program has none and is written for any host: a 64-lane mesh program of more than 32 threads always runs as two halves, which a 64-lane host runs correctly too. A 32-lane program runs as it is. A 64-lane program runs whole on a 64-lane host, and on a 32-lane host as two 32-lane halves: console lane `n` is group thread `n mod 64`, in host wave `n / 32`. Operations within a quad, a row of 16 or a half (DPP, `v_permlane16`/`x16`, `ds_swizzle`, the lane index) are exact; ballots, wave tests, lane reads, first-lane reads and backward permutes that need the other half go through group-shared memory (`vi_share`: every lane stores its value and its bit of the console wave's mask, between group barriers; 66 dwords per console wave beside the program's own LDS), where every thread of the group reaches the op together (on conditions the same in every thread, outside loops that lanes leave at different iterations or that the group's waves run a different number of times), or, where the op lies only in branches on lane conditions entered from such a point, after those branches are closed around it and opened again (each branch's condition is kept in a variable, `c<n>`; the threads outside them take part with no lane, and a lane read, which reads lanes whatever their EXEC, is split only where its source is defined before those branches, so that every lane holds it); elsewhere they, and loop-exit values that need the other half, are refused, unless the translation is asked to approximate (`Options::approximate_halves`: each half acts as if the other were inactive). A group of at most 32 threads, and every vertex and pixel program, uses one half only, which the console itself can run.

## What a translation result declares

`vi_shader::Interface` (written by the HLSL stage, read by `vi-gpu`):

- the stage and its HLSL entry point and profile (`vs_6_6`, `ps_6_6`, `cs_6_6`, `ms_6_6`);
- the wave size the program needs (`[WaveSize]`), if any; the thread-group size;
- user-data dwords read, and for each the root argument it holds (dword `o` of root constants `p`, the table base of descriptor table `p` and whether it holds samplers, or the low or high half of root descriptor `p`'s address), since the console's root signature lays them out in SGPRs and only the program's metadata says how;
- whether it uses the view slots, the written-view slots, the sampler slots, the page table (and writes through it), the view strides, which host constants at which dwords, and the fixed samplers in the fixed-sampler table;
- each view it reads by table, index within the table (or "computed"), kind (raw, typed, texture dimension, unsigned texture) and whether it writes it; each sampler by table and index;
- vertex inputs (semantic, signature register, component type), the parameters it writes or reads (`ATTR<r>`), pixel outputs and their component types; mesh output limits; group-shared memory;
- the source program's hash, for breadcrumbs and the cache.

## Versioning

`vi_shader::ABI_VERSION` is a number in the cache key and in every `Interface`. The GPU side refuses an `Interface` of another version (counted, never a crash), so an old cache entry can never be bound wrongly.

## Open points

Decided by the first working draws, then written here:

- clip and cull distances of vertex programs (their stage data does not carry `PA_CL_VS_OUT_CNTL`), and per-primitive inputs of pixel programs;
- the first instance: the console's instance id VGPR does not include it, so no program reads host constant 3 yet.
