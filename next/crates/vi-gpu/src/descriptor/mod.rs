//! Descriptors on use: the title's descriptor heaps are its own memory,
//! holding GPU-native words; the host heap is a cache of the ones draws
//! reference, made on first reference and reused while the words stay
//! the same.
//!
//! - [`decode`]: the console's descriptor words (GFX10 `V#`, `T#`, `S#`),
//!   decoded and encoded.
//! - [`host`]: decoded descriptors as D3D12 descriptions.
//! - [`slots`]: which host slot holds which title descriptor; eviction and
//!   release.
//! - [`cache`]: the host shader-visible heap behind the slot book.

pub mod cache;
pub mod decode;
pub mod host;
pub mod slots;

pub use cache::{
    Access, CacheKind, Claim, DescriptorCache, MAX_FIXED_SLOTS, MAX_HOST_SAMPLER_SLOTS,
    MAX_HOST_VIEW_SLOTS, SamplerRef, ViewMaker, ViewRef, table_memory, write_sampler,
};
pub use decode::{
    BufferView, Channel, ConsoleView, DecodeError, Format, ImageKind, ImageView,
    SAMPLER_DESCRIPTOR_BYTES, Sampler, SamplerWords, Swizzle, VIEW_DESCRIPTOR_BYTES, ViewWords,
    Wrap, decode_sampler, decode_view, encode_sampler, encode_view,
};
pub use slots::{
    HostSlot, MAX_TITLE_HEAP_DESCRIPTORS, MAX_TITLE_HEAPS, MAX_TRACKED_RESOURCES, ResourceId,
    SlotCounts, TableMemory, TitleHeapId,
};
