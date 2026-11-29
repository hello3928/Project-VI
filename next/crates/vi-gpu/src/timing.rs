//! The GPU side of the frame breakdown `PVI_FRAME_TIMING` turns on
//! (`vi_core::timing`): the frames' lengths, the spans of our work that a
//! frame waits for or pays for, and the D3D12.X methods by where they
//! run (`crate::xbox::object::METHOD_TIMES`).
//!
//! [`report`] logs three lines and starts every count again: a runner
//! calls it now and then, from a thread of its own.

use vi_core::timing::{FrameTimes, Span, SpanReport};

/// Present to present on the title's queue.
pub(crate) static FRAMES: FrameTimes = FrameTimes::new();

/// `PresentX` as a whole.
pub(crate) static PRESENT: Span = Span::new("present");
/// The swap chain's own `Present`.
pub(crate) static PRESENT_DXGI: Span = Span::new("dxgi_present");
/// Host `ExecuteCommandLists` and its fence signal.
pub(crate) static SUBMIT: Span = Span::new("submit");
/// What [`crate::xbox::gpu::Gpu::retire`] lets go of and counts.
pub(crate) static RETIRE: Span = Span::new("retire");
/// Frame-event waits: the title sleeping on the frame clock.
pub(crate) static FRAME_WAIT: Span = Span::new("frame_wait");
/// Binding a draw's or dispatch's programs.
pub(crate) static BIND: Span = Span::new("bind");
/// A pipeline's host pipeline looked up, on the title's thread.
pub(crate) static PIPELINE_REQUEST: Span = Span::new("pipeline_request");
/// A host pipeline made, on the builder's thread.
pub(crate) static PIPELINE_BUILD: Span = Span::new("pipeline_build");
/// A texture's change check, hashing included.
pub(crate) static TEXTURE_CHECK: Span = Span::new("tex_check");
/// Hashing a texture's title bytes, on the hashing thread
/// (`crate::texture::hasher`).
pub(crate) static TEXTURE_HASH: Span = Span::new("tex_hash");
/// A texture detiled on the CPU into staging memory, recorded.
pub(crate) static UPLOAD_CPU: Span = Span::new("upload_cpu");
/// Upload memory leased for an upload (`crate::texture::upload_pool`).
pub(crate) static UPLOAD_LEASE: Span = Span::new("upload_lease");
/// A texture's upload through the GPU detiling pass, recorded.
pub(crate) static UPLOAD_GPU: Span = Span::new("upload_gpu");
/// The extent of the mapping title memory lies in, asked of the system.
pub(crate) static SECTION_QUERY: Span = Span::new("section_query");
/// Copied buffers' bytes copied in before a submission.
pub(crate) static COPY_IN: Span = Span::new("copy_in");
/// A bottom-of-pipe write that is a fence's value.
pub(crate) static BOTTOM_SIGNAL: Span = Span::new("bottom_signal");
/// A bottom-of-pipe write recorded on the GPU or made by the CPU.
pub(crate) static BOTTOM_WRITE: Span = Span::new("bottom_write");
/// A host texture made for a title texture.
pub(crate) static TEXTURE_MAKE: Span = Span::new("tex_make");
/// The GPU's time on our lists, from timestamps (`crate::submit`).
pub(crate) static GPU_BUSY: Span = Span::new("gpu_busy");

/// How many D3D12.X methods the method line names.
const TOP_METHODS: usize = 12;

/// Logs the frames since the last report (median, 90th percentile and
/// longest), the spans with their time per frame, and the D3D12.X
/// methods that took longest; every count starts again.
pub fn report() {
    let frames = FRAMES.take();
    tracing::info!(
        frames = frames.frames,
        median_ms = format_args!("{:.1}", frames.median_ms),
        p90_ms = format_args!("{:.1}", frames.p90_ms),
        max_ms = format_args!("{:.1}", frames.max_ms),
        "frame timing"
    );
    let spans = SpanReport::take(
        [
            &PRESENT,
            &PRESENT_DXGI,
            &SUBMIT,
            &RETIRE,
            &FRAME_WAIT,
            &BIND,
            &PIPELINE_REQUEST,
            &PIPELINE_BUILD,
            &TEXTURE_CHECK,
            &TEXTURE_HASH,
            &UPLOAD_CPU,
            &UPLOAD_LEASE,
            &UPLOAD_GPU,
            &TEXTURE_MAKE,
            &SECTION_QUERY,
            &COPY_IN,
            &BOTTOM_SIGNAL,
            &BOTTOM_WRITE,
            &GPU_BUSY,
        ],
        frames.frames,
    );
    tracing::info!("gpu spans (count/ms/ms per frame/longest ms): {spans}");
    let methods = crate::xbox::object::METHOD_TIMES.take_top::<TOP_METHODS>(frames.frames);
    tracing::info!(
        calls = methods.all().count,
        ms = format_args!("{:.1}", methods.all().millis()),
        "d3d12.x methods: {methods}"
    );
}
