//! The threads that make host pipelines off the title's threads: they
//! translate a pipeline's shaders with the installed translator
//! (`crate::shader`) and make the host pipeline with the fixed root
//! signature of its stage set (`crate::binding::root`). There are
//! [`builder_threads`] of them, each with its own queue; a pipeline goes
//! to the next queue in turn with room.
//!
//! A pipeline is queued by its first draw ([`Builder::queue`]); the draw
//! and every one after it are skipped until the host pipeline is ready,
//! never waited for. A pipeline whose shaders the translator refuses, or
//! whose interfaces cannot be bound, is marked failed with the reason
//! logged once at debug level.

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12PipelineState,
    ID3D12RootSignature,
};

use crate::binding::{Interface, RootSignatures, StageSet, interface};
use crate::breadcrumbs::ShaderHashes;
use crate::device::TextureFormats;
use crate::error::{GpuError, Result};
use crate::shader::{Refusal, Stage, Translated};
use crate::xbox::pipeline::Shader;
use crate::xbox::pipeline_state::{self, GraphicsState};
use crate::xbox::rectangles::RectangleShaders;

/// The most pipelines waiting for the builder, over all its threads; a
/// draw past it asks again next time.
pub(crate) const BUILD_QUEUE: usize = 1_024;

/// The most builder threads.
pub(crate) const MAX_BUILDER_THREADS: usize = 8;

/// How many builder threads to run: the processors less two (for the
/// title's own threads), at least one and at most
/// [`MAX_BUILDER_THREADS`].
pub(crate) fn builder_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get().saturating_sub(2))
        .clamp(1, MAX_BUILDER_THREADS)
}

/// Where a pipeline's host pipeline is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Status {
    /// Nobody has asked for it.
    Unrequested = 0,
    /// Waiting for the builder.
    Queued = 1,
    /// Made.
    Ready = 2,
    /// Not made, and never will be.
    Failed = 3,
}

/// What the builder makes a host pipeline of, and the result.
#[derive(Debug)]
pub(crate) struct Build {
    status: AtomicU8,
    set: StageSet,
    pub(crate) shaders: Vec<Arc<Shader>>,
    hashes: ShaderHashes,
    /// The graphics state, for graphics and mesh pipelines.
    graphics: Option<GraphicsState>,
    host: OnceLock<ID3D12PipelineState>,
}

impl Build {
    /// A build of `shaders`, with `graphics` state for a graphics or mesh
    /// pipeline, not yet asked for.
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<GraphicsState>) -> Self {
        let stages: Vec<Stage> = shaders.iter().map(|s| s.stage()).collect();
        let hash = |at: usize| shaders.get(at).map_or(0, |s| s.hash());
        Self {
            status: AtomicU8::new(Status::Unrequested as u8),
            set: StageSet::of(&stages),
            hashes: ShaderHashes([hash(0), hash(1)]),
            shaders,
            graphics,
            host: OnceLock::new(),
        }
    }

    /// Where its host pipeline is.
    pub(crate) fn status(&self) -> Status {
        match self.status.load(Ordering::Acquire) {
            1 => Status::Queued,
            2 => Status::Ready,
            3 => Status::Failed,
            _ => Status::Unrequested,
        }
    }

    pub(crate) fn set_status(&self, status: Status) {
        self.status.store(status as u8, Ordering::Release);
    }

    /// Its stage set.
    pub(crate) fn stage_set(&self) -> StageSet {
        self.set
    }

    /// Its shader hashes, for breadcrumbs.
    pub(crate) fn hashes(&self) -> ShaderHashes {
        self.hashes
    }

    /// The host pipeline, once ready.
    pub(crate) fn host(&self) -> Option<&ID3D12PipelineState> {
        self.host.get()
    }

    /// The interfaces of its translated programs, once ready.
    pub(crate) fn interfaces(&self) -> impl Iterator<Item = &Interface> {
        self.programs().map(|(_, interface)| interface)
    }

    /// Its translated programs, once ready, with their interfaces.
    pub(crate) fn programs(&self) -> impl Iterator<Item = (&Shader, &Interface)> {
        self.shaders.iter().filter_map(|s| {
            let translated = s.translated().and_then(core::result::Result::ok)?;
            Some((s.as_ref(), &translated.interface))
        })
    }
}

/// The threads that make host pipelines, and their queues.
#[derive(Debug)]
pub(crate) struct Builder {
    jobs: Vec<SyncSender<Arc<Build>>>,
    threads: Vec<JoinHandle<()>>,
    /// The queue the next pipeline tries first.
    next: AtomicUsize,
}

impl Builder {
    /// The builder for host device `device`, whose textures can be
    /// `textures`, binding with `roots`, with [`builder_threads`] threads.
    ///
    /// # Errors
    /// [`GpuError::Thread`] when a thread cannot start (those started are
    /// ended).
    pub(crate) fn new(
        device: &ID3D12Device,
        textures: TextureFormats,
        roots: &Arc<RootSignatures>,
    ) -> Result<Self> {
        let count = builder_threads();
        let mut builder = Self {
            jobs: Vec::with_capacity(count),
            threads: Vec::with_capacity(count),
            next: AtomicUsize::new(0),
        };
        for at in 0..count {
            let (jobs, received) = sync_channel(BUILD_QUEUE / count);
            let device = device.clone();
            let roots = Arc::clone(roots);
            let thread = std::thread::Builder::new()
                .name(format!("vi-gpu pipelines {at}"))
                .spawn(move || build_loop(&device, &textures, &roots, &received))
                .map_err(|_| GpuError::Thread { what: "pipeline" })?;
            builder.jobs.push(jobs);
            builder.threads.push(thread);
        }
        Ok(builder)
    }

    /// Queues `build`; false when every queue is full (ask again later).
    pub(crate) fn queue(&self, build: &Arc<Build>) -> bool {
        let count = self.jobs.len();
        let first = self.next.fetch_add(1, Ordering::Relaxed);
        (0..count).any(|i| {
            let jobs = &self.jobs[(first + i) % count];
            match jobs.try_send(Arc::clone(build)) {
                Ok(()) => true,
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
            }
        })
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        // Closing the queues ends each thread after its current build.
        self.jobs.clear();
        for thread in self.threads.drain(..) {
            if thread.join().is_err() {
                tracing::error!("a pipeline thread panicked");
            }
        }
    }
}

/// The builder's thread: makes each queued pipeline until the queue
/// closes.
fn build_loop(
    device: &ID3D12Device,
    textures: &TextureFormats,
    roots: &RootSignatures,
    jobs: &Receiver<Arc<Build>>,
) {
    let mut rectangles = RectangleShaders::default();
    while let Ok(build) = jobs.recv() {
        let timed = crate::timing::PIPELINE_BUILD.start();
        let made = make(device, textures, roots, &build, &mut rectangles);
        drop(timed);
        match made {
            Ok(host) => {
                let _ = build.host.set(host);
                build.set_status(Status::Ready);
            }
            Err(why) => {
                tracing::debug!(shaders = ?build.hashes, %why, "no host pipeline");
                build.set_status(Status::Failed);
            }
        }
    }
}

/// Why a host pipeline was not made.
#[derive(Debug, thiserror::Error)]
pub(crate) enum NotMade {
    #[error("{0}")]
    Refused(Refusal),
    #[error("{0}")]
    Unbindable(&'static str),
    #[error("{0}")]
    Host(GpuError),
}

/// The translation of each of `build`'s shaders, made now if need be.
fn translate(build: &Build) -> core::result::Result<(), NotMade> {
    let translator = crate::xbox::translator();
    for shader in &build.shaders {
        let translated = shader.translate_with(translator);
        let program = translated
            .as_ref()
            .map_err(|r| NotMade::Refused(r.clone()))?;
        if let Some(why) = interface::check(&program.interface) {
            return Err(NotMade::Unbindable(why));
        }
        if interface::host_stage(program.interface.stage) != shader.stage() {
            return Err(NotMade::Unbindable("a translation of another stage"));
        }
    }
    Ok(())
}

/// The host pipeline of `build`, on a device whose textures can be
/// `textures`.
fn make(
    device: &ID3D12Device,
    textures: &TextureFormats,
    roots: &RootSignatures,
    build: &Build,
    rectangles: &mut RectangleShaders,
) -> core::result::Result<ID3D12PipelineState, NotMade> {
    translate(build)?;
    let root = roots.get(build.set);
    let program = |stage: Stage| -> Option<&Translated> {
        build
            .shaders
            .iter()
            .find(|s| s.stage() == stage)
            .and_then(|s| s.translated())
            .and_then(core::result::Result::ok)
    };
    match build.set {
        StageSet::Compute => {
            let program = program(Stage::Compute).ok_or(NotMade::Unbindable("no program"))?;
            compute_pipeline(device, root, program).map_err(NotMade::Host)
        }
        StageSet::Graphics | StageSet::Mesh => {
            let state = build
                .graphics
                .as_ref()
                .ok_or(NotMade::Unbindable("graphics state not kept"))?;
            pipeline_state::make(
                device, textures, root, build.set, state, &program, rectangles,
            )
        }
    }
}

/// A host compute pipeline of `program`, bound with `root`.
fn compute_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    program: &Translated,
) -> Result<ID3D12PipelineState> {
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: core::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: program.dxil.as_ptr().cast(),
            BytecodeLength: program.dxil.len(),
        },
        ..Default::default()
    };
    // SAFETY: a description whose pointers outlive the call.
    let made = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&raw const desc) };
    drop(core::mem::ManuallyDrop::into_inner(desc.pRootSignature));
    made.map_err(|e| GpuError::call("CreateComputePipelineState", &e))
}
