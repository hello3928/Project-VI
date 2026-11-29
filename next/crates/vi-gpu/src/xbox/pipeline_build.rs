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
//!
//! Mesh pipelines are made as pipeline state streams
//! (`crate::xbox::pipeline_mesh`), on a device that runs mesh shaders; on
//! one that does not they fail before anything is translated. What
//! becomes of them is counted ([`MeshTally`]): made, and refused by
//! reason, logged with the device's counter line when it changed.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12Device2,
    ID3D12PipelineState, ID3D12RootSignature,
};
use windows::core::Interface as _;

use crate::binding::{Components, Interface, RootSignatures, StageSet, interface};
use crate::breadcrumbs::ShaderHashes;
use crate::device::{Caps, TextureFormats};
use crate::error::{GpuError, Result};
use crate::shader::{Link, Refusal, ShaderTranslator, Stage, Translated};
use crate::xbox::native_census::reason_class;
use crate::xbox::pipeline::Shader;
use crate::xbox::pipeline_mesh::{self, NO_MESH_SHADERS};
use crate::xbox::pipeline_state::{self, GraphicsState};
use crate::xbox::rectangles::RectangleShaders;

/// The most pipelines waiting for the builder, over all its threads; a
/// draw past it asks again next time.
pub(crate) const BUILD_QUEUE: usize = 1_024;

/// The most builder threads.
pub(crate) const MAX_BUILDER_THREADS: usize = 8;

/// The most distinct reasons [`MeshTally`] keeps; a refusal for another
/// reason past them counts as [`OTHER_REASONS`].
pub(crate) const MAX_MESH_REASONS: usize = 32;

/// The reason a refusal past [`MAX_MESH_REASONS`] counts under.
const OTHER_REASONS: &str = "other reasons";

/// What became of the mesh pipelines the builder took: how many were made
/// and, by reason (numbers dropped, so reasons group), how many were not.
#[derive(Debug, Default)]
pub(crate) struct MeshTally {
    made: AtomicU32,
    refused: AtomicU32,
    /// Builds counted when the line was last logged.
    logged: AtomicU32,
    /// At most [`MAX_MESH_REASONS`] reasons and their counts.
    reasons: Mutex<Vec<(String, u32)>>,
}

impl MeshTally {
    /// Counts a mesh pipeline made.
    fn made(&self) {
        self.made.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts a mesh pipeline not made, for `why`.
    fn refused(&self, why: &NotMade) {
        self.refused.fetch_add(1, Ordering::Relaxed);
        let class = reason_class(&why.to_string());
        let mut reasons = self.reasons.lock().unwrap_or_else(PoisonError::into_inner);
        let key = if reasons.iter().any(|(r, _)| *r == class) || reasons.len() < MAX_MESH_REASONS {
            class
        } else {
            OTHER_REASONS.to_owned()
        };
        match reasons.iter_mut().find(|(r, _)| *r == key) {
            Some((_, n)) => *n += 1,
            None => reasons.push((key, 1)),
        }
    }

    /// Mesh pipelines made and refused so far.
    pub(crate) fn counts(&self) -> (u32, u32) {
        (
            self.made.load(Ordering::Relaxed),
            self.refused.load(Ordering::Relaxed),
        )
    }

    /// The reasons counted so far, most frequent first.
    pub(crate) fn reasons(&self) -> Vec<(String, u32)> {
        let mut reasons = self
            .reasons
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        reasons.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        reasons
    }

    /// Logs the counts and reasons when they changed since the last line.
    pub(crate) fn log_line(&self) {
        let (made, refused) = self.counts();
        if made + refused == self.logged.swap(made + refused, Ordering::Relaxed) {
            return;
        }
        let reasons = self.reasons();
        let listed: Vec<String> = reasons.iter().map(|(r, n)| format!("{n} {r}")).collect();
        tracing::info!(
            made,
            refused,
            reasons = %listed.join("; "),
            "mesh pipelines made and refused"
        );
    }
}

/// What a builder thread makes pipelines on.
struct Host {
    device: ID3D12Device,
    /// The device's mesh pipeline interface, where it runs mesh shaders.
    mesh: Option<ID3D12Device2>,
    textures: TextureFormats,
}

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
    /// The programs it runs in place of its `shaders`, where their
    /// parameters are packed ([`pack`]).
    packed: OnceLock<Vec<Arc<Shader>>>,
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
            packed: OnceLock::new(),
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

    /// Asks for its host pipeline, once: claims it (unrequested to
    /// queued) and hands it to `queue`, which gives it to the builder, or
    /// says the builder is full (false: it is unrequested again, to be
    /// asked for later). True when this call queued it; false too when it
    /// was asked for already.
    ///
    /// It is claimed before it is queued: a builder thread may make or
    /// refuse it before `queue` returns (the requesting thread descheduled
    /// meanwhile), and the status that thread sets must not be overwritten
    /// with "queued", which nothing would ever change again. Two threads
    /// asking at once queue it once.
    pub(crate) fn ask(self: &Arc<Self>, queue: impl FnOnce(&Arc<Self>) -> bool) -> bool {
        let unrequested = Status::Unrequested as u8;
        let claimed = self
            .status
            .compare_exchange(
                unrequested,
                Status::Queued as u8,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok();
        if !claimed {
            return false;
        }
        if queue(self) {
            return true;
        }
        // No builder thread has it: the claim is given back.
        self.set_status(Status::Unrequested);
        false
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

    /// The programs it runs: its shaders, or their packed layouts.
    pub(crate) fn running(&self) -> &[Arc<Shader>] {
        self.packed.get().unwrap_or(&self.shaders)
    }

    /// The interfaces of its translated programs, once ready.
    pub(crate) fn interfaces(&self) -> impl Iterator<Item = &Interface> {
        self.programs().map(|(_, interface)| interface)
    }

    /// Its translated programs, once ready, with their interfaces.
    pub(crate) fn programs(&self) -> impl Iterator<Item = (&Shader, &Interface)> {
        self.running().iter().filter_map(|s| {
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
    /// What became of mesh pipelines.
    mesh: Arc<MeshTally>,
}

impl Builder {
    /// The builder for host device `device`, which can do what `caps`
    /// says, binding with `roots`, with [`builder_threads`] threads.
    ///
    /// # Errors
    /// [`GpuError::Thread`] when a thread cannot start (those started are
    /// ended).
    pub(crate) fn new(
        device: &ID3D12Device,
        caps: Caps,
        roots: &Arc<RootSignatures>,
    ) -> Result<Self> {
        let count = builder_threads();
        let mut builder = Self {
            jobs: Vec::with_capacity(count),
            threads: Vec::with_capacity(count),
            next: AtomicUsize::new(0),
            mesh: Arc::default(),
        };
        let mesh = caps
            .mesh_shaders
            .then(|| device.cast::<ID3D12Device2>().ok())
            .flatten();
        for at in 0..count {
            let (jobs, received) = sync_channel(BUILD_QUEUE / count);
            let host = Host {
                device: device.clone(),
                mesh: mesh.clone(),
                textures: caps.textures,
            };
            let roots = Arc::clone(roots);
            let tally = Arc::clone(&builder.mesh);
            let thread = std::thread::Builder::new()
                .name(format!("vi-gpu pipelines {at}"))
                .spawn(move || build_loop(&host, &roots, &tally, &received))
                .map_err(|_| GpuError::Thread { what: "pipeline" })?;
            builder.jobs.push(jobs);
            builder.threads.push(thread);
        }
        Ok(builder)
    }

    /// What became of mesh pipelines so far.
    pub(crate) fn mesh_tally(&self) -> &MeshTally {
        &self.mesh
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
fn build_loop(host: &Host, roots: &RootSignatures, tally: &MeshTally, jobs: &Receiver<Arc<Build>>) {
    let mut rectangles = RectangleShaders::default();
    while let Ok(build) = jobs.recv() {
        let timed = crate::timing::PIPELINE_BUILD.start();
        let made = make(host, roots, &build, &mut rectangles);
        drop(timed);
        let mesh = build.set == StageSet::Mesh;
        match made {
            Ok(made) => {
                if mesh {
                    tally.made();
                    tracing::debug!(shaders = ?build.hashes, "mesh pipeline made");
                }
                let _ = build.host.set(made);
                build.set_status(Status::Ready);
            }
            Err(why) => {
                if mesh {
                    tally.refused(&why);
                }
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

/// Lays out the parameters of mesh pipeline `build` packed where its mesh
/// program's outputs are over the host's limit by rows: its pixel program
/// then declares the components it reads, and its mesh program outputs
/// those and no others.
fn pack(build: &Build, translator: &dyn ShaderTranslator) -> core::result::Result<(), NotMade> {
    let of = |stage: Stage| build.shaders.iter().find(|s| s.stage() == stage);
    let Some(mesh) = of(Stage::Mesh) else {
        return Ok(());
    };
    if *mesh.translate_with(translator) != Err(Refusal::MeshOutputs) {
        return Ok(());
    }
    let pixel = of(Stage::Pixel).map(|s| s.variant(Link::Packed));
    let reads = match pixel.as_ref().map(|p| p.translate_with(translator)) {
        Some(Ok(program)) => program
            .interface
            .packed
            .ok_or(NotMade::Unbindable("a pixel program of no packed layout"))?,
        Some(Err(refusal)) => return Err(NotMade::Refused(refusal.clone())),
        None => Components::default(),
    };
    let mesh = mesh.variant(Link::Reads(reads));
    let packed = build.shaders.iter().map(|s| match s.stage() {
        Stage::Mesh => Arc::clone(&mesh),
        Stage::Pixel => Arc::clone(pixel.as_ref().unwrap_or(s)),
        _ => Arc::clone(s),
    });
    let _ = build.packed.set(packed.collect());
    Ok(())
}

/// The translation of each program `build` runs, made now if need be.
fn translate(build: &Build) -> core::result::Result<(), NotMade> {
    let translator = crate::xbox::translator();
    pack(build, translator)?;
    for shader in build.running() {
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

/// The host pipeline of `build`, on `host`.
fn make(
    host: &Host,
    roots: &RootSignatures,
    build: &Build,
    rectangles: &mut RectangleShaders,
) -> core::result::Result<ID3D12PipelineState, NotMade> {
    let mesh_device = match build.set {
        StageSet::Mesh => Some(
            host.mesh
                .as_ref()
                .ok_or(NotMade::Unbindable(NO_MESH_SHADERS))?,
        ),
        StageSet::Compute | StageSet::Graphics => None,
    };
    translate(build)?;
    let root = roots.get(build.set);
    let program = |stage: Stage| -> Option<&Translated> {
        build
            .running()
            .iter()
            .find(|s| s.stage() == stage)
            .and_then(|s| s.translated())
            .and_then(core::result::Result::ok)
    };
    if build.set == StageSet::Compute {
        let program = program(Stage::Compute).ok_or(NotMade::Unbindable("no program"))?;
        return compute_pipeline(&host.device, root, program).map_err(NotMade::Host);
    }
    let state = build
        .graphics
        .as_ref()
        .ok_or(NotMade::Unbindable("graphics state not kept"))?;
    match mesh_device {
        Some(device) => pipeline_mesh::make(device, &host.textures, root, state, &program),
        None => pipeline_state::make(
            &host.device,
            &host.textures,
            root,
            state,
            &program,
            rectangles,
        ),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn unsupported(what: &str) -> NotMade {
        NotMade::Refused(Refusal::Unsupported(what.to_owned()))
    }

    /// The interleaving a loaded CPU makes: a builder thread takes the
    /// build and refuses it before the thread that queued it runs again.
    /// Its status stays the builder's; it was left "queued" for good when
    /// the status was set after queueing.
    #[test]
    fn a_build_finished_before_its_asker_runs_again_keeps_its_status() {
        let build = Arc::new(Build::new(Vec::new(), None));
        let queued = build.ask(|taken| {
            assert_eq!(taken.status(), Status::Queued, "claimed first");
            taken.set_status(Status::Failed);
            true
        });
        assert!(queued);
        assert_eq!(build.status(), Status::Failed);
        assert!(!build.ask(|_| unreachable!("asked for once")));
        assert_eq!(build.status(), Status::Failed);
    }

    #[test]
    fn a_build_the_full_builder_refuses_is_asked_for_again_and_once_at_a_time() {
        let build = Arc::new(Build::new(Vec::new(), None));
        assert!(!build.ask(|_| false), "full");
        assert_eq!(build.status(), Status::Unrequested, "given back");
        let queued = build.ask(|taken| {
            assert!(!taken.ask(|_| unreachable!("claimed")), "a second asker");
            true
        });
        assert!(queued);
        assert_eq!(build.status(), Status::Queued);
    }

    #[test]
    fn mesh_refusals_group_by_reason_up_to_the_ceiling() {
        let tally = MeshTally::default();
        tally.made();
        tally.refused(&NotMade::Unbindable(NO_MESH_SHADERS));
        tally.refused(&NotMade::Unbindable(NO_MESH_SHADERS));
        tally.refused(&unsupported("outputs of 40000 bytes"));
        tally.refused(&unsupported("outputs of 50000 bytes"));
        assert_eq!(tally.counts(), (1, 4));
        let reasons = tally.reasons();
        assert_eq!(reasons.len(), 2, "numbers dropped, so the two group");
        assert_eq!(reasons[0].1, 2);
        for n in 0..MAX_MESH_REASONS {
            tally.refused(&unsupported(&format!("reason {}", "x".repeat(n))));
        }
        let reasons = tally.reasons();
        assert_eq!(
            reasons.len(),
            MAX_MESH_REASONS + 1,
            "the ceiling and the rest"
        );
        assert!(reasons.iter().any(|(r, n)| r == OTHER_REASONS && *n == 2));
        let ceiling = u32::try_from(MAX_MESH_REASONS).unwrap();
        assert_eq!(tally.counts().1, 4 + ceiling);
    }
}
