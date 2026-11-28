//! D3D12.X root signatures and pipeline states, and the worker that makes
//! host pipelines of them off the title's threads.
//!
//! **The console's contract.** `CreateRootSignature(nodes, blob, size,
//! iid, out)` makes a root signature of a serialized one.
//! `CreateGraphicsPipelineState` and `CreateComputePipelineState` take
//! PC's descriptions (the root signature, then the stages' bytecode: five
//! for graphics in the order vertex, pixel, domain, hull, geometry; one
//! for compute); `CreatePipelineState` (0x2b0) a stream of subobjects,
//! each a type and its data padded to 8 bytes, where the console numbers
//! amplification and mesh shaders 23 and 24; `CreateComputePipelineStateX`
//! (0x1f0) adds console extensions. The title's inlined code copies a
//! pipeline's 32-byte packet at 0x10. Grand Theft Auto VI makes some 60,000
//! pipelines in its first 20 seconds and draws with a few dozen (as the old
//! runtime found it, `crates/pvi-gpu/src/pipeline.rs`).
//!
//! **What we do.** A pipeline keeps its shaders (each container shared by
//! hash across pipelines, [`MAX_SHADERS`] at most) and nothing else is
//! done when it is made. Its first draw asks the device's builder for its
//! host pipeline ([`request`]) and is skipped; the builder's thread
//! translates the shaders with the installed translator
//! (`crate::shader`) and makes the host pipeline, and draws use it once it
//! is ready. A pipeline whose shaders the translator refuses is marked
//! failed and its draws are skipped from then on, counted. The packet stays
//! zero: lists keep every inline limit at zero, so the title never copies
//! it.
//!
//! **Unknown, and what is not done yet.** The console's subobject types
//! from 25 on are not sized: the rest of such a stream is ignored, logged.
//! Graphics host pipelines need the stream's state translated (blend,
//! rasterizer, depth, input layout, formats), which is not written yet:
//! a graphics pipeline whose shaders translate is marked failed with that
//! reason. Compute host pipelines are made from the translation alone.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12DeviceChild,
    ID3D12Object, ID3D12Pageable, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::core::{GUID, Interface};

use crate::breadcrumbs::ShaderHashes;
use crate::error::{GpuError, Result};
use crate::shader::{Refusal, ShaderCode, Stage, Translated, shader_hash};
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table, This, guard,
};

/// The most distinct shader containers kept at once.
pub(crate) const MAX_SHADERS: usize = 65_536;

/// The largest shader container or root signature taken.
pub(crate) const MAX_SHADER_BYTES: usize = 4 << 20;

/// The most pipelines waiting for the builder; a draw past it asks again
/// next time.
pub(crate) const BUILD_QUEUE: usize = 1_024;

const PIPELINE_IIDS: [GUID; 4] = [
    ID3D12PipelineState::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

const ROOT_IIDS: [GUID; 3] = [
    ID3D12RootSignature::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// A title shader container, shared by every pipeline with the same
/// bytes, and its translation once made.
#[derive(Debug)]
pub(crate) struct Shader {
    stage: Stage,
    hash: u64,
    bytes: Vec<u8>,
    translated: OnceLock<core::result::Result<Translated, Refusal>>,
}

/// The device's shader containers by hash.
#[derive(Debug, Default)]
pub(crate) struct Shaders(HashMap<u64, Weak<Shader>>);

impl Shaders {
    /// The shared container of `bytes` for `stage`.
    fn get(&mut self, stage: Stage, bytes: &[u8]) -> Arc<Shader> {
        let hash = shader_hash(bytes);
        if let Some(shader) = self.0.get(&hash).and_then(Weak::upgrade)
            && shader.stage == stage
            && shader.bytes == bytes
        {
            return shader;
        }
        let shader = Arc::new(Shader {
            stage,
            hash,
            bytes: bytes.to_vec(),
            translated: OnceLock::new(),
        });
        if self.0.len() >= MAX_SHADERS {
            self.0.retain(|_, s| s.strong_count() > 0);
        }
        if self.0.len() < MAX_SHADERS {
            self.0.insert(hash, Arc::downgrade(&shader));
        }
        shader
    }

    /// Containers alive.
    pub(crate) fn count(&self) -> usize {
        self.0.values().filter(|s| s.strong_count() > 0).count()
    }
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
    compute: bool,
    shaders: Vec<Arc<Shader>>,
    hashes: ShaderHashes,
    host: OnceLock<(ID3D12PipelineState, ID3D12RootSignature)>,
}

impl Build {
    fn status(&self) -> Status {
        match self.status.load(Ordering::Acquire) {
            1 => Status::Queued,
            2 => Status::Ready,
            3 => Status::Failed,
            _ => Status::Unrequested,
        }
    }

    fn set(&self, status: Status) {
        self.status.store(status as u8, Ordering::Release);
    }
}

/// The thread that makes host pipelines, and its queue.
#[derive(Debug)]
pub(crate) struct Builder {
    jobs: Option<SyncSender<Arc<Build>>>,
    thread: Option<JoinHandle<()>>,
}

impl Builder {
    /// The builder for host device `device`.
    ///
    /// # Errors
    /// [`GpuError::Thread`] when its thread cannot start.
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let (jobs, received) = sync_channel(BUILD_QUEUE);
        let device = device.clone();
        let thread = std::thread::Builder::new()
            .name("vi-gpu pipelines".into())
            .spawn(move || build_loop(&device, &received))
            .map_err(|_| GpuError::Thread { what: "pipeline" })?;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
        })
    }

    /// Queues `build`; false when the queue is full (ask again later).
    fn queue(&self, build: &Arc<Build>) -> bool {
        let Some(jobs) = &self.jobs else {
            return false;
        };
        match jobs.try_send(Arc::clone(build)) {
            Ok(()) => true,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
        }
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        // Closing the queue ends the thread after its current build.
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take()
            && thread.join().is_err()
        {
            tracing::error!("the pipeline thread panicked");
        }
    }
}

/// The builder's thread: makes each queued pipeline until the queue
/// closes.
fn build_loop(device: &ID3D12Device, jobs: &Receiver<Arc<Build>>) {
    while let Ok(build) = jobs.recv() {
        let made = make(device, &build);
        match made {
            Ok(host) => {
                let _ = build.host.set(host);
                build.set(Status::Ready);
            }
            Err(why) => {
                tracing::debug!(shaders = ?build.hashes, %why, "no host pipeline");
                build.set(Status::Failed);
            }
        }
    }
}

/// Why a host pipeline was not made.
#[derive(Debug, thiserror::Error)]
enum NotMade {
    #[error("{0}")]
    Refused(Refusal),
    #[error("graphics pipeline state is not translated yet")]
    Graphics,
    #[error("{0}")]
    Host(GpuError),
}

/// The host pipeline of `build`.
fn make(
    device: &ID3D12Device,
    build: &Build,
) -> core::result::Result<(ID3D12PipelineState, ID3D12RootSignature), NotMade> {
    let translator = crate::xbox::translator();
    let mut first: Option<&Translated> = None;
    for shader in &build.shaders {
        let translated = shader.translated.get_or_init(|| {
            translator.translate(&ShaderCode {
                stage: shader.stage,
                bytes: &shader.bytes,
                hash: shader.hash,
            })
        });
        match translated {
            Ok(t) => {
                first.get_or_insert(t);
            }
            Err(refusal) => return Err(NotMade::Refused(refusal.clone())),
        }
    }
    let (Some(program), true) = (first, build.compute) else {
        return Err(NotMade::Graphics);
    };
    compute_pipeline(device, program).map_err(NotMade::Host)
}

/// A host compute pipeline of `program`.
fn compute_pipeline(
    device: &ID3D12Device,
    program: &Translated,
) -> Result<(ID3D12PipelineState, ID3D12RootSignature)> {
    // SAFETY: makes a root signature from bytes the translator serialized;
    // the call checks them.
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, &program.root_signature) }
            .map_err(|e| GpuError::call("CreateRootSignature", &e))?;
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
    let pipeline = made.map_err(|e| GpuError::call("CreateComputePipelineState", &e))?;
    Ok((pipeline, root))
}

/// A pipeline's body: the packet at 0x10, then ours.
#[repr(C)]
pub(crate) struct PipelineBody {
    packet: [u32; 8],
    build: Arc<Build>,
    device: DeviceRef,
}

const _: () = assert!(core::mem::offset_of!(Object<PipelineBody>, body) == 0x10);

/// A root signature's body: the serialized form, kept for the translator.
#[repr(C)]
pub(crate) struct RootBody {
    blob: Vec<u8>,
    device: DeviceRef,
}

/// What a draw with the pipeline at `this` runs: its host pipeline, root
/// signature and shader hashes, or `None` (the draw is skipped) while it
/// is not ready, asking the builder for it the first time.
///
/// # Safety
/// `this` is null or a live pipeline of ours.
pub(crate) unsafe fn request(
    this: This,
) -> core::result::Result<(ID3D12PipelineState, ID3D12RootSignature, ShaderHashes), Status> {
    if this.is_null() {
        return Err(Status::Failed);
    }
    // SAFETY: promised by the caller.
    let body = &unsafe { Object::<PipelineBody>::get(this) }.body;
    let build = &body.build;
    match build.status() {
        Status::Ready => build
            .host
            .get()
            .map(|(p, r)| (p.clone(), r.clone(), build.hashes))
            .ok_or(Status::Failed),
        Status::Unrequested => {
            if body.device.gpu().builder().queue(build) {
                build.set(Status::Queued);
            }
            Err(Status::Queued)
        }
        other => Err(other),
    }
}

/// The shader hashes of the pipeline at `this`, for breadcrumbs.
///
/// # Safety
/// As [`request`].
pub(crate) unsafe fn hashes(this: This) -> ShaderHashes {
    if this.is_null() {
        return ShaderHashes::default();
    }
    // SAFETY: promised by the caller.
    unsafe { Object::<PipelineBody>::get(this) }
        .body
        .build
        .hashes
}

/// Bytecode as descriptions hold it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

impl Bytecode {
    /// The bytes it names, if any (at most [`MAX_SHADER_BYTES`]).
    fn bytes<'a>(self) -> Option<&'a [u8]> {
        if self.code.is_null() || self.size == 0 || self.size > MAX_SHADER_BYTES {
            return None;
        }
        // SAFETY: the title passes `size` bytes of shader code.
        Some(unsafe { core::slice::from_raw_parts(self.code, self.size) })
    }
}

/// The start of a graphics description: the root signature and five
/// stages.
#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    stages: [Bytecode; 5],
}

/// A compute description: the root signature and its stage.
#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A stream description: its size and bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

const GRAPHICS_STAGES: [Stage; 5] = [
    Stage::Vertex,
    Stage::Pixel,
    Stage::Domain,
    Stage::Hull,
    Stage::Geometry,
];

/// Hands out a pipeline of `stages` on `device`.
fn hand_out(
    device: This,
    stages: &[(Stage, &[u8])],
    compute: bool,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    if device.is_null() {
        return E_INVALIDARG;
    }
    if !object::is(iid, &PIPELINE_IIDS) {
        return object::answer(Kind::Pipeline, iid, None, out);
    }
    if out.is_null() {
        return S_FALSE;
    }
    let device = DeviceRef::new(device);
    let shaders: Vec<Arc<Shader>> = {
        let mut known = device.gpu().shaders();
        stages
            .iter()
            .map(|&(stage, bytes)| known.get(stage, bytes))
            .collect()
    };
    let hash = |at: usize| shaders.get(at).map_or(0, |s| s.hash);
    let build = Arc::new(Build {
        status: AtomicU8::new(Status::Unrequested as u8),
        compute,
        hashes: ShaderHashes([hash(0), hash(1)]),
        shaders,
        host: OnceLock::new(),
    });
    let body = PipelineBody {
        packet: [0; 8],
        build,
        device,
    };
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(Object::hand_out(&PIPELINE_FUNCTIONS, body)) };
    S_OK
}

/// `CreateGraphicsPipelineState(desc, iid, out)`.
pub(crate) extern "system" fn create_graphics(
    device: This,
    desc: *const GraphicsHead,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let mut stages: [(Stage, &[u8]); 5] = [(Stage::Vertex, &[]); 5];
        let mut n = 0;
        for (stage, code) in GRAPHICS_STAGES.iter().zip(desc.stages) {
            if let Some(bytes) = code.bytes() {
                stages[n] = (*stage, bytes);
                n += 1;
            }
        }
        hand_out(device, &stages[..n], false, iid, out)
    })
}

/// `CreateComputePipelineState(desc, iid, out)`.
pub(crate) extern "system" fn create_compute(
    device: This,
    desc: *const ComputeHead,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        let Some(bytes) = desc.stage.bytes() else {
            return E_INVALIDARG;
        };
        hand_out(device, &[(Stage::Compute, bytes)], true, iid, out)
    })
}

/// `CreateComputePipelineStateX(desc, extension count, extensions, iid,
/// out)`: the console extensions tune the console's shader and are not
/// used.
pub(crate) extern "system" fn create_compute_x(
    device: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    create_compute(device, desc, iid, out)
}

/// A subobject type's size (type included) and its stage if it is a
/// shader; `None` for a type not sized.
fn subobject(kind: u32) -> Option<(usize, Option<Stage>)> {
    let stage = |s| Some((24, Some(s)));
    match kind {
        1 => stage(Stage::Vertex),
        2 => stage(Stage::Pixel),
        3 => stage(Stage::Domain),
        4 => stage(Stage::Hull),
        5 => stage(Stage::Geometry),
        6 => stage(Stage::Compute),
        23 => stage(Stage::Amplification),
        24 => stage(Stage::Mesh),
        0 | 17 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// The shader stages of stream `stream`, at most eight.
fn stream_stages(stream: &[u8]) -> ([(Stage, &[u8]); 8], usize) {
    let mut stages: [(Stage, &[u8]); 8] = [(Stage::Vertex, &[]); 8];
    let mut n = 0;
    let mut at = 0;
    while at + 8 <= stream.len() && n < stages.len() {
        let mut word = [0u8; 4];
        word.copy_from_slice(&stream[at..at + 4]);
        let kind = u32::from_le_bytes(word);
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at + size > stream.len() {
            break;
        }
        if let Some(stage) = stage {
            let word = |from: usize| {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(&stream[from..from + 8]);
                u64::from_le_bytes(bytes)
            };
            // A shader subobject has its bytecode (pointer, size) at +8.
            let code = Bytecode {
                code: core::ptr::with_exposed_provenance(
                    usize::try_from(word(at + 8)).unwrap_or(0),
                ),
                size: usize::try_from(word(at + 16)).unwrap_or(0),
            };
            if let Some(bytes) = code.bytes() {
                stages[n] = (stage, bytes);
                n += 1;
            }
        }
        at += size;
    }
    (stages, n)
}

/// `CreatePipelineState(desc, iid, out)`: a stream.
pub(crate) extern "system" fn create_stream(
    device: This,
    desc: *const StreamDesc,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        if desc.stream.is_null() || desc.size > MAX_SHADER_BYTES {
            return E_INVALIDARG;
        }
        // SAFETY: the title passes a whole stream.
        let stream = unsafe { core::slice::from_raw_parts(desc.stream, desc.size) };
        let (stages, n) = stream_stages(stream);
        let compute = stages[..n].iter().any(|(s, _)| *s == Stage::Compute);
        hand_out(device, &stages[..n], compute, iid, out)
    })
}

/// `CreateRootSignature(nodes, blob, size, iid, out)`.
pub(crate) extern "system" fn create_root_signature(
    device: This,
    _nodes: u32,
    blob: *const u8,
    size: usize,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        if device.is_null() || blob.is_null() || size == 0 || size > MAX_SHADER_BYTES {
            return E_INVALIDARG;
        }
        if !object::is(iid, &ROOT_IIDS) {
            return object::answer(Kind::RootSignature, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        // SAFETY: the title passes `size` bytes.
        let blob = unsafe { core::slice::from_raw_parts(blob, size) }.to_vec();
        let body = RootBody {
            blob,
            device: DeviceRef::new(device),
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(Object::hand_out(&ROOT_FUNCTIONS, body)) };
        S_OK
    })
}

extern "system" fn pipeline_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
        object::answer(Kind::Pipeline, iid, found, out)
    })
}

extern "system" fn pipeline_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live pipelines.
        let body = &unsafe { Object::<PipelineBody>::get(this) }.body;
        answer_device(&body.device, iid, out)
    })
}

extern "system" fn root_query(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &ROOT_IIDS).then_some(this);
        object::answer(Kind::RootSignature, iid, found, out)
    })
}

extern "system" fn root_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live root signatures.
        let body = &unsafe { Object::<RootBody>::get(this) }.body;
        answer_device(&body.device, iid, out)
    })
}

/// `IUnknown` 0-2, `ID3D12Object` 3-6, `ID3D12DeviceChild` 7.
static PIPELINE_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::Pipeline as usize }>();
    f[0] = pipeline_query as *const ();
    f[2] = object::release::<PipelineBody> as *const ();
    f[7] = pipeline_device as *const (); // 0x38
    Table(f)
};

/// `IUnknown` 0-2, `ID3D12Object` 3-6, `ID3D12DeviceChild` 7.
static ROOT_FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::RootSignature as usize }>();
    f[0] = root_query as *const ();
    f[2] = object::release::<RootBody> as *const ();
    f[7] = root_device as *const (); // 0x38
    Table(f)
};

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
