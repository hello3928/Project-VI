//! Command signatures and `ExecuteIndirect`: draws and dispatches whose
//! arguments the GPU reads from a title buffer.
//!
//! **The console's contract.** `CreateCommandSignature(desc, root, iid,
//! out)` at device slot 0x148, the description `{stride, count,
//! arguments, nodes}` with 16-byte arguments (type, then up to three
//! words); `ExecuteIndirect(signature, max, arguments, offset, count,
//! count_offset)` at list slot 0x1e8 in the newer layout. Grand Theft Auto
//! VI's signatures have one argument each: a draw (0, 16-byte records),
//! an indexed draw (1, 20), a dispatch (2, 12), a mesh dispatch (10) or
//! the console's single-pass dispatch (105, run as a dispatch) (as the old
//! runtime found them, `crates/pvi-gpu/src/signature.rs` and `list.rs`).
//!
//! **What we do.** A signature of one draw, indexed draw, dispatch or
//! mesh dispatch argument becomes a host command signature of that
//! argument and the title's stride, made with the signature; an execution
//! binds the list's pipeline as a direct draw or dispatch does
//! (`crate::xbox::bind`) and runs it over the arguments' and count's host
//! homes. The draw or dispatch first moves the buffers copies left in
//! other states back to common (`crate::xbox::buffer_states`), so
//! arguments a copy just wrote are read once it is done, and the
//! execution promotes them to the indirect argument state, which the list
//! notes for the commands after it. The host constants a draw passes
//! (first vertex and instance) are 0 for an indirect one.
//!
//! A mesh dispatch's group counts are the GPU's to read, and the title's
//! are written by programs that may not run yet, so they may hold any
//! count: before each execution of mesh dispatches, a program of ours
//! zeroes every record the execution may read whose groups the host does
//! not take (`crate::xbox::indirect_mesh`), which makes the host skip that
//! dispatch. Without the program (no DXC) the executions are skipped.
//!
//! **Not done yet.** Signatures that change root arguments, or of more
//! than one argument, are refused when made (logged with the first
//! argument's type), and their executions are skipped.

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_SIGNATURE_DESC, D3D12_INDIRECT_ARGUMENT_DESC, D3D12_INDIRECT_ARGUMENT_TYPE,
    D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
    D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    ID3D12CommandSignature, ID3D12DeviceChild, ID3D12Object, ID3D12Pageable, ID3D12Resource,
    ID3D12RootSignature,
};
use windows::core::{GUID, Interface};

use crate::breadcrumbs::CommandKind;
use crate::submit::Lists;
use crate::xbox::bind::DrawValues;
use crate::xbox::device::{DeviceRef, answer_device};
use crate::xbox::list_commands;
use crate::xbox::object::{
    self, E_INVALIDARG, E_UNEXPECTED, Hresult, Kind, Object, S_FALSE, S_OK, Table, This, guard,
};
use crate::xbox::present_trace::Outcome;
use crate::xbox::resource;

/// Every interface a command signature answers to.
const SIGNATURE_IIDS: [GUID; 4] = [
    ID3D12CommandSignature::IID,
    ID3D12Pageable::IID,
    ID3D12DeviceChild::IID,
    ID3D12Object::IID,
];

/// A command signature description as the title passes it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SignatureDesc {
    stride: u32,
    count: u32,
    arguments: *const [u32; 4],
    nodes: u32,
}

/// A command signature's body.
pub(crate) struct SignatureBody {
    host: Option<ID3D12CommandSignature>,
    kind: CommandKind,
    /// The bytes between records.
    stride: u32,
    device: DeviceRef,
}

/// The title's type of `desc`'s first argument, if it has one.
fn first_argument(desc: &SignatureDesc) -> Option<u32> {
    if desc.count == 0 || desc.arguments.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` (at least one) arguments.
    Some(unsafe { desc.arguments.read_unaligned() }[0])
}

/// The host argument type and command kind of the title's argument type.
fn argument(kind: u32) -> Option<(D3D12_INDIRECT_ARGUMENT_TYPE, CommandKind)> {
    match kind {
        0 => Some((D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, CommandKind::Draw)),
        1 => Some((
            D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
            CommandKind::DrawIndexed,
        )),
        2 | 105 => Some((D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, CommandKind::Dispatch)),
        10 => Some((
            D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            CommandKind::Mesh,
        )),
        _ => None,
    }
}

/// The host signature of `desc`, if it has one argument the host runs.
fn host_signature(
    device: &DeviceRef,
    desc: &SignatureDesc,
) -> Option<(ID3D12CommandSignature, CommandKind)> {
    if desc.count != 1 {
        return None;
    }
    let kind = first_argument(desc)?;
    let (host_kind, command) = argument(kind)?;
    let arguments = [D3D12_INDIRECT_ARGUMENT_DESC {
        Type: host_kind,
        ..Default::default()
    }];
    let host = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: desc.stride,
        NumArgumentDescs: 1,
        pArgumentDescs: arguments.as_ptr(),
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: a signature that changes no root argument needs no root
    // signature; the description outlives the call.
    let result = unsafe {
        device.host().device().CreateCommandSignature(
            &raw const host,
            None::<&ID3D12RootSignature>,
            &raw mut made,
        )
    };
    if let Err(e) = result {
        tracing::debug!(error = %e, stride = desc.stride, kind, "no host command signature");
        return None;
    }
    made.map(|m| (m, command))
}

/// `CreateCommandSignature(desc, root, iid, out)`.
pub(crate) extern "system" fn create(
    device: This,
    desc: *const SignatureDesc,
    _root: This,
    iid: *const GUID,
    out: *mut This,
) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes a description or null.
        let Some(desc) = (unsafe { desc.as_ref() }) else {
            return E_INVALIDARG;
        };
        if device.is_null() {
            return E_INVALIDARG;
        }
        if !object::is(iid, &SIGNATURE_IIDS) {
            return object::answer(Kind::CommandSignature, iid, None, out);
        }
        if out.is_null() {
            return S_FALSE;
        }
        let device = DeviceRef::new(device);
        let made = host_signature(&device, desc);
        if made.is_none() {
            tracing::warn!(
                ?desc,
                first = ?first_argument(desc),
                "a command signature the host does not run; its executions are skipped"
            );
        }
        let (host, kind) = made.map_or((None, CommandKind::Indirect), |(h, k)| (Some(h), k));
        let stride = desc.stride;
        let body = SignatureBody {
            host,
            kind,
            stride,
            device,
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(Object::hand_out(&FUNCTIONS, body)) };
        S_OK
    })
}

/// Where an execution reads from a title buffer: the host resource, the
/// offset there, and the bytes of the title buffer from that offset on.
type Read = (ID3D12Resource, u64, u64);

/// The host home of title buffer `this` at `offset`, for a recording on
/// `lists` to read.
fn buffer_at(this: This, offset: u64, lists: Lists) -> Option<Read> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our live resources.
    let r = unsafe { resource::resource(this) };
    let home = r.device().gpu().use_buffer(r.key(), lists)?;
    let left = home.bytes().checked_sub(offset).filter(|&n| n > 0)?;
    Some((home.resource().clone(), home.offset() + offset, left))
}

/// Records the check of the group counts of the at most `max` mesh
/// dispatches an execution with signature `body` reads at `args`, on
/// list `this` (`crate::xbox::indirect_mesh`); false when the check
/// cannot be made (the execution is skipped).
/// Indirect mesh executions whose counts were checked, logged every ten
/// seconds.
static MESH_EXECUTIONS: RateLimited = RateLimited::with_interval_ms(
    "indirect mesh dispatch executions, their group counts checked",
    10_000,
);

fn check_mesh_counts(this: This, body: &SignatureBody, max: u32, args: &Read) -> bool {
    let gpu = body.device.gpu();
    let Some(counts) = gpu.mesh_counts() else {
        return false;
    };
    let (resource, at, left) = args;
    let records = crate::xbox::indirect_mesh::records(max, body.stride, *left);
    // SAFETY: a plain query of a live buffer.
    let address = unsafe { resource.GetGPUVirtualAddress() } + at;
    crate::xbox::list::with_recording(this, |recording, draw| {
        let list = recording.list();
        let after = draw
            .buffers
            .require(list, resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        counts.record(list, address, records, body.stride);
        if let Some(count) = MESH_EXECUTIONS.tick() {
            let total = MESH_EXECUTIONS.total();
            tracing::info!(count, total, records, "{}", MESH_EXECUTIONS.message());
        }
        after.record(list);
        if draw.bound_set == Some(crate::binding::StageSet::Compute) {
            draw.bound_set = None;
        }
    })
    .is_some()
}

/// `ExecuteIndirect(signature, max, arguments, offset, count,
/// count_offset)`.
extern "system" fn execute(
    list: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    guard((), || {
        if signature.is_null() {
            return;
        }
        // SAFETY: the title passes one of our live signatures.
        let body = &unsafe { Object::<SignatureBody>::get(signature) }.body;
        let lists = crate::xbox::list::recording_lists(list);
        let Some(host) = body.host.clone() else {
            list_commands::skipped_for(list, body.kind, Outcome::NoSignature);
            return;
        };
        let Some(read) = buffer_at(arguments, offset, lists) else {
            list_commands::skipped_for(list, body.kind, Outcome::NoArguments);
            return;
        };
        if body.kind == CommandKind::Mesh && !check_mesh_counts(list, body, max, &read) {
            list_commands::skipped_for(list, body.kind, Outcome::NoSignature);
            return;
        }
        let (args, at, _) = read;
        let counted = buffer_at(count, count_offset, lists);
        let read = [Some(&args), counted.as_ref().map(|(r, ..)| r)];
        let ran = list_commands::run(list, body.kind, DrawValues::default(), |l| {
            // SAFETY: an indirect execution over live host buffers, inside
            // them, with the list's pipeline bound.
            unsafe {
                l.ExecuteIndirect(
                    &host,
                    max,
                    &args,
                    at,
                    counted.as_ref().map(|(r, ..)| r),
                    counted.as_ref().map_or(0, |(_, o, _)| *o),
                );
            }
        });
        if ran {
            crate::xbox::list::with_recording(list, |recording, draw| {
                for resource in read.into_iter().flatten() {
                    draw.buffers.promoted(
                        recording.list(),
                        resource,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    );
                }
            });
        }
    });
}

extern "system" fn query_interface(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        let found = object::is(iid, &SIGNATURE_IIDS).then_some(this);
        object::answer(Kind::CommandSignature, iid, found, out)
    })
}

extern "system" fn get_device(this: This, iid: *const GUID, out: *mut This) -> Hresult {
    guard(E_UNEXPECTED, || {
        // SAFETY: the title passes one of our live signatures.
        let body = &unsafe { Object::<SignatureBody>::get(this) }.body;
        answer_device(&body.device, iid, out)
    })
}

/// `IUnknown` 0-2, `ID3D12Object` 3-6, `ID3D12DeviceChild` 7.
static FUNCTIONS: Table = {
    let mut f = object::missing_table::<{ Kind::CommandSignature as usize }>();
    f[0] = query_interface as *const ();
    f[2] = object::release::<SignatureBody> as *const ();
    f[7] = get_device as *const (); // 0x38
    Table(f)
};

/// Fills a list's `table` with `ExecuteIndirect` (newer layout).
pub(crate) const fn fill(table: &mut [*const (); object::TABLE_SLOTS]) {
    table[61] = execute as *const (); // 0x1e8 (0x1d8 + 2 slots)
}
