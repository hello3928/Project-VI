//! The audio exports the title imports from `acphal.dll`, `xapu.dll` and
//! `chad.dll`: each reads the title's arguments and calls the process's
//! [`crate::audio::AudioHw`].

use std::ffi::c_void;
use std::sync::Arc;

use crate::audio::acp::{self, Acp};
use crate::audio::dsp::{Command, StreamDesc};
use crate::audio::heap::HeapError;
use crate::audio::shape::{KINDS, ShapeError};
use crate::audio::xapu::{ApuResult, CommandId, ConnectInput, ConnectOutput};
use crate::boundary::guard;
use crate::com::{
    C_FALSE, CBool, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, HRESULT, S_OK, c_bool, hresult,
    read_in, write_out,
};
use crate::runtime::runtime;

/// The heap was sized already.
const HEAP_ALREADY_CREATED: HRESULT = hresult(0x8ACA_0001);

fn heap_error(error: HeapError) -> HRESULT {
    match error {
        HeapError::Invalid => E_INVALIDARG,
        HeapError::AlreadyCreated => HEAP_ALREADY_CREATED,
        HeapError::Full => E_OUTOFMEMORY,
    }
}

/// `ApuCreateHeap(cached, non_cached)`.
pub(crate) extern "system" fn apu_create_heap(cached: u32, non_cached: u32) -> HRESULT {
    guard("ApuCreateHeap", E_FAIL, || {
        match runtime().audio().heap.create(cached, non_cached) {
            Ok(()) => S_OK,
            Err(error) => heap_error(error),
        }
    })
}

/// `ApuAlloc(out, apu, size, align, flags)`.
///
/// # Safety
///
/// `out` and `apu` are null or writable.
pub(crate) unsafe extern "system" fn apu_alloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HRESULT {
    guard("ApuAlloc", E_FAIL, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        match runtime().audio().heap.alloc(size, align) {
            Ok((host, address)) => {
                // SAFETY: the export's contract.
                unsafe { write_out(out, host as *mut c_void) };
                // SAFETY: the export's contract.
                unsafe { write_out(apu, address) };
                S_OK
            }
            Err(error) => heap_error(error),
        }
    })
}

/// `ApuFree(block)`.
pub(crate) extern "system" fn apu_free(block: *mut c_void) -> HRESULT {
    guard("ApuFree", E_FAIL, || {
        if runtime().audio().heap.free(block as usize) {
            S_OK
        } else {
            E_INVALIDARG
        }
    })
}

/// `ApuMapApuAddress(apu)`.
pub(crate) extern "system" fn apu_map_apu_address(apu: u32) -> *mut c_void {
    guard("ApuMapApuAddress", std::ptr::null_mut(), || {
        let host = runtime().audio().heap.host_of(apu);
        host.map_or(std::ptr::null_mut(), |host| host as *mut c_void)
    })
}

/// `ApuMapVirtualAddress(address)`.
pub(crate) extern "system" fn apu_map_virtual_address(address: *const c_void) -> u32 {
    guard("ApuMapVirtualAddress", 0, || {
        runtime().audio().heap.apu_of(address as usize).unwrap_or(0)
    })
}

/// `ApuIsVirtualAddressValid(address, align)`.
pub(crate) extern "system" fn apu_is_virtual_address_valid(
    address: *const c_void,
    align: u32,
) -> CBool {
    guard("ApuIsVirtualAddressValid", C_FALSE, || {
        let apu = runtime().audio().heap.apu_of(address as usize);
        c_bool(apu.is_some_and(|apu| align == 0 || apu.is_multiple_of(align)))
    })
}

/// `AcpHalCreate(out)`.
///
/// # Safety
///
/// `out` is null or writable.
pub(crate) unsafe extern "system" fn acp_hal_create(out: *mut *mut Acp) -> HRESULT {
    guard("AcpHalCreate", E_FAIL, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let object = acp::create(Arc::clone(runtime().audio()));
        // SAFETY: the export's contract.
        unsafe { write_out(out, object) };
        S_OK
    })
}

/// What `AcpHalAllocateShapeContexts` reads and fills.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShapeRequest {
    counts: [u32; KINDS],
    arrays: [u64; KINDS],
    apu: [u32; KINDS],
}

const _: () = assert!(size_of::<ShapeRequest>() == 0x60);

/// `AcpHalAllocateShapeContexts(request)`.
///
/// # Safety
///
/// `request` is null or readable and writable.
pub(crate) unsafe extern "system" fn acp_hal_allocate_shape_contexts(
    request: *mut ShapeRequest,
) -> HRESULT {
    guard("AcpHalAllocateShapeContexts", E_FAIL, || {
        // SAFETY: the export's contract.
        let Some(mut asked) = (unsafe { read_in(request) }) else {
            return E_INVALIDARG;
        };
        let audio = runtime().audio();
        match audio
            .shape
            .allocate(&audio.heap, asked.counts, audio.xma_factory)
        {
            Ok(arrays) => {
                asked.arrays = arrays.host.map(|host| host as u64);
                asked.apu = arrays.apu;
                // SAFETY: the export's contract.
                unsafe { write_out(request, asked) };
                S_OK
            }
            Err(ShapeError::Full) => E_OUTOFMEMORY,
            Err(ShapeError::Invalid) => E_INVALIDARG,
            Err(ShapeError::State) => E_FAIL,
        }
    })
}

/// `AcpHalReleaseShapeContexts()`.
pub(crate) extern "system" fn acp_hal_release_shape_contexts() -> HRESULT {
    guard("AcpHalReleaseShapeContexts", E_FAIL, || {
        match runtime().audio().shape.release() {
            Ok(()) => S_OK,
            Err(_) => E_FAIL,
        }
    })
}

/// `XApuConnect(input, output, handle)`.
///
/// # Safety
///
/// `input` is null or readable; `output` and `handle` null or writable.
pub(crate) unsafe extern "system" fn xapu_connect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut usize,
) -> HRESULT {
    guard("XApuConnect", E_FAIL, || {
        // SAFETY: the export's contract.
        let Some(input) = (unsafe { read_in(input) }) else {
            return E_INVALIDARG;
        };
        if output.is_null() || handle.is_null() {
            return E_INVALIDARG;
        }
        match runtime().audio().xapu.connect(&input) {
            Ok((connection, connected)) => {
                // SAFETY: the export's contract.
                unsafe { write_out(output, connected) };
                // SAFETY: the export's contract.
                unsafe { write_out(handle, connection) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

/// `XApuDisconnect(handle)`.
pub(crate) extern "system" fn xapu_disconnect(handle: usize) -> HRESULT {
    guard("XApuDisconnect", E_FAIL, || {
        runtime().audio().xapu.disconnect(handle)
    })
}

/// `XApuEnqueueCommand(handle, command, total)`.
///
/// # Safety
///
/// `command` is null or readable as the command its kind names, with its
/// buffers valid for their lengths; `total` is null or writable.
pub(crate) unsafe extern "system" fn xapu_enqueue_command(
    handle: usize,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    guard("XApuEnqueueCommand", E_FAIL, || {
        if command.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: the export's contract.
        match unsafe { runtime().audio().xapu.enqueue(handle, command) } {
            Ok(commands) => {
                // SAFETY: the export's contract.
                unsafe { write_out(total, commands) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

/// `XApuDequeueResult(handle, out)`.
///
/// # Safety
///
/// `out` is null or writable.
pub(crate) unsafe extern "system" fn xapu_dequeue_result(
    handle: usize,
    out: *mut ApuResult,
) -> HRESULT {
    guard("XApuDequeueResult", E_FAIL, || {
        if out.is_null() {
            return E_INVALIDARG;
        }
        match runtime().audio().xapu.dequeue(handle) {
            Ok(result) => {
                // SAFETY: the export's contract.
                unsafe { write_out(out, result) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

/// `XApuGetResultCount(handle, total)`: results waiting.
///
/// # Safety
///
/// `total` is null or writable.
pub(crate) unsafe extern "system" fn xapu_get_result_count(handle: usize, total: *mut u32) -> u32 {
    guard("XApuGetResultCount", 0, || {
        let (waiting, taken) = runtime().audio().xapu.result_count(handle);
        // SAFETY: the export's contract.
        unsafe { write_out(total, taken) };
        waiting
    })
}

/// `XDspConnectWithMaximumStreamLimit(base, length, ir_seconds,
/// max_streams, max_channels, out)`.
///
/// # Safety
///
/// `out` is null or writable.
pub(crate) unsafe extern "system" fn xdsp_connect_with_maximum_stream_limit(
    base: *mut c_void,
    length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut usize,
) -> HRESULT {
    guard("XDspConnectWithMaximumStreamLimit", E_FAIL, || {
        let dsp = &runtime().audio().dsp;
        if out.is_null() {
            return E_POINTER;
        }
        match dsp.connect(base as usize, length, ir_seconds, max_streams, max_channels) {
            Ok(connection) => {
                // SAFETY: the export's contract.
                unsafe { write_out(out, connection) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

/// `XDspDisconnect(dsp)`.
pub(crate) extern "system" fn xdsp_disconnect(dsp: usize) -> HRESULT {
    guard("XDspDisconnect", E_FAIL, || {
        runtime().audio().dsp.disconnect(dsp)
    })
}

/// `XDspActivate(dsp, desc, status, stream)`.
///
/// # Safety
///
/// `desc` is null or readable; `status` and `stream` null or writable.
pub(crate) unsafe extern "system" fn xdsp_activate(
    dsp: usize,
    desc: *const StreamDesc,
    status: *mut usize,
    stream: *mut usize,
) -> HRESULT {
    guard("XDspActivate", E_FAIL, || {
        if status.is_null() || stream.is_null() {
            return E_POINTER;
        }
        // SAFETY: the export's contract.
        let Some(desc) = (unsafe { read_in(desc) }) else {
            return E_INVALIDARG;
        };
        match runtime().audio().dsp.activate(dsp, &desc) {
            Ok((handle, block)) => {
                // SAFETY: the export's contract.
                unsafe { write_out(status, block) };
                // SAFETY: the export's contract.
                unsafe { write_out(stream, handle) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

/// `XDspDeactivate(stream)`.
pub(crate) extern "system" fn xdsp_deactivate(stream: usize) -> HRESULT {
    guard("XDspDeactivate", E_FAIL, || {
        runtime().audio().dsp.deactivate(stream)
    })
}

/// `XDspSubmitCommand(stream, command, ticket)`.
///
/// # Safety
///
/// `command` is null or readable, its output null or writable for one
/// block of the stream; `ticket` null or writable.
pub(crate) unsafe extern "system" fn xdsp_submit_command(
    stream: usize,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    guard("XDspSubmitCommand", E_FAIL, || {
        // SAFETY: the export's contract.
        let Some(command) = (unsafe { read_in(command) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: the export's contract.
        match unsafe { runtime().audio().dsp.submit(stream, &command) } {
            Ok(number) => {
                // SAFETY: the export's contract.
                unsafe { write_out(ticket, number) };
                S_OK
            }
            Err(error) => error,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_exports_map_and_free_through_the_process_heap() {
        let (mut block, mut apu) = (std::ptr::null_mut(), 0);
        // SAFETY: locals.
        let made = unsafe { apu_alloc(&raw mut block, &raw mut apu, 0x100, 128, 1) };
        assert_eq!(made, S_OK);
        assert_eq!(apu_map_virtual_address(block.wrapping_byte_add(8)), apu + 8);
        assert_eq!(apu_map_apu_address(apu + 4), block.wrapping_byte_add(4));
        assert_eq!(apu_is_virtual_address_valid(block, 128), 1);
        assert_eq!(apu_free(block), S_OK);
        assert_eq!(apu_free(block), E_INVALIDARG);
        assert_eq!(apu_map_virtual_address(block), 0);
        // SAFETY: null is refused before any write.
        let refused = unsafe { apu_alloc(std::ptr::null_mut(), &raw mut apu, 16, 16, 0) };
        assert_eq!(refused, E_INVALIDARG);
    }

    #[test]
    fn dsp_exports_check_their_pointers() {
        // SAFETY: null out-parameters are refused before any write.
        let refused = unsafe {
            xdsp_connect_with_maximum_stream_limit(
                std::ptr::null_mut(),
                0x10_0000,
                1,
                1,
                1,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(refused, E_POINTER);
        let mut handle = 0;
        let refused =
            // SAFETY: null arguments are refused.
            unsafe { xdsp_activate(0, std::ptr::null(), std::ptr::null_mut(), &raw mut handle) };
        assert_eq!(refused, E_POINTER);
        assert_eq!(xdsp_deactivate(0), E_INVALIDARG);
    }

    #[test]
    fn decoder_exports_round_trip_a_connection() {
        let input = ConnectInput {
            process: 1,
            streams: 1,
            commands_per_stream: 1,
            memory: 0x1000,
            frames_per_output: 0,
            options: 0,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = 0;
        // SAFETY: locals.
        let connected = unsafe { xapu_connect(&raw const input, &raw mut output, &raw mut handle) };
        assert_eq!(connected, S_OK);
        assert!(!output.memory.is_null());
        let mut total = 7;
        // SAFETY: a local.
        assert_eq!(unsafe { xapu_get_result_count(handle, &raw mut total) }, 0);
        assert_eq!(total, 0);
        assert_eq!(xapu_disconnect(handle), S_OK);
    }
}
