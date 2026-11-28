//! The D3D12 debug layer, for diagnosing a call D3D12 refuses or a device
//! removal: enabled before a device is made, its messages read back as
//! text. Diagnostics only; nothing on a hot path uses it.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_MESSAGE, D3D12_RLDO_DETAIL, D3D12_RLDO_IGNORE_INTERNAL, D3D12GetDebugInterface,
    ID3D12Debug, ID3D12DebugDevice, ID3D12Device, ID3D12InfoQueue,
};
use windows::core::Interface;

use crate::error::{MemoryError, Result};

/// The most messages [`messages`] returns.
pub const MAX_DEBUG_MESSAGES: u64 = 32;

/// The largest message read, in bytes; longer ones are skipped.
const MAX_MESSAGE_BYTES: usize = 4096;

/// Enables the debug layer for devices made after this.
pub(crate) fn enable() -> Result<()> {
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: fills `debug` with the debug interface, if installed.
    unsafe { D3D12GetDebugInterface(&raw mut debug) }
        .map_err(|e| MemoryError::gpu("D3D12GetDebugInterface", &e))?;
    let debug = debug.ok_or(MemoryError::Gpu {
        call: "D3D12GetDebugInterface",
        hresult: 0,
    })?;
    // SAFETY: enables the layer on a live debug interface.
    unsafe { debug.EnableDebugLayer() };
    Ok(())
}

/// Has the debug layer list the device's live objects (other than its
/// own) among its messages; nothing without the layer.
pub(crate) fn report_live_objects(device: &ID3D12Device) {
    let Ok(debug) = device.cast::<ID3D12DebugDevice>() else {
        return;
    };
    // SAFETY: asks a live debug device for its report.
    let reported =
        unsafe { debug.ReportLiveDeviceObjects(D3D12_RLDO_DETAIL | D3D12_RLDO_IGNORE_INTERNAL) };
    if let Err(e) = reported {
        tracing::warn!(error = %MemoryError::gpu("ReportLiveDeviceObjects", &e), "no live object report");
    }
}

/// The debug layer's stored messages on `device`, oldest first, at most
/// [`MAX_DEBUG_MESSAGES`]; none without the layer.
pub(crate) fn messages(device: &ID3D12Device) -> Vec<String> {
    let Ok(queue) = device.cast::<ID3D12InfoQueue>() else {
        return Vec::new();
    };
    // SAFETY: reads the count of a live info queue.
    let count = unsafe { queue.GetNumStoredMessages() }.min(MAX_DEBUG_MESSAGES);
    let mut out = Vec::new();
    // Holds one message; u64 elements give it `D3D12_MESSAGE`'s alignment.
    let mut storage = vec![0u64; MAX_MESSAGE_BYTES / 8];
    for index in 0..count {
        if let Some(text) = message(&queue, index, &mut storage) {
            out.push(text);
        }
    }
    out
}

/// Message `index` of `queue`, read into `storage`.
fn message(queue: &ID3D12InfoQueue, index: u64, storage: &mut [u64]) -> Option<String> {
    let mut len = 0usize;
    // SAFETY: asks for the message's length only.
    unsafe { queue.GetMessage(index, None, &raw mut len) }.ok()?;
    if len > storage.len() * 8 || len < size_of::<D3D12_MESSAGE>() {
        return None;
    }
    let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
    // SAFETY: `storage` holds `len` bytes, aligned for `D3D12_MESSAGE`.
    unsafe { queue.GetMessage(index, Some(message), &raw mut len) }.ok()?;
    // SAFETY: the call above wrote a message header at `message`.
    let header = unsafe { &*message };
    if header.pDescription.is_null() {
        return None;
    }
    // SAFETY: the description is a NUL-terminated string inside `storage`.
    let text = unsafe { core::ffi::CStr::from_ptr(header.pDescription.cast()) };
    Some(format!("[{}] {}", header.ID.0, text.to_string_lossy()))
}
