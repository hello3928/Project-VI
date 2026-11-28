//! The D3D12 debug layer and GPU-based validation, asked for from the
//! environment, and the message callback that routes what they say into
//! our log.
//!
//! [`ENV_D3D12_DEBUG`] set to `1` turns the debug layer on before the
//! device is made; [`ENV_D3D12_GBV`] set to `1` turns on GPU-based
//! validation as well (it needs the layer, so it implies it). Both are
//! process-wide and apply to every device made after them: D3D12 removes a
//! device that exists when the layer is turned on, so they are set before
//! the first device and never turned off.
//!
//! Each device made with the layer gets a [`MessageSink`]: an
//! `ID3D12InfoQueue1` callback that logs every message under the target
//! `vi_gpu::d3d12` (corruption and errors at `error`, warnings at `warn`,
//! the rest at `debug`), rate-limited per message id (the first of an id
//! with its text, then at most once a second with the count), and counts
//! them ([`DebugCounts`]). It needs the Windows "Graphics Tools" feature
//! (`d3d12SDKLayers.dll`); without it the device is made without the layer
//! and a warning says so.
//!
//! What this module does not do: break into a debugger, or filter
//! messages; every message is logged or counted.

use core::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use vi_core::RateLimited;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_MESSAGE_CALLBACK_FLAG_NONE, D3D12_MESSAGE_CATEGORY, D3D12_MESSAGE_ID,
    D3D12_MESSAGE_SEVERITY, D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR,
    D3D12_MESSAGE_SEVERITY_WARNING, D3D12GetDebugInterface, ID3D12Debug, ID3D12Debug3,
    ID3D12Device, ID3D12InfoQueue, ID3D12InfoQueue1,
};
use windows::core::{Interface, PCSTR};

/// The environment variable that turns the D3D12 debug layer on (`1`).
pub const ENV_D3D12_DEBUG: &str = "PVI_D3D12_DEBUG";

/// The environment variable that turns GPU-based validation on (`1`),
/// with the debug layer.
pub const ENV_D3D12_GBV: &str = "PVI_D3D12_GBV";

/// The most message ids rate-limited apart; the ones past it share one
/// limit.
pub const MAX_MESSAGE_IDS: usize = 256;

/// The longest run of taken table entries a message id is looked for in.
const MAX_PROBE: usize = 16;

/// A table entry no id holds (D3D12 message ids are non-negative).
const NO_ID: i32 = -1;

/// What the debug layer is asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugOptions {
    /// The debug layer.
    pub layer: bool,
    /// GPU-based validation (implies the layer).
    pub gpu_validation: bool,
}

impl DebugOptions {
    /// What [`ENV_D3D12_DEBUG`] and [`ENV_D3D12_GBV`] ask for.
    #[must_use]
    pub fn from_env() -> Self {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| is_on(&v));
        Self::new(on(ENV_D3D12_DEBUG), on(ENV_D3D12_GBV))
    }

    /// The options for these settings: validation implies the layer.
    #[must_use]
    pub const fn new(layer: bool, gpu_validation: bool) -> Self {
        Self {
            layer: layer || gpu_validation,
            gpu_validation,
        }
    }

    /// Whether anything is asked for.
    #[must_use]
    pub const fn any(self) -> bool {
        self.layer
    }
}

/// Whether an environment value turns an option on: `1`, `true`, `on` or
/// `yes`.
fn is_on(value: &str) -> bool {
    let value = value.trim();
    ["1", "true", "on", "yes"]
        .iter()
        .any(|on| value.eq_ignore_ascii_case(on))
}

/// Turns on what `options` asks for, for devices made from now on;
/// returns what was turned on (nothing where the layer is not installed).
pub(crate) fn enable(options: DebugOptions) -> DebugOptions {
    if !options.any() {
        return DebugOptions::default();
    }
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: fills `debug` with the debug interface, if the layer is
    // installed.
    let found = unsafe { D3D12GetDebugInterface(&raw mut debug) };
    let Some(debug) = debug.filter(|_| found.is_ok()) else {
        tracing::warn!(
            "the D3D12 debug layer is not installed (Windows feature \"Graphics Tools\"); \
             the device is made without it"
        );
        return DebugOptions::default();
    };
    // SAFETY: turns the layer on through a live debug interface.
    unsafe { debug.EnableDebugLayer() };
    let gpu_validation = options.gpu_validation && enable_gpu_validation(&debug);
    tracing::info!(gpu_validation, "D3D12 debug layer on");
    DebugOptions::new(true, gpu_validation)
}

/// Turns GPU-based validation on; false where the layer has no
/// `ID3D12Debug3`.
fn enable_gpu_validation(debug: &ID3D12Debug) -> bool {
    let Ok(debug3) = debug.cast::<ID3D12Debug3>() else {
        tracing::warn!("this D3D12 debug layer has no GPU-based validation");
        return false;
    };
    // SAFETY: sets a process-wide option on a live debug interface.
    unsafe { debug3.SetEnableGPUBasedValidation(true) };
    true
}

/// The debug layer's messages so far, by severity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DebugCounts {
    /// Corruption and error messages.
    pub errors: u64,
    /// Warnings.
    pub warnings: u64,
    /// Information and other messages.
    pub other: u64,
}

/// One message id's rate limit.
#[derive(Debug)]
struct IdLimit {
    id: AtomicI32,
    limit: RateLimited,
}

impl IdLimit {
    const fn new() -> Self {
        Self {
            id: AtomicI32::new(NO_ID),
            limit: RateLimited::new("D3D12 debug layer"),
        }
    }
}

/// What the callback counts and limits with; the callback's context.
#[derive(Debug)]
struct Messages {
    ids: [IdLimit; MAX_MESSAGE_IDS],
    /// The limit shared by ids past the table.
    overflow: RateLimited,
    errors: AtomicU64,
    warnings: AtomicU64,
    other: AtomicU64,
}

impl Messages {
    fn new() -> Self {
        Self {
            ids: [const { IdLimit::new() }; MAX_MESSAGE_IDS],
            overflow: RateLimited::new("D3D12 debug layer"),
            errors: AtomicU64::new(0),
            warnings: AtomicU64::new(0),
            other: AtomicU64::new(0),
        }
    }

    /// The rate limit of message `id`, claiming a table entry for a new
    /// one; the shared limit when the probe finds no room.
    fn limit(&self, id: i32) -> &RateLimited {
        let start = usize::try_from(id.unsigned_abs()).unwrap_or(0) % MAX_MESSAGE_IDS;
        for step in 0..MAX_PROBE {
            let entry = &self.ids[(start + step) % MAX_MESSAGE_IDS];
            match entry
                .id
                .compare_exchange(NO_ID, id, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return &entry.limit,
                Err(held) if held == id => return &entry.limit,
                Err(_) => {}
            }
        }
        &self.overflow
    }

    /// Counts one message of `severity`.
    fn count(&self, severity: D3D12_MESSAGE_SEVERITY) {
        let counter = match severity {
            D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR => &self.errors,
            D3D12_MESSAGE_SEVERITY_WARNING => &self.warnings,
            _ => &self.other,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn counts(&self) -> DebugCounts {
        DebugCounts {
            errors: self.errors.load(Ordering::Relaxed),
            warnings: self.warnings.load(Ordering::Relaxed),
            other: self.other.load(Ordering::Relaxed),
        }
    }

    /// Counts and, when its id's line is due, logs one message.
    fn on_message(
        &self,
        category: D3D12_MESSAGE_CATEGORY,
        severity: D3D12_MESSAGE_SEVERITY,
        id: D3D12_MESSAGE_ID,
        text: &str,
    ) {
        self.count(severity);
        let limit = self.limit(id.0);
        let Some(count) = limit.tick() else {
            return;
        };
        let (category, id) = (category.0, id.0);
        match severity {
            D3D12_MESSAGE_SEVERITY_CORRUPTION | D3D12_MESSAGE_SEVERITY_ERROR => {
                tracing::error!(target: "vi_gpu::d3d12", id, category, count, "{text}");
                // The callback runs on the thread of the call at fault: the
                // first error of an id says where it came from.
                if limit.total() == 1 {
                    let at = std::backtrace::Backtrace::force_capture();
                    tracing::error!(target: "vi_gpu::d3d12", id, "called from:\n{at}");
                }
            }
            D3D12_MESSAGE_SEVERITY_WARNING => {
                tracing::warn!(target: "vi_gpu::d3d12", id, category, count, "{text}");
            }
            _ => tracing::debug!(target: "vi_gpu::d3d12", id, category, count, "{text}"),
        }
    }
}

/// The debug layer's callback on one device: unregistered when dropped.
#[derive(Debug)]
pub(crate) struct MessageSink {
    queue: ID3D12InfoQueue1,
    cookie: u32,
    /// The callback's context; it lives until the callback is gone.
    messages: Box<Messages>,
}

impl MessageSink {
    /// The callback on `device`, or `None` when the device was made
    /// without the layer, or (logged) when the layer is older than Windows
    /// 11 and has no `ID3D12InfoQueue1`.
    pub(crate) fn register(device: &ID3D12Device) -> Option<Self> {
        device.cast::<ID3D12InfoQueue>().ok()?;
        let Ok(queue) = device.cast::<ID3D12InfoQueue1>() else {
            tracing::warn!("the D3D12 debug layer has no message callback; messages go unlogged");
            return None;
        };
        let messages = Box::new(Messages::new());
        let context: *const Messages = &raw const *messages;
        let mut cookie = 0u32;
        // SAFETY: registers `on_message` with a context that lives in the
        // box this sink owns, until `Drop` unregisters the callback.
        let registered = unsafe {
            queue.RegisterMessageCallback(
                Some(on_message),
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                context.cast_mut().cast(),
                &raw mut cookie,
            )
        };
        if let Err(error) = registered {
            tracing::warn!(%error, "the D3D12 debug layer refused the message callback");
            return None;
        }
        Some(Self {
            queue,
            cookie,
            messages,
        })
    }

    /// The messages counted so far.
    pub(crate) fn counts(&self) -> DebugCounts {
        self.messages.counts()
    }
}

impl Drop for MessageSink {
    fn drop(&mut self) {
        // SAFETY: unregisters our own callback by its cookie; after it the
        // context box may go.
        if let Err(error) = unsafe { self.queue.UnregisterMessageCallback(self.cookie) } {
            tracing::warn!(%error, "the D3D12 message callback could not be unregistered");
        }
    }
}

/// The callback D3D12 calls for each message, on the thread of the call
/// that caused it.
unsafe extern "system" fn on_message(
    category: D3D12_MESSAGE_CATEGORY,
    severity: D3D12_MESSAGE_SEVERITY,
    id: D3D12_MESSAGE_ID,
    description: PCSTR,
    context: *mut c_void,
) {
    // SAFETY: the context is the `Messages` box of a registered sink,
    // which outlives the registration.
    let Some(messages) = (unsafe { context.cast::<Messages>().as_ref() }) else {
        return;
    };
    let text = if description.is_null() {
        std::borrow::Cow::Borrowed("")
    } else {
        // SAFETY: D3D12 passes a NUL-terminated description valid for the
        // call.
        unsafe { CStr::from_ptr(description.0.cast()) }.to_string_lossy()
    };
    messages.on_message(category, severity, id, &text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_implies_the_layer() {
        assert_eq!(
            DebugOptions::new(false, true),
            DebugOptions {
                layer: true,
                gpu_validation: true
            }
        );
        assert!(!DebugOptions::new(false, false).any());
    }

    #[test]
    fn only_on_values_turn_an_option_on() {
        for value in ["1", "true", " ON ", "yes"] {
            assert!(is_on(value), "{value}");
        }
        for value in ["", "0", "off", "no", "2"] {
            assert!(!is_on(value), "{value}");
        }
    }

    #[test]
    fn messages_are_counted_by_severity_and_limited_by_id() {
        let messages = Messages::new();
        let error = D3D12_MESSAGE_SEVERITY_ERROR;
        let category = D3D12_MESSAGE_CATEGORY(0);
        messages.on_message(category, error, D3D12_MESSAGE_ID(7), "first");
        messages.on_message(category, error, D3D12_MESSAGE_ID(7), "again");
        messages.on_message(
            category,
            D3D12_MESSAGE_SEVERITY_WARNING,
            D3D12_MESSAGE_ID(8),
            "other",
        );
        assert_eq!(
            messages.counts(),
            DebugCounts {
                errors: 2,
                warnings: 1,
                other: 0
            }
        );
        // The second message of id 7 waits for the next line.
        assert_eq!(messages.limit(7).pending(), 1);
        assert_eq!(messages.limit(8).pending(), 0);
    }

    #[test]
    fn ids_past_the_table_share_one_limit() {
        let messages = Messages::new();
        let ids = i32::try_from(MAX_MESSAGE_IDS).unwrap();
        // Every entry taken: a new id finds no room.
        for id in 0..ids {
            let _limit = messages.limit(id);
        }
        assert!(core::ptr::eq(
            messages.limit(ids),
            &raw const messages.overflow
        ));
        assert!(!core::ptr::eq(
            messages.limit(3),
            &raw const messages.overflow
        ));
    }
}
