//! The states one list puts the host buffers of title buffers in, for
//! the commands D3D12 checks buffer states for: copies, query resolves
//! and indirect executions.
//!
//! **What D3D12 asks.** A buffer is in the common state when a list
//! starts, and its first use in the list promotes it, with no barrier, to
//! the state that use needs; it decays to common when the list has run.
//! A buffer promoted to a write state (a copy's destination), or to a read
//! state another use cannot share, stays there for the rest of the list
//! unless a barrier moves it: `ExecuteIndirect` reading the arguments a
//! copy just wrote finds them in `COPY_DEST`, which the debug layer
//! refuses, and nothing orders the copy before the read.
//!
//! **What we do.** Each list keeps the buffers such a command used since
//! its last draw or dispatch ([`BufferStates`]): the first use is the
//! promotion (no barrier), a later use in another state a transition from
//! the state held. Before each draw, dispatch or indirect execution,
//! every buffer held is moved back to common and forgotten
//! ([`BufferStates::settle`]), so the work after a copy waits for it and
//! the buffer is promoted again by its next use; the list's submission
//! does the same, so every list leaves its buffers common for the lists
//! of other queues. Buffers that programs
//! read and write through views or the page table are not held: they stay
//! common and are promoted on use, as before.
//!
//! At most [`MAX_LIST_BUFFER_STATES`] buffers are held; one past them is
//! moved to the state it needs from common and straight back after the
//! command, which costs two barriers but is never wrong.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATES, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::core::Interface;

use crate::xbox::textures::{record, resource_transition};

/// The most buffers one list holds in a state other than common between
/// two draws.
pub(crate) const MAX_LIST_BUFFER_STATES: usize = 32;

/// A buffer a list holds, and the state it is in.
#[derive(Debug)]
struct Held {
    resource: ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
}

/// The buffers one list moved out of common since its last draw or
/// dispatch.
#[derive(Debug, Default)]
pub(crate) struct BufferStates {
    held: [Option<Held>; MAX_LIST_BUFFER_STATES],
    /// Buffers used while every entry was taken (each moved and moved
    /// back around its one command).
    overflowed: u64,
}

/// What a use of a buffer needs recorded after its command, if anything:
/// a buffer not held goes back to common at once.
#[must_use]
#[derive(Debug)]
pub(crate) struct AfterUse(Option<(ID3D12Resource, D3D12_RESOURCE_STATES)>);

impl AfterUse {
    /// Nothing to record after the command.
    pub(crate) const fn none() -> Self {
        Self(None)
    }

    /// Records what the use needs after its command on `list`.
    pub(crate) fn record(self, list: &ID3D12GraphicsCommandList) {
        if let Some((resource, state)) = self.0 {
            record(
                list,
                resource_transition(&resource, state, D3D12_RESOURCE_STATE_COMMON),
            );
        }
    }
}

impl BufferStates {
    /// Puts `resource` in `state` on `list` for the command about to be
    /// recorded: nothing the first time since the last draw (D3D12
    /// promotes it), a transition from the state held after. Past
    /// [`MAX_LIST_BUFFER_STATES`] it is moved from common, and the
    /// returned value moves it back after the command.
    pub(crate) fn require(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        resource: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
    ) -> AfterUse {
        debug_assert!(
            state != D3D12_RESOURCE_STATE_COMMON,
            "a use names its state"
        );
        let raw = resource.as_raw();
        if let Some(held) = self
            .held
            .iter_mut()
            .flatten()
            .find(|h| h.resource.as_raw() == raw)
        {
            if held.state != state {
                record(list, resource_transition(resource, held.state, state));
                held.state = state;
            }
            return AfterUse(None);
        }
        if let Some(free) = self.held.iter_mut().find(|h| h.is_none()) {
            *free = Some(Held {
                resource: resource.clone(),
                state,
            });
            return AfterUse(None);
        }
        self.overflowed += 1;
        record(
            list,
            resource_transition(resource, D3D12_RESOURCE_STATE_COMMON, state),
        );
        AfterUse(Some((resource.clone(), state)))
    }

    /// Notes that the command just recorded on `list` promoted
    /// `resource` to `state` (it was common): held from now on, or, past
    /// [`MAX_LIST_BUFFER_STATES`], moved back to common at once. A buffer
    /// already held keeps its entry, in `state`, which the promotion added
    /// to its read states.
    pub(crate) fn promoted(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        resource: &ID3D12Resource,
        state: D3D12_RESOURCE_STATES,
    ) {
        let raw = resource.as_raw();
        if let Some(held) = self
            .held
            .iter_mut()
            .flatten()
            .find(|h| h.resource.as_raw() == raw)
        {
            held.state = state;
            return;
        }
        if let Some(free) = self.held.iter_mut().find(|h| h.is_none()) {
            *free = Some(Held {
                resource: resource.clone(),
                state,
            });
            return;
        }
        self.overflowed += 1;
        record(
            list,
            resource_transition(resource, state, D3D12_RESOURCE_STATE_COMMON),
        );
    }

    /// Moves every buffer held back to common on `list` and forgets them:
    /// a draw or dispatch is about to be recorded.
    pub(crate) fn settle(&mut self, list: &ID3D12GraphicsCommandList) {
        for slot in &mut self.held {
            if let Some(held) = slot.take() {
                record(
                    list,
                    resource_transition(&held.resource, held.state, D3D12_RESOURCE_STATE_COMMON),
                );
            }
        }
    }

    /// Forgets every buffer: a new recording starts with all in common.
    pub(crate) fn clear(&mut self) {
        self.held = Default::default();
    }

    /// How many buffers are held.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.held.iter().flatten().count()
    }

    /// Buffers used while every entry was taken.
    #[cfg(test)]
    pub(crate) fn overflowed(&self) -> u64 {
        self.overflowed
    }
}

#[cfg(test)]
#[path = "buffer_states_tests.rs"]
mod tests;
