//! Submission without waiting: pooled command lists with breadcrumbs,
//! and a queue whose submissions return at once.
//!
//! - [`pool`]: command lists and allocators, with a ceiling, each with its
//!   breadcrumb words and marker log.
//! - [`queue`]: the queue, its fence, and the completion thread that
//!   follows the fence and reports a device removal.
//! - [`reclaim`]: when what lists may read is free to use again.
//! - `gpu_clock`: the lists' timestamps, while timing is on.

mod gpu_clock;
pub mod pool;
pub mod queue;
pub mod reclaim;

pub use pool::{CommandPool, MAX_COMMAND_LISTS, PoolCounts, Recording};
pub use queue::{
    COMPLETION_POLL_MS, DeviceLostReport, HANG_WARN_MS, MAX_IN_FLIGHT, MAX_LISTS_PER_SUBMIT, Queue,
    Ticket,
};
pub use reclaim::{Holders, Lists, Stamp};
