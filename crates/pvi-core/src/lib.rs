//! Shared plumbing for every Project VI crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`pgo`]: profile writes for builds trained on title runs.

pub mod config;
pub mod logging;
pub mod pgo;
pub mod policy;

pub use config::Config;
pub use pgo::write_pgo_profile;
pub use policy::{PolicyError, ensure_outside_repo};
