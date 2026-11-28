//! Config, paths, the asset-policy guard and logging with rate-limited
//! warnings: what every other crate of Project VI `next` builds on.
//!
//! * [`config`]: where the user's files live (`pvi.toml` and the `PVI_*`
//!   environment variables).
//! * [`policy`]: rule #1 at run time; derived data is never written inside
//!   the repository.
//! * [`log`]: the `tracing` setup and warnings logged at most once per
//!   interval, with a count.
//! * [`timing`]: spans, call tables and frame lengths for the frame
//!   breakdown `PVI_FRAME_TIMING` turns on.

#![forbid(unsafe_code)]

pub mod config;
pub mod log;
pub mod policy;
pub mod timing;

pub use config::{Config, ConfigError, ConfigSource};
pub use log::{Clock, LogError, MonotonicClock, RateLimited};
pub use policy::{PolicyError, ROOT_MARKER, ensure_outside_repo, find_repo_root};
