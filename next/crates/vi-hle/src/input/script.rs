//! Scripted input: a virtual pad that presses what a file says, when it
//! says, for unattended runs.
//!
//! With [`ENV_INPUT_SCRIPT`] naming a file, the hub's source is a
//! [`ScriptedInput`]: `XInput` slot 0 is a pad of ours, connected from the
//! first poll, whose state at each poll is what the script holds then.
//! The other slots, the keyboard and rumble are the host's. Nothing is
//! sent to the desktop or to another process: the pad exists only in the
//! readings the title asks for.
//!
//! **The format.** One step per line: `<seconds> <control> [<hold ms>]`.
//! `seconds` (a decimal, at most [`MAX_START_S`]) counts from the moment
//! the hub is made, which is the title's first `GameInputCreate`; the hold
//! is [`DEFAULT_HOLD_MS`] when left out, at most [`MAX_HOLD_MS`]. Controls
//! ([`Control::parse`], any case): the buttons `A B X Y MENU VIEW UP DOWN
//! LEFT RIGHT LB RB L3 R3`, the triggers `LT RT` (pulled fully), and the
//! sticks pushed fully one way, `LUP LDOWN LLEFT LRIGHT RUP RDOWN RLEFT
//! RRIGHT`. Steps may overlap; the pad holds all of them. `#` starts a
//! comment, and blank lines are skipped. A script holds at most
//! [`MAX_STEPS`] steps and [`MAX_SCRIPT_BYTES`] bytes.
//!
//! **Rule #1.** A script says how to get through the title's screens, so
//! it lives outside the repository like any derived data: a path inside a
//! checkout is refused (`vi_core::ensure_outside_repo`).
//!
//! **What happens on a bad script.** An unreadable or malformed file, or
//! one inside the repository, is logged as an error naming the line, and
//! the hub runs on the host's devices alone.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::input::{InputSource, KeyList, PadState, buttons};

/// Names the input script; unset or empty, there is none.
pub const ENV_INPUT_SCRIPT: &str = "PVI_INPUT_SCRIPT";
/// The most steps a script holds.
pub const MAX_STEPS: usize = 4_096;
/// The largest script read; a larger one is refused unread.
pub const MAX_SCRIPT_BYTES: u64 = 1 << 20;
/// The latest a step may start, in seconds.
pub const MAX_START_S: f64 = 86_400.0;
/// The hold of a step that names none, in milliseconds.
pub const DEFAULT_HOLD_MS: u64 = 150;
/// The longest hold, in milliseconds.
pub const MAX_HOLD_MS: u64 = 600_000;
/// The pad the script drives.
pub const SCRIPTED_SLOT: usize = 0;

/// Why a script was not taken.
#[derive(Debug, thiserror::Error)]
pub enum ScriptError {
    /// The file could not be read.
    #[error("cannot read the input script {path}: {source}")]
    Read {
        /// The script's path.
        path: PathBuf,
        /// The error from the file system.
        source: std::io::Error,
    },
    /// The file is larger than [`MAX_SCRIPT_BYTES`].
    #[error("the input script {path} is larger than {MAX_SCRIPT_BYTES} bytes")]
    TooLarge {
        /// The script's path.
        path: PathBuf,
    },
    /// The file is inside the repository.
    #[error(transparent)]
    Policy(#[from] vi_core::PolicyError),
    /// A line is not a step.
    #[error("input script line {line}: {what}")]
    Line {
        /// The line, from 1.
        line: usize,
        /// What is wrong with it.
        what: LineError,
    },
    /// More than [`MAX_STEPS`] steps.
    #[error("the input script has more than {MAX_STEPS} steps")]
    TooManySteps,
}

/// What is wrong with one line.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LineError {
    /// No time, or one that is not a number in range.
    #[error("the start is not a number of seconds from 0 to {MAX_START_S}")]
    Start,
    /// No control, or one not in the list.
    #[error("no such control")]
    Control,
    /// A hold that is not a number of milliseconds in range.
    #[error("the hold is not a number of milliseconds from 1 to {MAX_HOLD_MS}")]
    Hold,
    /// More than three fields.
    #[error("more than three fields")]
    Extra,
}

/// What one step holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Control {
    /// Buttons ([`buttons`]).
    Button(u32),
    /// The left trigger, pulled fully.
    LeftTrigger,
    /// The right trigger, pulled fully.
    RightTrigger,
    /// The left stick, pushed to (x, y).
    LeftStick(f32, f32),
    /// The right stick, pushed to (x, y).
    RightStick(f32, f32),
}

impl Control {
    /// The control a script names, in any case.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        const NAMES: [(&str, Control); 24] = [
            ("A", Control::Button(buttons::A)),
            ("B", Control::Button(buttons::B)),
            ("X", Control::Button(buttons::X)),
            ("Y", Control::Button(buttons::Y)),
            ("MENU", Control::Button(buttons::MENU)),
            ("VIEW", Control::Button(buttons::VIEW)),
            ("UP", Control::Button(buttons::UP)),
            ("DOWN", Control::Button(buttons::DOWN)),
            ("LEFT", Control::Button(buttons::LEFT)),
            ("RIGHT", Control::Button(buttons::RIGHT)),
            ("LB", Control::Button(buttons::LEFT_SHOULDER)),
            ("RB", Control::Button(buttons::RIGHT_SHOULDER)),
            ("L3", Control::Button(buttons::LEFT_STICK)),
            ("R3", Control::Button(buttons::RIGHT_STICK)),
            ("LT", Control::LeftTrigger),
            ("RT", Control::RightTrigger),
            ("LUP", Control::LeftStick(0.0, 1.0)),
            ("LDOWN", Control::LeftStick(0.0, -1.0)),
            ("LLEFT", Control::LeftStick(-1.0, 0.0)),
            ("LRIGHT", Control::LeftStick(1.0, 0.0)),
            ("RUP", Control::RightStick(0.0, 1.0)),
            ("RDOWN", Control::RightStick(0.0, -1.0)),
            ("RLEFT", Control::RightStick(-1.0, 0.0)),
            ("RRIGHT", Control::RightStick(1.0, 0.0)),
        ];
        NAMES
            .iter()
            .find(|(known, _)| known.eq_ignore_ascii_case(name))
            .map(|&(_, control)| control)
    }

    /// `pad` with this control held as well.
    fn hold(self, pad: &mut PadState) {
        match self {
            Self::Button(bits) => pad.buttons |= bits,
            Self::LeftTrigger => pad.left_trigger = 1.0,
            Self::RightTrigger => pad.right_trigger = 1.0,
            Self::LeftStick(x, y) => {
                pad.left_x = (pad.left_x + x).clamp(-1.0, 1.0);
                pad.left_y = (pad.left_y + y).clamp(-1.0, 1.0);
            }
            Self::RightStick(x, y) => {
                pad.right_x = (pad.right_x + x).clamp(-1.0, 1.0);
                pad.right_y = (pad.right_y + y).clamp(-1.0, 1.0);
            }
        }
    }
}

/// One step: a control held from `start_ms` to `end_ms`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// When it is pressed, in milliseconds on the script's clock.
    pub start_ms: u64,
    /// When it is let go.
    pub end_ms: u64,
    /// What is held.
    pub control: Control,
    /// Its line in the file, from 1.
    pub line: usize,
}

/// A parsed script: its steps in the order they start.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Script {
    steps: Vec<Step>,
}

impl Script {
    /// Parses a script's text.
    ///
    /// # Errors
    ///
    /// [`ScriptError::Line`] for the first line that is not a step,
    /// [`ScriptError::TooManySteps`] past [`MAX_STEPS`].
    pub fn parse(text: &str) -> Result<Self, ScriptError> {
        let mut steps = Vec::new();
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let body = raw.split('#').next().unwrap_or_default().trim();
            if body.is_empty() {
                continue;
            }
            if steps.len() == MAX_STEPS {
                return Err(ScriptError::TooManySteps);
            }
            let step = parse_step(body, line).map_err(|what| ScriptError::Line { line, what })?;
            steps.push(step);
        }
        steps.sort_by_key(|step| (step.start_ms, step.line));
        Ok(Self { steps })
    }

    /// Reads and parses the script at `path`, which must lie outside the
    /// repository.
    ///
    /// # Errors
    ///
    /// [`ScriptError::Policy`] inside the repository, [`ScriptError::Read`]
    /// or [`ScriptError::TooLarge`] when the file cannot be taken, and the
    /// errors of [`Script::parse`].
    pub fn load(path: &Path) -> Result<Self, ScriptError> {
        vi_core::ensure_outside_repo(path)?;
        let read = |source| ScriptError::Read {
            path: path.to_path_buf(),
            source,
        };
        let size = std::fs::metadata(path).map_err(read)?.len();
        if size > MAX_SCRIPT_BYTES {
            return Err(ScriptError::TooLarge {
                path: path.to_path_buf(),
            });
        }
        let text = std::fs::read_to_string(path).map_err(read)?;
        Self::parse(&text)
    }

    /// The steps, in the order they start.
    #[must_use]
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// When the last step lets go, in milliseconds.
    #[must_use]
    pub fn end_ms(&self) -> u64 {
        self.steps.iter().map(|step| step.end_ms).max().unwrap_or(0)
    }
}

/// One line, its comment removed, as a step.
fn parse_step(body: &str, line: usize) -> Result<Step, LineError> {
    let mut fields = body.split_whitespace();
    let seconds: f64 = fields
        .next()
        .and_then(|field| field.parse().ok())
        .filter(|s: &f64| s.is_finite() && (0.0..=MAX_START_S).contains(s))
        .ok_or(LineError::Start)?;
    let control = fields
        .next()
        .and_then(Control::parse)
        .ok_or(LineError::Control)?;
    let hold_ms = match fields.next() {
        None => DEFAULT_HOLD_MS,
        Some(field) => field
            .parse()
            .ok()
            .filter(|ms| (1..=MAX_HOLD_MS).contains(ms))
            .ok_or(LineError::Hold)?,
    };
    if fields.next().is_some() {
        return Err(LineError::Extra);
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "checked above to lie in 0..=MAX_START_S seconds"
    )]
    let start_ms = (seconds * 1_000.0).round() as u64;
    Ok(Step {
        start_ms,
        end_ms: start_ms + hold_ms,
        control,
        line,
    })
}

/// Plays a script forward: the pad at each moment, and each step logged
/// as it starts.
#[derive(Debug, Clone)]
pub struct Player {
    script: Script,
    /// Every step before this one has let go.
    done: usize,
    /// Every step before this one has been logged.
    announced: usize,
    finished: bool,
    last_ms: u64,
}

impl Player {
    /// A player at the script's start.
    #[must_use]
    pub fn new(script: Script) -> Self {
        Self {
            script,
            done: 0,
            announced: 0,
            finished: false,
            last_ms: 0,
        }
    }

    /// The pad at `now_ms`, which never goes back.
    pub fn pad(&mut self, now_ms: u64) -> PadState {
        debug_assert!(now_ms >= self.last_ms, "the script's clock went back");
        self.last_ms = now_ms;
        let steps = &self.script.steps;
        while self.done < steps.len() && steps[self.done].end_ms <= now_ms {
            self.done += 1;
        }
        let mut pad = PadState::default();
        let started = steps[self.done..]
            .iter()
            .take_while(|s| s.start_ms <= now_ms);
        for step in started.filter(|step| step.end_ms > now_ms) {
            step.control.hold(&mut pad);
        }
        self.announce(now_ms);
        pad
    }

    /// Logs the steps that have started, and the end once.
    fn announce(&mut self, now_ms: u64) {
        let steps = &self.script.steps;
        while self.announced < steps.len() && steps[self.announced].start_ms <= now_ms {
            let step = steps[self.announced];
            tracing::info!(
                line = step.line,
                at_ms = now_ms,
                control = ?step.control,
                hold_ms = step.end_ms - step.start_ms,
                "input script step"
            );
            self.announced += 1;
        }
        if !self.finished && self.done == steps.len() {
            self.finished = true;
            tracing::info!(at_ms = now_ms, "input script finished");
        }
    }
}

/// The script's clock, in milliseconds.
enum Clock {
    /// Since this moment.
    Since(Instant),
    /// What a test sets.
    Manual(Arc<AtomicU64>),
}

impl Clock {
    fn now_ms(&self) -> u64 {
        match self {
            Self::Since(start) => u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            Self::Manual(ms) => ms.load(Ordering::Relaxed),
        }
    }
}

/// A source whose slot-0 pad is a script's, over another source.
pub struct ScriptedInput {
    player: Player,
    clock: Clock,
    inner: Box<dyn InputSource>,
}

impl std::fmt::Debug for ScriptedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptedInput")
            .field("player", &self.player)
            .finish_non_exhaustive()
    }
}

impl ScriptedInput {
    /// `script` over `inner`, its clock starting now.
    #[must_use]
    pub fn new(script: Script, inner: Box<dyn InputSource>) -> Self {
        Self {
            player: Player::new(script),
            clock: Clock::Since(Instant::now()),
            inner,
        }
    }

    /// `script` over `inner`, on a clock the caller sets in milliseconds.
    #[must_use]
    pub fn with_clock(script: Script, inner: Box<dyn InputSource>, ms: Arc<AtomicU64>) -> Self {
        Self {
            player: Player::new(script),
            clock: Clock::Manual(ms),
            inner,
        }
    }
}

impl InputSource for ScriptedInput {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == SCRIPTED_SLOT {
            let now = self.clock.now_ms();
            return Some(self.player.pad(now));
        }
        self.inner.pad(slot)
    }

    fn present(&self, slot: usize) -> bool {
        slot == SCRIPTED_SLOT || self.inner.present(slot)
    }

    fn keys(&mut self, keys: &mut KeyList) {
        self.inner.keys(keys);
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        if slot != SCRIPTED_SLOT {
            self.inner.rumble(slot, low, high);
        }
    }
}

/// `host`, under the script [`ENV_INPUT_SCRIPT`] names when there is one
/// that loads.
#[must_use]
pub fn from_env(host: Box<dyn InputSource>) -> Box<dyn InputSource> {
    let Some(path) = std::env::var_os(ENV_INPUT_SCRIPT).filter(|value| !value.is_empty()) else {
        return host;
    };
    let path = PathBuf::from(path);
    match Script::load(&path) {
        Ok(script) => {
            tracing::info!(
                path = %path.display(),
                steps = script.steps().len(),
                end_ms = script.end_ms(),
                "input script: pad 0 is scripted, its clock starts now"
            );
            Box::new(ScriptedInput::new(script, host))
        }
        Err(error) => {
            tracing::error!(%error, "the input script is not used");
            host
        }
    }
}

#[cfg(test)]
#[path = "script_tests.rs"]
mod tests;
