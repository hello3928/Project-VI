//! The title's command line.
//!
//! **The console's contract.** `GetCommandLineW` and `GetCommandLineA` give
//! the process's command line: the executable, then the arguments it was
//! launched with. The C runtime splits it into `__argc` and `__argv` for
//! `main`, and gives `WinMain` the text after the executable.
//!
//! **What we do.** The title runs in our process, whose own command line
//! is ours (`pvi-next run ...`), so the title gets one of its own: the
//! executable's path, quoted, then the arguments the runner passes
//! ([`CommandLine::new`]); before the runner sets one, our process's
//! arguments stand in. The C runtime's argument calls the title imports
//! (`__p___argc`, `__p___argv`, `_configure_narrow_argv`,
//! `_get_narrow_winmain_command_line`) answer from it, since the host's C
//! runtime split our command line long before the title ran.
//!
//! **What is unknown.** The console's code page for the narrow line; ours
//! keeps ASCII and writes `?` for anything else.

use std::cell::UnsafeCell;
use std::ffi::OsString;
use std::path::Path;

/// Most arguments the title is given, the executable included.
pub const MAX_ARGUMENTS: usize = 256;

/// `argc` and `argv` where the title can reach (and write) them.
#[derive(Debug)]
struct ArgCells {
    argc: UnsafeCell<i32>,
    argv: UnsafeCell<*mut *mut u8>,
}

/// The title's command line, in both encodings, and its arguments split
/// as the C runtime splits them.
#[derive(Debug)]
pub struct CommandLine {
    wide: Vec<u16>,
    narrow: Vec<u8>,
    /// Where the arguments after the executable start in `narrow`.
    tail: usize,
    /// Each argument, NUL-terminated; `pointers` points into them.
    _arguments: Vec<Box<[u8]>>,
    /// Each argument's address, then null: what `__argv` points at.
    pointers: Vec<*mut u8>,
    cells: Box<ArgCells>,
}

// SAFETY: the buffers are written only while the value is built; the title
// may write `argc` and `argv` through the pointers it is given, as it may
// write the C runtime's, and synchronises that itself.
unsafe impl Send for CommandLine {}
// SAFETY: as above.
unsafe impl Sync for CommandLine {}

impl CommandLine {
    /// The command line of `program` started with `arguments` (at most
    /// [`MAX_ARGUMENTS`] in all; more are dropped).
    #[must_use]
    pub fn new(program: &Path, arguments: &[OsString]) -> Self {
        let mut all: Vec<String> = Vec::with_capacity(arguments.len() + 1);
        all.push(program.to_string_lossy().into_owned());
        all.extend(
            arguments
                .iter()
                .take(MAX_ARGUMENTS - 1)
                .map(|argument| argument.to_string_lossy().into_owned()),
        );
        let quoted: Vec<String> = all.iter().map(|argument| quote(argument)).collect();
        let text = quoted.join(" ");
        // An index into the narrow line, which has one byte per character
        // of `text`; its last byte is the NUL, where an empty tail starts.
        let characters = text.chars().count();
        let tail = quoted
            .first()
            .map_or(0, |program| (program.chars().count() + 1).min(characters));
        let mut arguments: Vec<Box<[u8]>> = all
            .iter()
            .map(|argument| terminated_narrow(argument).into_boxed_slice())
            .collect();
        let mut pointers: Vec<*mut u8> = arguments.iter_mut().map(|a| a.as_mut_ptr()).collect();
        pointers.push(std::ptr::null_mut());
        let argc = i32::try_from(all.len()).unwrap_or(i32::MAX);
        let cells = Box::new(ArgCells {
            argc: UnsafeCell::new(argc),
            argv: UnsafeCell::new(pointers.as_mut_ptr()),
        });
        Self {
            wide: text.encode_utf16().chain([0]).collect(),
            narrow: terminated_narrow(&text),
            tail,
            _arguments: arguments,
            pointers,
            cells,
        }
    }

    /// Our own process's command line, for a title started without one.
    #[must_use]
    pub fn of_this_process() -> Self {
        let mut arguments = std::env::args_os();
        let program = arguments.next().unwrap_or_default();
        let rest: Vec<OsString> = arguments.collect();
        Self::new(Path::new(&program), &rest)
    }

    /// The wide line, NUL-terminated.
    #[must_use]
    pub fn wide(&self) -> &[u16] {
        &self.wide
    }

    /// The narrow line, NUL-terminated.
    #[must_use]
    pub fn narrow(&self) -> &[u8] {
        &self.narrow
    }

    /// How many arguments there are, the executable included.
    #[must_use]
    pub fn argc(&self) -> usize {
        self.pointers.len() - 1
    }

    /// What `GetCommandLineW` returns.
    pub(crate) fn wide_ptr(&self) -> *const u16 {
        self.wide.as_ptr()
    }

    /// What `GetCommandLineA` returns.
    pub(crate) fn narrow_ptr(&self) -> *const u8 {
        self.narrow.as_ptr()
    }

    /// What `_get_narrow_winmain_command_line` returns: the text after the
    /// executable.
    pub(crate) fn tail_ptr(&self) -> *const u8 {
        self.narrow[self.tail..].as_ptr()
    }

    /// What `__p___argc` returns.
    pub(crate) fn argc_ptr(&self) -> *mut i32 {
        self.cells.argc.get()
    }

    /// What `__p___argv` returns.
    pub(crate) fn argv_ptr(&self) -> *mut *mut *mut u8 {
        self.cells.argv.get()
    }
}

/// `argument` as the C runtime would split it back out: quoted when it
/// has white space or is empty, with quotes inside escaped.
fn quote(argument: &str) -> String {
    if !argument.is_empty() && !argument.contains([' ', '\t', '"']) {
        return argument.to_owned();
    }
    let mut out = String::with_capacity(argument.len() + 2);
    out.push('"');
    // Backslashes are literal unless they come before a quote, where each
    // is doubled (and the quote escaped), as `CommandLineToArgvW` reads.
    let mut backslashes = 0;
    for c in argument.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                out.extend(std::iter::repeat_n('\\', 2 * backslashes + 1));
                out.push('"');
                backslashes = 0;
            }
            _ => {
                out.extend(std::iter::repeat_n('\\', backslashes));
                out.push(c);
                backslashes = 0;
            }
        }
    }
    out.extend(std::iter::repeat_n('\\', 2 * backslashes));
    out.push('"');
    out
}

/// `text` as NUL-terminated narrow bytes: ASCII kept, the rest `?`.
fn terminated_narrow(text: &str) -> Vec<u8> {
    text.chars()
        .map(|c| u8::try_from(c).ok().filter(u8::is_ascii).unwrap_or(b'?'))
        .chain([0])
        .collect()
}

/// `GetCommandLineW()`.
pub(crate) extern "system" fn get_command_line_w() -> *const u16 {
    crate::runtime().command_line().wide_ptr()
}

/// `GetCommandLineA()`.
pub(crate) extern "system" fn get_command_line_a() -> *const u8 {
    crate::runtime().command_line().narrow_ptr()
}

/// `__p___argc()`.
pub(crate) extern "C" fn p_argc() -> *mut i32 {
    crate::runtime().command_line().argc_ptr()
}

/// `__p___argv()`.
pub(crate) extern "C" fn p_argv() -> *mut *mut *mut u8 {
    crate::runtime().command_line().argv_ptr()
}

/// `_configure_narrow_argv(_crt_argv_mode)`: the arguments are split
/// already.
pub(crate) extern "C" fn configure_narrow_argv(_mode: i32) -> i32 {
    0
}

/// `_get_narrow_winmain_command_line()`.
pub(crate) extern "C" fn get_narrow_winmain_command_line() -> *const u8 {
    crate::runtime().command_line().tail_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pointer: *const u8) -> String {
        // SAFETY: our own NUL-terminated buffers.
        unsafe { std::ffi::CStr::from_ptr(pointer.cast()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn the_line_starts_with_the_quoted_program_and_splits_into_argv() {
        let line = CommandLine::new(
            Path::new(r"C:\Title Folder\title.exe"),
            &["-a".into(), "two words".into(), "q\"x".into()],
        );
        let expected = r#""C:\Title Folder\title.exe" -a "two words" "q\"x""#;
        assert_eq!(
            String::from_utf16_lossy(line.wide()).trim_end_matches('\0'),
            expected
        );
        assert_eq!(read(line.narrow_ptr()), expected);
        assert_eq!(read(line.tail_ptr()), r#"-a "two words" "q\"x""#);
        assert_eq!(line.argc(), 4);
        // SAFETY: the cells hold what `new` wrote.
        let count = unsafe { line.argc_ptr().read() };
        assert_eq!(count, 4);
        // SAFETY: as above.
        let vector = unsafe { line.argv_ptr().read() };
        // SAFETY: `vector` has `count` pointers and a null.
        let arguments: Vec<String> = (0..4)
            .map(|i| read(unsafe { vector.wrapping_add(i).read() }))
            .collect();
        assert_eq!(
            arguments,
            [r"C:\Title Folder\title.exe", "-a", "two words", "q\"x"]
        );
        // SAFETY: as above.
        assert!(unsafe { vector.wrapping_add(4).read() }.is_null());
    }

    #[test]
    fn a_line_without_arguments_has_an_empty_tail_and_narrow_keeps_ascii() {
        let line = CommandLine::new(Path::new("t\u{e9}.exe"), &[]);
        assert_eq!(read(line.narrow_ptr()), "t?.exe");
        assert_eq!(read(line.tail_ptr()), "");
        assert_eq!(line.argc(), 1);
        assert_eq!(quote(""), "\"\"");
        assert_eq!(quote(r"a\ b\"), r#""a\ b\\""#);
    }

    #[test]
    fn the_tail_starts_after_a_program_name_that_is_not_ascii() {
        let line = CommandLine::new(Path::new("\u{e9}t\u{e9}.exe"), &["ab".into()]);
        assert_eq!(read(line.narrow_ptr()), "?t?.exe ab");
        assert_eq!(read(line.tail_ptr()), "ab");
        let alone = CommandLine::new(Path::new("\u{e9}t\u{e9}.exe"), &[]);
        assert_eq!(alone.tail, alone.narrow().len() - 1, "the tail is the NUL");
    }
}
