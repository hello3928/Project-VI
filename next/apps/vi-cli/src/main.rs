//! `pvi-next`: the command line of Project VI `next`. It replaces `pvi`
//! once it does everything `pvi` does (docs/architecture.md, M7).

mod execute;
mod interrupt;
mod profile;
mod run;

use std::ffi::OsString;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use vi_image::UnresolvedHandler;

/// The command line.
#[derive(Parser)]
#[command(name = "pvi-next", version, about = "Project VI, written from scratch")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// What `pvi-next` does.
#[derive(Subcommand)]
enum Command {
    /// Map the title and the DLLs it ships, bind every import and, with
    /// `--execute`, run it until it ends.
    Run {
        /// The title's executable.
        exe: PathBuf,
        /// List the unresolved imports by DLL.
        #[arg(long)]
        unresolved: bool,
        /// Run the title (Ctrl+C ends it).
        #[arg(long)]
        execute: bool,
        /// What a call to an import nobody provides does.
        #[arg(long, value_enum, default_value_t = Unimplemented::Zero)]
        unimplemented: Unimplemented,
        /// The title's own arguments, after `--`.
        #[arg(last = true)]
        arguments: Vec<OsString>,
    },
}

/// What a call to an unresolved import does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Unimplemented {
    /// Log the first call of each and return 0.
    Zero,
    /// Log it and end the title.
    Trap,
}

impl Unimplemented {
    fn handler(self) -> UnresolvedHandler {
        match self {
            Self::Zero => vi_image::report_and_return_zero,
            Self::Trap => execute::trap,
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = vi_core::log::init() {
        eprintln!("pvi-next: logging: {error}");
    }
    let result = match cli.command {
        Command::Run {
            exe,
            unresolved,
            execute,
            unimplemented,
            arguments,
        } => run(&exe, unresolved, execute, unimplemented, &arguments),
    };
    match result {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(ending)) => end_process(ending),
        Err(error) => {
            eprintln!("pvi-next: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// `pvi-next run`; the title's ending, if it ran.
fn run(
    exe: &std::path::Path,
    unresolved: bool,
    execute: bool,
    unimplemented: Unimplemented,
    arguments: &[OsString],
) -> anyhow::Result<Option<execute::Ending>> {
    let bound = run::map_and_bind(exe, unimplemented.handler(), unresolved)?;
    if !execute {
        println!("not executing  (pass --execute to run the title)");
        return Ok(None);
    }
    execute::execute(bound, arguments, unimplemented.handler()).map(Some)
}

/// Ends this process with the title's exit code, at once: after a clean
/// teardown the title's images are gone, and host DLLs the title talked
/// to (its FLS callbacks, say) must not be told of the end; title threads
/// still running end with the process.
fn end_process(ending: execute::Ending) -> ExitCode {
    println!(
        "exit           {:#x}{}",
        ending.code,
        if ending.clean {
            ""
        } else {
            " (title threads still ran)"
        }
    );
    // Our output is all that survives the process: flushed first.
    let flushed = std::io::stdout().flush().and(std::io::stderr().flush());
    if let Err(error) = flushed {
        eprintln!("pvi-next: flushing output: {error}");
    }
    terminate(ending.code);
    ExitCode::FAILURE
}

/// Ends this process with `code`.
fn terminate(code: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcess() };
    // SAFETY: ends this process; nothing of ours needs to run after.
    unsafe { TerminateProcess(process, code) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_takes_the_title_arguments_after_two_dashes_and_returns_zero_by_default() {
        let cli = Cli::try_parse_from(["pvi-next", "run", "t.exe", "--execute", "--", "-x", "y"])
            .unwrap();
        let Command::Run {
            execute,
            unimplemented,
            arguments,
            ..
        } = cli.command;
        assert!(execute);
        assert_eq!(unimplemented, Unimplemented::Zero);
        assert_eq!(arguments, ["-x", "y"]);
        let cli =
            Cli::try_parse_from(["pvi-next", "run", "t.exe", "--unimplemented", "trap"]).unwrap();
        let Command::Run { unimplemented, .. } = cli.command;
        assert_eq!(unimplemented, Unimplemented::Trap);
        assert!(Cli::try_parse_from(["pvi-next", "run", "t.exe", "--unimplemented", "x"]).is_err());
    }
}
