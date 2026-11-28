//! `pvi-next`: the command line of Project VI `next`. It replaces `pvi`
//! once it does everything `pvi` does (docs/architecture.md, M7).

mod run;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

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
    /// Map the title and the DLLs it ships, and bind every import.
    Run {
        /// The title's executable.
        exe: PathBuf,
        /// List the unresolved imports by DLL.
        #[arg(long)]
        unresolved: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = vi_core::log::init() {
        eprintln!("pvi-next: logging: {error}");
    }
    let result = match cli.command {
        Command::Run { exe, unresolved } => run::run(&exe, unresolved),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pvi-next: {error:#}");
            ExitCode::FAILURE
        }
    }
}
