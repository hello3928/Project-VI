//! `pvi-next`: the command line of Project VI `next`. It replaces `pvi`
//! once it does everything `pvi` does (docs/architecture.md, M7).

use clap::Parser;

/// The command line.
#[derive(Parser)]
#[command(name = "pvi-next", version, about = "Project VI, written from scratch")]
struct Cli {}

fn main() {
    let Cli {} = Cli::parse();
}
