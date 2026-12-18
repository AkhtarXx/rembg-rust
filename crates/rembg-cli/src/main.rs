//! `rembg` command line interface.

mod commands;
mod common;

use std::ffi::OsString;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use commands::{BCommand, DCommand, ICommand, MCommand};

use crate::common::{CliError, translate_legacy_flags};

#[derive(Debug, Parser)]
#[command(
    name = "rembg",
    disable_version_flag = true,
    about = "Remove image background"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// for a file as input
    I(ICommand),
    /// for a byte stream as input
    B(BCommand),
    /// download models
    D(DCommand),
    /// migrate models from the legacy ~/.u2net directory
    M(MCommand),
    // NOTE: `P(PCommand)` and `S(SCommand)` are wired in when the parallel
    // `p`/`s` command branch is merged.
}

fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Commands::I(command) => command.run(),
        Commands::B(command) => command.run(),
        Commands::D(command) => command.run(),
        Commands::M(command) => command.run(),
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<OsString> = std::env::args_os().collect();

    // Match the Python CLI fast path: `rembg --version` / `rembg -V` print
    // `rembg, version X` and exit 0 without touching models or ONNX Runtime.
    if raw_args.len() == 2 && (raw_args[1] == "--version" || raw_args[1] == "-V") {
        println!("rembg, version {}", rembg_core::VERSION);
        return ExitCode::SUCCESS;
    }

    let normalized = translate_legacy_flags(raw_args);
    let cli = match Cli::try_parse_from(normalized) {
        Ok(cli) => cli,
        Err(error) => {
            let code = error.exit_code();
            let _ = error.print();
            return ExitCode::from(u8::try_from(code).unwrap_or(2));
        }
    };

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if let Some(message) = error.message() {
                eprintln!("Error: {message}");
            }
            ExitCode::from(error.exit_code())
        }
    }
}
