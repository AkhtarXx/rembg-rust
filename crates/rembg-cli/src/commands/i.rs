//! `rembg i` — process a single image from a file or stdin.

use std::path::{Path, PathBuf};

use clap::Args;

use crate::common::{
    CliError, ModelArgs, ProcessingArgs, build_session_options, read_stdin_all, stdin_is_terminal,
    stdout_is_terminal, write_png_file, write_png_stdout,
};

/// for a file as input
#[derive(Debug, Args)]
pub struct ICommand {
    #[command(flatten)]
    pub model: ModelArgs,

    #[command(flatten)]
    pub processing: ProcessingArgs,

    /// Input image path, or '-' for stdin
    #[arg(value_name = "INPUT", help = "input image file, or '-' for stdin")]
    pub input: Option<PathBuf>,

    /// Output image path, or '-' for stdout
    #[arg(value_name = "OUTPUT", help = "output image file, or '-' for stdout")]
    pub output: Option<PathBuf>,
}

enum OutputTarget {
    Stdout,
    File(PathBuf),
}

impl ICommand {
    pub fn run(self) -> Result<(), CliError> {
        // Validate extras, model and bgcolor before touching input or output.
        let (session_options, _predict_options, remove_options) = build_session_options(
            &self.model.model,
            self.model.extras.as_deref(),
            &self.processing,
        )?;

        if self.input.is_none() && stdin_is_terminal() {
            return Err(CliError::usage(
                "no input provided and stdin is a terminal; pass an input file or pipe image data to stdin",
            ));
        }

        let output_target = match &self.output {
            Some(path) if path != Path::new("-") => OutputTarget::File(path.clone()),
            Some(_) => OutputTarget::Stdout,
            None => match &self.input {
                Some(path) if path != Path::new("-") && stdout_is_terminal() => {
                    OutputTarget::File(path.with_extension("out.png"))
                }
                _ => OutputTarget::Stdout,
            },
        };

        let input_bytes = match &self.input {
            Some(path) if path != Path::new("-") => std::fs::read(path).map_err(|error| {
                CliError::runtime(format!(
                    "failed to read input '{}': {error}",
                    path.display()
                ))
            })?,
            _ => read_stdin_all()?,
        };

        let session =
            rembg_core::new_session(&self.model.model, &session_options).map_err(CliError::from)?;
        let output = rembg_core::remove_bytes(&input_bytes, session.as_ref(), &remove_options)
            .map_err(CliError::from)?;

        match output_target {
            OutputTarget::Stdout => write_png_stdout(&output),
            OutputTarget::File(path) => write_png_file(&path, &output),
        }
    }
}
