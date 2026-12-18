//! `rembg d` — pre-download model files.

use clap::Args;

use crate::common::CliError;

/// download models
#[derive(Debug, Args)]
pub struct DCommand {
    /// Model names to download (all downloadable models when omitted)
    #[arg(value_name = "MODELS")]
    pub models: Vec<String>,
}

impl DCommand {
    pub fn run(self) -> Result<(), CliError> {
        let requested: Vec<String> = if self.models.is_empty() {
            println!("No models specified, downloading all models");
            rembg_core::downloadable_model_names()
                .into_iter()
                .map(str::to_owned)
                .collect()
        } else {
            self.models
        };

        for model in requested {
            if !rembg_core::model_names().contains(&model.as_str()) {
                println!("Error: no model found: {model}");
                return Err(CliError::exit(1));
            }

            if !rembg_core::model_is_local(&model) {
                println!("Skipping {model}: remote backend, nothing to download");
                continue;
            }

            println!("Downloading model: {model}");
            if let Err(error) =
                rembg_core::download_model(&model, &rembg_core::SessionOptions::default())
            {
                println!("Error downloading model: {error}");
            }
        }

        Ok(())
    }
}
