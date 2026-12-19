//! `rembg b` — process raw RGB24 frames from stdin.

use std::io::{Read, Write};
use std::path::PathBuf;

use clap::Args;
use image::{DynamicImage, RgbImage};

use crate::common::{
    CliError, ModelArgs, ProcessingArgs, build_session_options, create_parent_dir,
    format_output_specifier, write_png_file,
};

/// for a byte stream as input
#[derive(Debug, Args)]
pub struct BCommand {
    #[command(flatten)]
    pub model: ModelArgs,

    #[command(flatten)]
    pub processing: ProcessingArgs,

    /// Width of each raw RGB24 frame in pixels
    #[arg(value_name = "IMAGE_WIDTH", allow_negative_numbers = true)]
    pub image_width: i64,

    /// Height of each raw RGB24 frame in pixels
    #[arg(value_name = "IMAGE_HEIGHT", allow_negative_numbers = true)]
    pub image_height: i64,

    /// printf-style specifier for output filenames (e.g. 'output-%d.png')
    #[arg(
        short = 'o',
        long = "output_specifier",
        alias = "output-specifier",
        value_name = "PATTERN",
        help = "printf-style specifier for output filenames (e.g. 'output-%d.png')"
    )]
    pub output_specifier: Option<String>,
}

const MAX_FRAME_DIMENSION: i64 = 32_768;
const MAX_FRAME_PIXELS: u64 = 64_000_000;

fn parse_frame_dimensions(image_width: i64, image_height: i64) -> Result<(u32, u32), CliError> {
    if image_width < 1 || image_height < 1 {
        return Err(CliError::usage(
            "image_width and image_height must be at least 1",
        ));
    }
    if image_width > MAX_FRAME_DIMENSION || image_height > MAX_FRAME_DIMENSION {
        return Err(CliError::usage(format!(
            "image_width and image_height must be at most {MAX_FRAME_DIMENSION}"
        )));
    }
    let width =
        u32::try_from(image_width).map_err(|_| CliError::usage("image_width is too large"))?;
    let height =
        u32::try_from(image_height).map_err(|_| CliError::usage("image_height is too large"))?;
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_FRAME_PIXELS {
        return Err(CliError::usage(format!(
            "image_width * image_height must be at most {MAX_FRAME_PIXELS} pixels"
        )));
    }
    Ok((width, height))
}

impl BCommand {
    pub fn run(self) -> Result<(), CliError> {
        // Validate extras, model and bgcolor before any session or output.
        let (session_options, _predict_options, remove_options) = build_session_options(
            &self.model.model,
            self.model.extras.as_deref(),
            &self.processing,
        )?;

        let (width, height) = parse_frame_dimensions(self.image_width, self.image_height)?;
        let frame_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| CliError::usage("image_width and image_height are too large"))?;

        let output_specifier = self
            .output_specifier
            .filter(|specifier| !specifier.is_empty());

        // Validate the specifier before loading the model or touching disk.
        let preview_path = match &output_specifier {
            Some(specifier) => {
                let formatted = format_output_specifier(specifier, 0).map_err(CliError::usage)?;
                Some(rembg_core::paths::expand_user(&formatted))
            }
            None => None,
        };

        let session =
            rembg_core::new_session(&self.model.model, &session_options).map_err(CliError::from)?;

        if let Some(path) = &preview_path {
            create_parent_dir(path)?;
        }

        let stdin = std::io::stdin();
        let mut stdin = stdin.lock();
        let stdout = std::io::stdout();
        let mut stdout = stdout.lock();
        let mut buffer = vec![0u8; frame_len];
        let mut index = 0usize;

        loop {
            let mut filled = 0usize;
            while filled < frame_len {
                match stdin.read(&mut buffer[filled..]) {
                    Ok(0) => break,
                    Ok(read) => filled += read,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        return Err(CliError::runtime(format!("failed to read stdin: {error}")));
                    }
                }
            }

            // EOF or a partial trailing frame: ignore the remainder.
            if filled < frame_len {
                break;
            }

            let frame = std::mem::take(&mut buffer);
            let rgb = RgbImage::from_raw(width, height, frame)
                .ok_or_else(|| CliError::runtime("failed to build frame image"))?;
            let image = DynamicImage::ImageRgb8(rgb);
            let png = rembg_core::remove_to_png(&image, session.as_ref(), &remove_options)
                .map_err(CliError::from)?;
            buffer = image.into_rgb8().into_raw();

            if let Some(specifier) = &output_specifier {
                let formatted =
                    format_output_specifier(specifier, index).map_err(CliError::usage)?;
                let path: PathBuf = rembg_core::paths::expand_user(&formatted);
                create_parent_dir(&path)?;
                write_png_file(&path, &png)?;
            } else {
                stdout.write_all(&png).map_err(|error| {
                    CliError::runtime(format!("failed to write stdout: {error}"))
                })?;
                stdout.flush().map_err(|error| {
                    CliError::runtime(format!("failed to flush stdout: {error}"))
                })?;
            }

            index += 1;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_dimensions_are_capped_before_allocation() {
        let (width, height) = parse_frame_dimensions(4, 2).ok().expect("valid dimensions");
        assert_eq!((width, height), (4, 2));
        let (width, height) = parse_frame_dimensions(8000, 8000)
            .ok()
            .expect("pixel cap boundary is valid");
        assert_eq!((width, height), (8000, 8000));
        let (width, height) = parse_frame_dimensions(32_768, 1)
            .ok()
            .expect("dimension cap boundary is valid");
        assert_eq!((width, height), (32_768, 1));

        let cases = [
            (0, 2, "at least 1"),
            (4, 0, "at least 1"),
            (-2, 2, "at least 1"),
            (32_769, 1, "at most 32768"),
            (1, 32_769, "at most 32768"),
            (10_000, 10_000, "64000000"),
            (32_768, 32_768, "64000000"),
            (i64::MAX, i64::MAX, "at most 32768"),
        ];
        for (width, height, needle) in cases {
            let error = parse_frame_dimensions(width, height)
                .err()
                .expect("invalid dimensions must be rejected");
            assert_eq!(error.exit_code(), 2, "{width}x{height}");
            assert!(
                error.to_string().contains(needle),
                "{width}x{height}: {error}"
            );
        }
    }
}
