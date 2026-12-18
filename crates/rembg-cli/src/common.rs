//! Shared option structs and helpers used by the CLI subcommands.

use std::ffi::OsString;
use std::fmt;
use std::io::{IsTerminal, Read, Write};
use std::path::Path;

use clap::Args;
use rembg_core::{ParsedExtras, PredictOptions, RemoveOptions, SessionOptions};

/// A CLI error carrying the process exit code and an optional message.
///
/// Argument/validation problems use exit code 2 (matching clap/click usage
/// errors); runtime failures use exit code 1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    code: u8,
    message: Option<String>,
}

impl CliError {
    /// A usage/validation error: printed to stderr, exit code 2.
    pub fn usage(message: impl Into<String>) -> Self {
        Self {
            code: 2,
            message: Some(message.into()),
        }
    }

    /// A runtime failure: printed to stderr, exit code 1.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self {
            code: 1,
            message: Some(message.into()),
        }
    }

    /// Exit with `code` without printing anything extra.
    pub fn exit(code: u8) -> Self {
        Self {
            code,
            message: None,
        }
    }

    /// Process exit code for this error.
    pub fn exit_code(&self) -> u8 {
        self.code
    }

    /// Message to print as `Error: ...`, if any.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.message {
            Some(message) => f.write_str(message),
            None => write!(f, "exit code {}", self.code),
        }
    }
}

impl std::error::Error for CliError {}

impl From<rembg_core::RembgError> for CliError {
    fn from(error: rembg_core::RembgError) -> Self {
        Self::runtime(error.to_string())
    }
}

impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> Self {
        Self::runtime(error.to_string())
    }
}

/// Model selection and extras JSON flags shared by the processing commands.
#[derive(Debug, Clone, Args)]
pub struct ModelArgs {
    /// Model name
    #[arg(
        short = 'm',
        long = "model",
        default_value = "bria-rmbg",
        value_name = "MODEL",
        help = "model name"
    )]
    pub model: String,

    /// Extra options as a JSON object (allowlisted keys)
    #[arg(
        short = 'x',
        long = "extras",
        value_name = "JSON",
        help = "Additional options as a JSON object"
    )]
    pub extras: Option<String>,
}

/// Processing flags shared by the image, batch and folder commands.
#[derive(Debug, Clone, Args)]
pub struct ProcessingArgs {
    /// Use alpha matting
    #[arg(short = 'a', long = "alpha-matting", help = "use alpha matting")]
    pub alpha_matting: bool,

    /// Trimap foreground threshold (click alias: -af)
    #[arg(
        long = "alpha-matting-foreground-threshold",
        default_value_t = 240,
        value_name = "N",
        allow_negative_numbers = true,
        help = "trimap fg threshold (-af)"
    )]
    pub alpha_matting_foreground_threshold: i32,

    /// Trimap background threshold (click alias: -ab)
    #[arg(
        long = "alpha-matting-background-threshold",
        default_value_t = 10,
        value_name = "N",
        allow_negative_numbers = true,
        help = "trimap bg threshold (-ab)"
    )]
    pub alpha_matting_background_threshold: i32,

    /// Erosion structure size (click alias: -ae)
    #[arg(
        long = "alpha-matting-erode-size",
        default_value_t = 10,
        value_name = "N",
        allow_negative_numbers = true,
        help = "erode size (-ae)"
    )]
    pub alpha_matting_erode_size: i32,

    /// Output only the grayscale mask (click alias: -om)
    #[arg(long = "only-mask", help = "output only the mask (-om)")]
    pub only_mask: bool,

    /// Post-process the mask (click alias: -ppm)
    #[arg(long = "post-process-mask", help = "post process the mask (-ppm)")]
    pub post_process_mask: bool,

    /// Remove background color fringing on soft edges (click alias: -dc)
    #[arg(
        long = "decontaminate",
        help = "remove the background color fringing left on soft edges (-dc)"
    )]
    pub decontaminate: bool,

    /// Refine edges with ViTMatte (click alias: -vm)
    #[arg(
        long = "vitmatte",
        help = "refine the edges with ViTMatte, recovering more fine detail than -a (-vm)"
    )]
    pub vitmatte: bool,

    /// Background color R G B A (click alias: -bgc)
    #[arg(
        long = "bgcolor",
        num_args = 4,
        value_names = ["R", "G", "B", "A"],
        allow_negative_numbers = true,
        help = "Background color (R G B A) to replace the removed background with (-bgc)"
    )]
    pub bgcolor: Option<Vec<i32>>,
}

impl Default for ProcessingArgs {
    fn default() -> Self {
        Self {
            alpha_matting: false,
            alpha_matting_foreground_threshold: 240,
            alpha_matting_background_threshold: 10,
            alpha_matting_erode_size: 10,
            only_mask: false,
            post_process_mask: false,
            decontaminate: false,
            vitmatte: false,
            bgcolor: None,
        }
    }
}

/// Translate click-style multi-letter short flags (`-af`, `-om`, ...) into
/// their long clap equivalents. Everything after `--` is left untouched.
pub fn translate_legacy_flags(args: Vec<OsString>) -> Vec<OsString> {
    let mut output = Vec::with_capacity(args.len());
    let mut iter = args.into_iter();
    if let Some(program) = iter.next() {
        output.push(program);
    }

    let mut passthrough = false;
    for arg in iter {
        if passthrough {
            output.push(arg);
            continue;
        }

        let Some(text) = arg.to_str() else {
            output.push(arg);
            continue;
        };

        if text == "--" {
            passthrough = true;
            output.push(arg);
            continue;
        }

        let (flag, attached) = match text.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (text, None),
        };

        let mapped = match flag {
            "-af" => Some("--alpha-matting-foreground-threshold"),
            "-ab" => Some("--alpha-matting-background-threshold"),
            "-ae" => Some("--alpha-matting-erode-size"),
            "-om" => Some("--only-mask"),
            "-ppm" => Some("--post-process-mask"),
            "-dc" => Some("--decontaminate"),
            "-vm" => Some("--vitmatte"),
            "-bgc" => Some("--bgcolor"),
            _ => None,
        };

        match (mapped, attached) {
            (Some(long), Some(value)) => output.push(OsString::from(format!("{long}={value}"))),
            (Some(long), None) => output.push(OsString::from(long)),
            (None, _) => output.push(arg),
        }
    }

    output
}

/// Validate a model name against the runtime model registry.
pub fn validate_model_name(model: &str) -> Result<(), CliError> {
    let names = rembg_core::model_names();
    if names.contains(&model) {
        return Ok(());
    }

    Err(CliError::usage(format!(
        "Invalid value for '--model': '{model}' is not a valid model. Choose from: {}",
        names.join(", ")
    )))
}

/// Parse the `-x/--extras` JSON string before any model is loaded.
///
/// Malformed JSON and non-object JSON produce the click-compatible message
/// `extras must be a valid JSON string`. Allowlist and type errors use the
/// core parser's message.
pub fn parse_cli_extras(extras: Option<&str>) -> Result<ParsedExtras, CliError> {
    let raw = extras.filter(|value| !value.is_empty());

    if let Some(raw) = raw {
        match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(serde_json::Value::Object(_)) => {}
            _ => return Err(CliError::usage("extras must be a valid JSON string")),
        }
    }

    rembg_core::parse_extras(raw).map_err(|error| match error {
        rembg_core::RembgError::Extras(message) => CliError::usage(message),
        other => CliError::usage(other.to_string()),
    })
}

/// Resolve the `--bgcolor` values, defaulting to transparent black when the
/// option is omitted (matching the Python click default `(0, 0, 0, 0)`).
pub fn resolve_bgcolor(values: Option<&[i32]>) -> Result<Option<[u8; 4]>, CliError> {
    let Some(values) = values else {
        return Ok(Some([0, 0, 0, 0]));
    };

    if values.len() != 4 {
        return Err(CliError::usage(
            "Invalid value for '--bgcolor': expected 4 values (R G B A)",
        ));
    }

    let mut color = [0u8; 4];
    for (slot, &value) in color.iter_mut().zip(values) {
        if !(0..=255).contains(&value) {
            return Err(CliError::usage(
                "Invalid value for '--bgcolor': each value must be between 0 and 255",
            ));
        }
        *slot = value as u8;
    }

    Ok(Some(color))
}

/// Validate all shared CLI options and build the session/predict/remove option
/// structs. Extras, model and bgcolor are validated before any session is
/// created or any output is touched.
pub fn build_session_options(
    model: &str,
    extras: Option<&str>,
    processing: &ProcessingArgs,
) -> Result<(SessionOptions, PredictOptions, RemoveOptions), CliError> {
    let parsed = parse_cli_extras(extras)?;
    validate_model_name(model)?;
    let bgcolor = resolve_bgcolor(processing.bgcolor.as_deref())?;

    let ParsedExtras {
        session,
        predict,
        putalpha,
        raw: _,
    } = parsed;

    let remove = RemoveOptions {
        alpha_matting: processing.alpha_matting,
        alpha_matting_foreground_threshold: processing.alpha_matting_foreground_threshold,
        alpha_matting_background_threshold: processing.alpha_matting_background_threshold,
        alpha_matting_erode_size: processing.alpha_matting_erode_size,
        only_mask: processing.only_mask,
        post_process_mask: processing.post_process_mask,
        decontaminate: processing.decontaminate,
        vitmatte: processing.vitmatte,
        vitmatte_model: predict.vitmatte_model.clone(),
        bgcolor,
        putalpha,
        predict: predict.clone(),
    };

    Ok((session, predict, remove))
}

/// Format a printf-style output filename specifier with `index` substituted.
///
/// Supports `%d`, `%u`, `%i`, zero padding (`%03d`), space padding (`%3d`),
/// optional `-`, `+`, `0` and space flags, and literal `%%`. A specifier must
/// contain exactly one conversion, matching Python's `spec % index`.
pub fn format_output_specifier(spec: &str, index: usize) -> Result<String, String> {
    if spec.contains('\0') {
        return Err("output specifier must not contain NUL bytes".into());
    }

    let mut out = String::with_capacity(spec.len() + 16);
    let mut chars = spec.chars().peekable();
    let mut conversions = 0usize;

    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }

        let Some(first) = chars.next() else {
            return Err("invalid output specifier: trailing '%'".into());
        };

        if first == '%' {
            out.push('%');
            continue;
        }

        let mut left_align = false;
        let mut plus_sign = false;
        let mut zero_pad = false;
        let mut space_sign = false;
        let mut current = Some(first);

        loop {
            match current {
                Some('-') => left_align = true,
                Some('+') => plus_sign = true,
                Some('0') => zero_pad = true,
                Some(' ') => space_sign = true,
                Some('#') => {
                    return Err("unsupported format flag '#' in output specifier".into());
                }
                _ => break,
            }
            current = chars.next();
        }

        let mut width = 0usize;
        while let Some(c) = current {
            let Some(digit) = c.to_digit(10) else {
                break;
            };
            width = width
                .checked_mul(10)
                .and_then(|value| value.checked_add(digit as usize))
                .ok_or_else(|| "output specifier width is too large".to_string())?;
            current = chars.next();
        }
        if width > 1024 {
            return Err("output specifier width is too large".into());
        }

        let Some(conversion) = current else {
            return Err("invalid output specifier: missing conversion character".into());
        };

        match conversion {
            'd' | 'u' | 'i' => {
                conversions += 1;
                if conversions > 1 {
                    return Err("output specifier must contain only one format specifier".into());
                }

                let digits = index.to_string();
                let sign = if plus_sign {
                    "+"
                } else if space_sign {
                    " "
                } else {
                    ""
                };
                let total_len = sign.len() + digits.len();

                if left_align {
                    out.push_str(sign);
                    out.push_str(&digits);
                    for _ in 0..width.saturating_sub(total_len) {
                        out.push(' ');
                    }
                } else if zero_pad {
                    out.push_str(sign);
                    for _ in 0..width.saturating_sub(total_len) {
                        out.push('0');
                    }
                    out.push_str(&digits);
                } else {
                    for _ in 0..width.saturating_sub(total_len) {
                        out.push(' ');
                    }
                    out.push_str(sign);
                    out.push_str(&digits);
                }
            }
            other => {
                return Err(format!(
                    "unsupported format specifier '%{other}' in output specifier"
                ));
            }
        }
    }

    if conversions == 0 {
        return Err("output specifier must contain a format specifier such as %d".into());
    }

    Ok(out)
}

/// Whether stdin is attached to an interactive terminal.
pub fn stdin_is_terminal() -> bool {
    std::io::stdin().is_terminal()
}

/// Whether stdout is attached to an interactive terminal.
pub fn stdout_is_terminal() -> bool {
    std::io::stdout().is_terminal()
}

/// Read all bytes from stdin.
pub fn read_stdin_all() -> Result<Vec<u8>, CliError> {
    let mut buffer = Vec::new();
    std::io::stdin()
        .lock()
        .read_to_end(&mut buffer)
        .map_err(|error| CliError::runtime(format!("failed to read stdin: {error}")))?;
    Ok(buffer)
}

/// Write raw bytes to stdout and flush. Never logs to stdout.
pub fn write_stdout_bytes(data: &[u8]) -> Result<(), CliError> {
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(data)
        .map_err(|error| CliError::runtime(format!("failed to write stdout: {error}")))?;
    lock.flush()
        .map_err(|error| CliError::runtime(format!("failed to flush stdout: {error}")))?;
    Ok(())
}

/// Write raw bytes to a file without creating missing parent directories.
pub fn write_file(path: &Path, data: &[u8]) -> Result<(), CliError> {
    std::fs::write(path, data).map_err(|error| {
        CliError::runtime(format!("failed to write '{}': {error}", path.display()))
    })
}

/// Write encoded PNG bytes to a file.
pub fn write_png_file(path: &Path, png: &[u8]) -> Result<(), CliError> {
    write_file(path, png)
}

/// Write encoded PNG bytes to stdout.
pub fn write_png_stdout(png: &[u8]) -> Result<(), CliError> {
    write_stdout_bytes(png)
}

/// Create the parent directory of `path` recursively when it is non-empty.
pub fn create_parent_dir(path: &Path) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|error| {
                CliError::runtime(format!(
                    "failed to create output directory '{}': {error}",
                    parent.display()
                ))
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_basic_specifiers() {
        assert_eq!(
            format_output_specifier("frame-%d.png", 0).unwrap(),
            "frame-0.png"
        );
        assert_eq!(
            format_output_specifier("frame-%d.png", 42).unwrap(),
            "frame-42.png"
        );
        assert_eq!(
            format_output_specifier("frame-%u.png", 7).unwrap(),
            "frame-7.png"
        );
        assert_eq!(
            format_output_specifier("frame-%i.png", 7).unwrap(),
            "frame-7.png"
        );
    }

    #[test]
    fn formats_width_and_padding() {
        assert_eq!(
            format_output_specifier("frame-%03d.png", 5).unwrap(),
            "frame-005.png"
        );
        assert_eq!(
            format_output_specifier("frame-%3d.png", 5).unwrap(),
            "frame-  5.png"
        );
        assert_eq!(
            format_output_specifier("frame-%03u.png", 12).unwrap(),
            "frame-012.png"
        );
        assert_eq!(
            format_output_specifier("frame-%02d.png", 123).unwrap(),
            "frame-123.png"
        );
        assert_eq!(
            format_output_specifier("frame-%-3d.png", 5).unwrap(),
            "frame-5  .png"
        );
        assert_eq!(
            format_output_specifier("frame-%+03d.png", 5).unwrap(),
            "frame-+05.png"
        );
        assert_eq!(
            format_output_specifier("frame-% d.png", 5).unwrap(),
            "frame- 5.png"
        );
    }

    #[test]
    fn formats_percent_escapes() {
        assert_eq!(
            format_output_specifier("100%%-%d.png", 3).unwrap(),
            "100%-3.png"
        );
        assert_eq!(format_output_specifier("%%%d.png", 9).unwrap(), "%9.png");
        assert_eq!(
            format_output_specifier("dir/%%/frame-%03u.png", 1).unwrap(),
            "dir/%/frame-001.png"
        );
    }

    #[test]
    fn rejects_invalid_specifiers() {
        assert!(format_output_specifier("frame.png", 0).is_err());
        assert!(format_output_specifier("", 0).is_err());
        assert!(format_output_specifier("frame-%%", 0).is_err());
        assert!(format_output_specifier("frame-%s.png", 0).is_err());
        assert!(format_output_specifier("frame-%q.png", 0).is_err());
        assert!(format_output_specifier("frame-%", 0).is_err());
        assert!(format_output_specifier("frame-%.png", 0).is_err());
        assert!(format_output_specifier("frame-%#d.png", 0).is_err());
        assert!(format_output_specifier("frame-%d-%d.png", 0).is_err());
        assert!(format_output_specifier("frame-%02.1d.png", 0).is_err());
    }

    #[test]
    fn bgcolor_defaults_and_validates() {
        assert_eq!(resolve_bgcolor(None).unwrap(), Some([0, 0, 0, 0]));
        assert_eq!(
            resolve_bgcolor(Some(&[255, 0, 10, 20])).unwrap(),
            Some([255, 0, 10, 20])
        );
        assert!(resolve_bgcolor(Some(&[256, 0, 0, 0])).is_err());
        assert!(resolve_bgcolor(Some(&[-1, 0, 0, 0])).is_err());
        assert!(resolve_bgcolor(Some(&[1, 2, 3])).is_err());
    }

    #[test]
    fn extras_errors_use_expected_messages() {
        for raw in ["{not json", "nope", "5", "[1]", "null", "true", "\"str\""] {
            let error = parse_cli_extras(Some(raw)).unwrap_err();
            assert_eq!(error.exit_code(), 2);
            assert_eq!(error.message(), Some("extras must be a valid JSON string"));
        }

        let error = parse_cli_extras(Some(r#"{"bogus": 1}"#)).unwrap_err();
        assert_eq!(error.exit_code(), 2);
        assert!(error.message().unwrap().contains("Unsupported extras"));

        let error = parse_cli_extras(Some(r#"{"model_path": 5}"#)).unwrap_err();
        assert_eq!(error.exit_code(), 2);
        assert!(error.message().unwrap().contains("must be a string"));

        assert!(parse_cli_extras(Some("")).is_ok());
        assert!(parse_cli_extras(None).is_ok());
        assert!(parse_cli_extras(Some(r#"{"putalpha": true}"#)).is_ok());
    }

    #[test]
    fn build_options_maps_extras_and_flags() {
        let processing = ProcessingArgs {
            alpha_matting: true,
            alpha_matting_foreground_threshold: 200,
            alpha_matting_background_threshold: 20,
            alpha_matting_erode_size: 5,
            only_mask: true,
            post_process_mask: true,
            decontaminate: true,
            vitmatte: true,
            bgcolor: Some(vec![1, 2, 3, 4]),
        };
        let extras = r#"{"putalpha": true, "vitmatte_model": "base-distinctions-646", "sam_quant": true, "sam_model": "sam_vit_b_01ec64", "cc": "upper"}"#;
        let (session, predict, remove) =
            build_session_options("u2net_custom", Some(extras), &processing).unwrap();

        assert!(session.sam_quant);
        assert_eq!(session.sam_model.as_deref(), Some("sam_vit_b_01ec64"));
        assert_eq!(predict.cc.as_deref(), Some("upper"));
        assert_eq!(
            predict.vitmatte_model.as_deref(),
            Some("base-distinctions-646")
        );
        assert_eq!(
            remove.vitmatte_model.as_deref(),
            Some("base-distinctions-646")
        );
        assert_eq!(remove.predict.cc.as_deref(), Some("upper"));
        assert!(remove.putalpha);
        assert!(remove.alpha_matting);
        assert_eq!(remove.alpha_matting_foreground_threshold, 200);
        assert_eq!(remove.alpha_matting_background_threshold, 20);
        assert_eq!(remove.alpha_matting_erode_size, 5);
        assert!(remove.only_mask);
        assert!(remove.post_process_mask);
        assert!(remove.decontaminate);
        assert!(remove.vitmatte);
        assert_eq!(remove.bgcolor, Some([1, 2, 3, 4]));

        let error = build_session_options("u2net_custom", Some("{bad"), &processing).unwrap_err();
        assert_eq!(error.exit_code(), 2);
        assert_eq!(error.message(), Some("extras must be a valid JSON string"));

        let error =
            build_session_options("not-a-model", None, &ProcessingArgs::default()).unwrap_err();
        assert_eq!(error.exit_code(), 2);
        assert!(error.message().unwrap().contains("Choose from:"));
    }

    #[test]
    fn legacy_flags_are_translated_only_before_double_dash() {
        let args = vec![
            OsString::from("rembg"),
            OsString::from("b"),
            OsString::from("-af"),
            OsString::from("200"),
            OsString::from("-om"),
            OsString::from("-bgc"),
            OsString::from("1"),
            OsString::from("2"),
            OsString::from("3"),
            OsString::from("4"),
            OsString::from("--"),
            OsString::from("-om"),
        ];
        let translated = translate_legacy_flags(args);
        assert_eq!(translated[2], "--alpha-matting-foreground-threshold");
        assert_eq!(translated[4], "--only-mask");
        assert_eq!(translated[5], "--bgcolor");
        assert_eq!(translated[11], "-om");
    }
}
