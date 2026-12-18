//! `rembg p` — process a folder of images, optionally watching for new files.
//!
//! This module is intentionally self-contained (it does not depend on the
//! shared CLI helpers) so it can be wired into `commands/mod.rs` and
//! `main.rs` independently. The integration owner should register `PArgs` as
//! a subcommand and call [`run`], printing `Error: {message}` to stderr and
//! exiting with `code` when it returns `Err(CliFailure)`.
//!
//! Python's `click` accepts multi-character short options (`-af`, `-ab`,
//! `-ae`, `-om`, `-ppm`, `-dc`, `-vm`, `-bgc`). `clap` only supports
//! single-character short options, so `main.rs` should normalize those flags
//! to their long forms before parsing (or users can pass the long forms
//! directly). This module also accepts `--af`/`--ab`/`--ae`/`--om`/`--ppm`/
//! `--dc`/`--vm`/`--bgc` as hidden long aliases so a simple `-` -> `--`
//! normalization works as well.

use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use clap::Args;
use rembg_core::{PredictOptions, RemoveOptions, Session, SessionOptions};

/// Failure returned by [`run`] and the option-building helpers.
///
/// `main` is expected to print `Error: {message}` to stderr and exit with
/// `code` (2 for usage/validation errors, 1 for runtime failures/aborts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliFailure {
    pub code: i32,
    pub message: String,
}

impl CliFailure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CliFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliFailure {}

/// Options parsed by `clap` for the `p` subcommand.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct PArgs {
    /// model name
    #[arg(short = 'm', long = "model", default_value = "bria-rmbg")]
    pub model: String,

    /// use alpha matting
    #[arg(short = 'a', long = "alpha-matting")]
    pub alpha_matting: bool,

    /// trimap fg threshold
    #[arg(
        long = "alpha-matting-foreground-threshold",
        alias = "af",
        default_value_t = 240
    )]
    pub alpha_matting_foreground_threshold: i32,

    /// trimap bg threshold
    #[arg(
        long = "alpha-matting-background-threshold",
        alias = "ab",
        default_value_t = 10
    )]
    pub alpha_matting_background_threshold: i32,

    /// erode size
    #[arg(long = "alpha-matting-erode-size", alias = "ae", default_value_t = 10)]
    pub alpha_matting_erode_size: i32,

    /// output only the mask
    #[arg(long = "only-mask", alias = "om")]
    pub only_mask: bool,

    /// post process the mask
    #[arg(long = "post-process-mask", alias = "ppm")]
    pub post_process_mask: bool,

    /// remove the background color fringing left on soft edges
    #[arg(long = "decontaminate", alias = "dc")]
    pub decontaminate: bool,

    /// refine the edges with `ViTMatte`, recovering more fine detail than -a
    #[arg(long = "vitmatte", alias = "vm")]
    pub vitmatte: bool,

    /// watches a folder for changes
    #[arg(short = 'w', long = "watch")]
    pub watch: bool,

    /// delete input file after processing
    #[arg(short = 'd', long = "delete_input", visible_alias = "delete-input")]
    pub delete_input: bool,

    /// proceed without confirming for models that bill per image
    #[arg(long = "accept-usage-cost")]
    pub accept_usage_cost: bool,

    /// Background color (R G B A) to replace the removed background with
    #[arg(
        long = "bgcolor",
        alias = "bgc",
        num_args = 4,
        value_names = ["R", "G", "B", "A"],
        default_values = ["0", "0", "0", "0"],
        allow_negative_numbers = true
    )]
    pub bgcolor: Vec<i32>,

    /// Extra options as a JSON object
    #[arg(short = 'x', long = "extras")]
    pub extras: Option<String>,

    /// input folder
    #[arg(value_name = "INPUT")]
    pub input: PathBuf,

    /// output folder
    #[arg(value_name = "OUTPUT")]
    pub output: PathBuf,
}

/// Alias matching the naming convention used by the other subcommands.
pub type PCommand = PArgs;

impl PArgs {
    /// Convenience wrapper for `main` wiring; equivalent to [`run`].
    pub fn run(&self) -> Result<(), CliFailure> {
        run(self.clone())
    }
}

/// Session and removal options built from flags and `--extras`.
#[derive(Debug, Clone)]
pub struct BatchOptions {
    pub session: SessionOptions,
    pub remove: RemoveOptions,
}

/// Run the `p` subcommand using the real process stdio.
///
/// Per-file errors are printed to stdout and do not fail the command; only
/// usage/validation errors, session construction failures, usage-cost
/// refusals and watcher failures return `Err`.
pub fn run(args: PArgs) -> Result<(), CliFailure> {
    let stdin = std::io::stdin();
    let interactive = stdin.is_terminal();
    let mut out = std::io::stdout().lock();
    let mut err = std::io::stderr().lock();
    let mut input = stdin.lock();
    run_with_io(args, &mut out, &mut err, interactive, &mut input)
}

/// Core implementation with injectable stdio for unit tests.
fn run_with_io(
    args: PArgs,
    out: &mut dyn Write,
    err: &mut dyn Write,
    interactive: bool,
    input: &mut dyn BufRead,
) -> Result<(), CliFailure> {
    validate_paths(&args)?;

    // Extras/model/bgcolor validation happens before any session is loaded or
    // anything on disk is created or deleted.
    let options = parse_extras_and_build_options(&args)?;

    let session = rembg_core::new_session(&args.model, &options.session).map_err(|error| {
        CliFailure::new(
            1,
            format!(
                "failed to create session for model '{}': {error}",
                args.model
            ),
        )
    })?;

    let inputs = collect_inputs(&args.input);

    if rembg_core::model_has_usage_cost(&args.model) {
        confirm_usage_cost(
            &args.model,
            &inputs,
            &args.output,
            args.watch,
            args.accept_usage_cost,
            interactive,
            input,
            err,
        )?;
    }

    for each_input in &inputs {
        if each_input.is_dir() {
            continue;
        }
        process_file(
            each_input,
            &args.output,
            session.as_ref(),
            &options.remove,
            args.watch,
            args.delete_input,
            out,
        );
    }

    if args.watch {
        watch_directory(
            &args.input,
            &args.output,
            session.as_ref(),
            &options.remove,
            args.delete_input,
            out,
        )?;
    }

    Ok(())
}

fn validate_paths(args: &PArgs) -> Result<(), CliFailure> {
    if !args.input.exists() {
        return Err(CliFailure::new(
            2,
            format!(
                "Invalid value for 'INPUT': Directory '{}' does not exist.",
                args.input.display()
            ),
        ));
    }
    if !args.input.is_dir() {
        return Err(CliFailure::new(
            2,
            format!(
                "Invalid value for 'INPUT': '{}' is not a directory.",
                args.input.display()
            ),
        ));
    }
    if args.output.exists() && !args.output.is_dir() {
        return Err(CliFailure::new(
            2,
            format!(
                "Invalid value for 'OUTPUT': '{}' is not a directory.",
                args.output.display()
            ),
        ));
    }
    Ok(())
}

/// Parse `--extras` and map CLI flags into session/removal options.
///
/// Returns exit-code-2 failures for malformed or unsupported extras, an
/// unknown model name and an invalid `--bgcolor`.
pub fn parse_extras_and_build_options(args: &PArgs) -> Result<BatchOptions, CliFailure> {
    if !rembg_core::model_names().contains(&args.model.as_str()) {
        return Err(CliFailure::new(
            2,
            format!(
                "Unknown model '{}'. Available models: {}.",
                args.model,
                rembg_core::model_names().join(", ")
            ),
        ));
    }

    let parsed = rembg_core::parse_extras(args.extras.as_deref()).map_err(|error| {
        let message = match error {
            rembg_core::RembgError::Extras(message) => {
                if message == "extras must be valid JSON."
                    || message == "extras must be a JSON object."
                {
                    "extras must be a valid JSON string".to_string()
                } else {
                    message
                }
            }
            other => other.to_string(),
        };
        CliFailure::new(2, message)
    })?;

    let bgcolor = parse_bgcolor_args(&args.bgcolor)?;
    let predict: PredictOptions = parsed.predict;
    let remove = RemoveOptions {
        alpha_matting: args.alpha_matting,
        alpha_matting_foreground_threshold: args.alpha_matting_foreground_threshold,
        alpha_matting_background_threshold: args.alpha_matting_background_threshold,
        alpha_matting_erode_size: args.alpha_matting_erode_size,
        only_mask: args.only_mask,
        post_process_mask: args.post_process_mask,
        decontaminate: args.decontaminate,
        vitmatte: args.vitmatte,
        vitmatte_model: predict.vitmatte_model.clone(),
        bgcolor: Some(bgcolor),
        putalpha: parsed.putalpha,
        predict,
    };

    Ok(BatchOptions {
        session: parsed.session,
        remove,
    })
}

fn parse_bgcolor_args(values: &[i32]) -> Result<[u8; 4], CliFailure> {
    if values.len() != 4 {
        return Err(CliFailure::new(
            2,
            "bgcolor must have 4 values between 0 and 255.",
        ));
    }
    let mut rgba = [0u8; 4];
    for (slot, &value) in rgba.iter_mut().zip(values) {
        if !(0..=255).contains(&value) {
            return Err(CliFailure::new(
                2,
                "bgcolor must have 4 values between 0 and 255.",
            ));
        }
        *slot = value as u8;
    }
    Ok(rgba)
}

/// Whether `path` is an image recognized by its header.
///
/// Mirrors Python's `_is_image`: missing, unreadable and unrecognized files
/// return false, while decoding-limit errors (decompression bombs) count as
/// images so that `remove` reports them instead of silently skipping them.
pub fn is_image(path: &Path) -> bool {
    let Ok(mut reader) =
        image::ImageReader::open(path).and_then(image::ImageReader::with_guessed_format)
    else {
        return false;
    };

    // TGA has no magic signature. Pillow identifies it heuristically even
    // without a file extension, so try TGA when content sniffing failed and
    // the extension did not provide a format either.
    if reader.format().is_none() {
        reader.set_format(image::ImageFormat::Tga);
    }

    match reader.into_dimensions() {
        Ok(_) => true,
        Err(image::ImageError::Limits(_)) => true,
        Err(_) => false,
    }
}

/// Count inputs that would actually reach the model.
///
/// Mirrors the skips in processing: directories, non-images and inputs whose
/// output already exists are never sent, so counting the raw file list would
/// overstate the cost.
pub fn billable_count(inputs: &[PathBuf], output: &Path) -> usize {
    let mut count = 0;
    for each_input in inputs {
        if each_input.is_dir() {
            continue;
        }
        if !is_image(each_input) {
            continue;
        }
        let Some(file_name) = each_input.file_name() else {
            continue;
        };
        if output.join(file_name).with_extension("png").exists() {
            continue;
        }
        count += 1;
    }
    count
}

#[allow(clippy::too_many_arguments)]
fn confirm_usage_cost(
    model: &str,
    inputs: &[PathBuf],
    output: &Path,
    watch: bool,
    accept_usage_cost: bool,
    interactive: bool,
    input: &mut dyn BufRead,
    err: &mut dyn Write,
) -> Result<(), CliFailure> {
    if watch {
        let _ = writeln!(
            err,
            "Warning: '{model}' bills per image and --watch has no fixed end. Every file added to the folder will be sent and charged."
        );
        let _ = err.flush();
    } else {
        let count = billable_count(inputs, output);
        if count == 0 {
            return Ok(());
        }
        let plural = if count == 1 { "" } else { "s" };
        let _ = writeln!(
            err,
            "Warning: '{model}' bills per image. This run will send {count} image{plural} to a remote service."
        );
        let _ = err.flush();
    }

    if accept_usage_cost {
        return Ok(());
    }

    if !interactive {
        let _ = writeln!(
            err,
            "Refusing to run unattended. Pass --accept-usage-cost to proceed."
        );
        let _ = err.flush();
        return Err(CliFailure::new(1, "Aborted!"));
    }

    let _ = write!(err, "Continue? [y/N] ");
    let _ = err.flush();
    let mut answer = String::new();
    let accepted = match input.read_line(&mut answer) {
        Ok(_) => matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        Err(_) => false,
    };
    if accepted {
        Ok(())
    } else {
        Err(CliFailure::new(1, "Aborted!"))
    }
}

/// Recursively collect every entry under `root`, sorted deterministically.
fn collect_inputs(root: &Path) -> Vec<PathBuf> {
    let mut inputs = Vec::new();
    walk_dir(root, &mut inputs);
    inputs.sort();
    inputs
}

fn walk_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() {
            // Do not follow symlinked files or directories (avoids cycles and
            // reading outside the watched input tree).
            continue;
        }
        out.push(path.clone());
        if metadata.file_type().is_dir() {
            walk_dir(&path, out);
        }
    }
}

/// Decode and remove the background from input bytes.
///
/// `rembg_core::remove_bytes` only sniffs formats by magic bytes, so TGA (which
/// has no signature) fails there with "could not identify image format". The
/// `p` command knows the file was accepted by [`is_image`], so fall back to an
/// explicit TGA decode in that case.
fn remove_input_bytes(
    data: &[u8],
    session: &dyn Session,
    options: &RemoveOptions,
) -> rembg_core::Result<Vec<u8>> {
    match rembg_core::remove_bytes(data, session, options) {
        Ok(bytes) => Ok(bytes),
        Err(error) => {
            let unidentified = matches!(
                &error,
                rembg_core::RembgError::InvalidInput(message)
                    if message.contains("could not identify image format")
            );
            if !unidentified {
                return Err(error);
            }
            let mut reader = image::ImageReader::new(std::io::Cursor::new(data));
            reader.set_format(image::ImageFormat::Tga);
            let image = reader.decode().map_err(rembg_core::RembgError::Image)?;
            rembg_core::remove_to_png(&image, session, options)
        }
    }
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(path),
            Err(_) => path.to_path_buf(),
        }
    }
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Atomically replace `path` with `bytes` via a temporary file in the same
/// directory. On failure the temporary file is removed and any existing
/// destination is left untouched.
fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "output path has no file name",
        )
    })?;

    let mut last_exists_error = None;
    let mut created = None;
    for _ in 0..100 {
        let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut temp_name = std::ffi::OsString::from(".");
        temp_name.push(file_name);
        temp_name.push(format!(".{}.{}.tmp", std::process::id(), counter));
        let candidate = parent.join(temp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_exists_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    let Some((temp_path, mut file)) = created else {
        return Err(last_exists_error.unwrap_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "could not create temporary output file",
            )
        }));
    };

    let write_result = file.write_all(bytes).and_then(|_| file.flush());
    drop(file);
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temp_path);
        return Err(error);
    }
    if let Err(error) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(error);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProcessOutcome {
    Ignored,
    Skipped,
    Processed,
    Failed,
}

fn input_is_newer_than_output(input: &Path, output: &Path) -> bool {
    let input_modified = std::fs::metadata(input).and_then(|metadata| metadata.modified());
    let output_modified = std::fs::metadata(output).and_then(|metadata| metadata.modified());
    match (input_modified, output_modified) {
        (Ok(input_time), Ok(output_time)) => input_time > output_time,
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn process_file_attempt(
    input: &Path,
    output_dir: &Path,
    session: &dyn Session,
    options: &RemoveOptions,
    watch: bool,
    delete_input: bool,
    out: &mut dyn Write,
) -> Result<ProcessOutcome, String> {
    if !is_image(input) {
        return Ok(ProcessOutcome::Ignored);
    }

    let Some(file_name) = input.file_name() else {
        return Ok(ProcessOutcome::Ignored);
    };
    let each_output = output_dir.join(file_name).with_extension("png");

    if let Some(parent) = each_output.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }

    let should_process = if !each_output.exists() {
        true
    } else if watch {
        input_is_newer_than_output(input, &each_output)
    } else {
        false
    };

    if should_process {
        let bytes = std::fs::read(input).map_err(|error| error.to_string())?;
        let cutout =
            remove_input_bytes(&bytes, session, options).map_err(|error| error.to_string())?;
        write_file_atomic(&each_output, &cutout).map_err(|error| error.to_string())?;

        if watch {
            let _ = writeln!(
                out,
                "processed: {} -> {}",
                absolute_path(input).display(),
                absolute_path(&each_output).display()
            );
        }

        if delete_input && let Err(error) = std::fs::remove_file(input) {
            let _ = writeln!(out, "{error}");
        }
        let _ = out.flush();
        Ok(ProcessOutcome::Processed)
    } else if delete_input {
        let _ = writeln!(
            out,
            "skipped: {} -> {} already exists, input kept",
            absolute_path(input).display(),
            absolute_path(&each_output).display()
        );
        let _ = out.flush();
        Ok(ProcessOutcome::Skipped)
    } else {
        Ok(ProcessOutcome::Skipped)
    }
}

#[allow(clippy::too_many_arguments)]
fn process_file(
    input: &Path,
    output_dir: &Path,
    session: &dyn Session,
    options: &RemoveOptions,
    watch: bool,
    delete_input: bool,
    out: &mut dyn Write,
) -> ProcessOutcome {
    match process_file_attempt(
        input,
        output_dir,
        session,
        options,
        watch,
        delete_input,
        out,
    ) {
        Ok(outcome) => outcome,
        Err(message) => {
            let _ = writeln!(out, "{message}");
            let _ = out.flush();
            ProcessOutcome::Failed
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EventAction {
    Ignore,
    ProcessAll,
    ProcessLast,
}

fn classify_event(kind: notify::EventKind) -> EventAction {
    use notify::EventKind;
    use notify::event::{ModifyKind, RenameMode};

    match kind {
        EventKind::Create(_) => EventAction::ProcessAll,
        EventKind::Modify(ModifyKind::Data(_) | ModifyKind::Any | ModifyKind::Other) => {
            EventAction::ProcessAll
        }
        EventKind::Modify(ModifyKind::Name(RenameMode::To)) => EventAction::ProcessAll,
        EventKind::Modify(ModifyKind::Name(RenameMode::Both)) => EventAction::ProcessLast,
        EventKind::Modify(ModifyKind::Name(RenameMode::Any | RenameMode::Other)) => {
            EventAction::ProcessAll
        }
        EventKind::Modify(ModifyKind::Name(RenameMode::From)) => EventAction::Ignore,
        EventKind::Modify(ModifyKind::Metadata(_)) => EventAction::Ignore,
        EventKind::Access(_) | EventKind::Remove(_) => EventAction::Ignore,
        EventKind::Any | EventKind::Other => EventAction::ProcessAll,
    }
}

fn is_direct_child(path: &Path, input_dir: &Path) -> bool {
    if path == input_dir {
        return false;
    }
    if path.parent() == Some(input_dir) {
        return true;
    }
    let Ok(root) = std::fs::canonicalize(input_dir) else {
        return false;
    };
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(parent) = std::fs::canonicalize(parent) else {
        return false;
    };
    parent == root
}

fn remove_stop_file(path: &Path) {
    for attempt in 0..10 {
        let _ = std::fs::remove_file(path);
        if !path.exists() && attempt >= 2 {
            return;
        }
        // Give a concurrent writer a moment to settle, then remove again.
        std::thread::sleep(Duration::from_millis(10));
        if !path.exists() && attempt >= 2 {
            return;
        }
    }
    let _ = std::fs::remove_file(path);
}

const WATCH_CHANNEL_CAPACITY: usize = 256;
const WATCH_STABILITY_ATTEMPTS: usize = 4;
const WATCH_STABILITY_DELAY: Duration = Duration::from_millis(15);
const WATCH_PROCESS_ATTEMPTS: usize = 3;
const WATCH_RETRY_DELAY: Duration = Duration::from_millis(25);

fn regular_file_signature(path: &Path) -> Option<(u64, Option<SystemTime>)> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.file_type().is_file() {
        return None;
    }
    Some((metadata.len(), metadata.modified().ok()))
}

/// Wait briefly until a file's size and mtime stop changing. Returns false if
/// the path disappears, becomes a directory/symlink, or is otherwise not a
/// regular file.
fn wait_for_stable_file(path: &Path) -> bool {
    let Some(mut previous) = regular_file_signature(path) else {
        return false;
    };
    for _ in 0..WATCH_STABILITY_ATTEMPTS {
        std::thread::sleep(WATCH_STABILITY_DELAY);
        let Some(current) = regular_file_signature(path) else {
            return false;
        };
        if current == previous {
            return true;
        }
        previous = current;
    }
    // Still changing after the bounded wait: make one processing attempt; the
    // retry loop below handles a transient decode/read error without hanging.
    true
}

fn process_watched_file(
    path: &Path,
    output_dir: &Path,
    session: &dyn Session,
    options: &RemoveOptions,
    delete_input: bool,
    out: &mut dyn Write,
) {
    if !wait_for_stable_file(path) {
        return;
    }
    let mut last_error = None;
    for attempt in 0..WATCH_PROCESS_ATTEMPTS {
        match process_file_attempt(path, output_dir, session, options, true, delete_input, out) {
            Ok(_) => return,
            Err(message) => {
                last_error = Some(message);
                if attempt + 1 < WATCH_PROCESS_ATTEMPTS {
                    std::thread::sleep(WATCH_RETRY_DELAY);
                    if !wait_for_stable_file(path) {
                        break;
                    }
                }
            }
        }
    }
    if let Some(message) = last_error {
        let _ = writeln!(out, "{message}");
        let _ = out.flush();
    }
}

fn watch_directory(
    input_dir: &Path,
    output_dir: &Path,
    session: &dyn Session,
    options: &RemoveOptions,
    delete_input: bool,
    out: &mut dyn Write,
) -> Result<(), CliFailure> {
    use notify::Watcher;

    // Bounded queue: a burst of filesystem events must never grow memory
    // without limit or block the watcher callback thread.
    let (tx, rx) =
        std::sync::mpsc::sync_channel::<notify::Result<notify::Event>>(WATCH_CHANNEL_CAPACITY);
    let mut watcher = notify::recommended_watcher(move |result: notify::Result<notify::Event>| {
        // Drop events when the queue is full instead of blocking.
        let _ = tx.try_send(result);
    })
    .map_err(|error| CliFailure::new(1, format!("failed to create file watcher: {error}")))?;

    watcher
        .watch(input_dir, notify::RecursiveMode::NonRecursive)
        .map_err(|error| {
            CliFailure::new(
                1,
                format!("failed to watch '{}': {error}", input_dir.display()),
            )
        })?;

    loop {
        let result = match rx.recv() {
            Ok(result) => result,
            Err(_) => break,
        };
        let event = match result {
            Ok(event) => event,
            Err(error) => {
                drop(watcher);
                return Err(CliFailure::new(1, format!("file watcher error: {error}")));
            }
        };

        let action = classify_event(event.kind);
        let paths: Vec<PathBuf> = match action {
            EventAction::Ignore => continue,
            EventAction::ProcessAll => event.paths,
            EventAction::ProcessLast => event.paths.into_iter().last().into_iter().collect(),
        };

        for path in paths {
            if !is_direct_child(&path, input_dir) {
                continue;
            }
            let Ok(metadata) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
                continue;
            }
            if path.file_name() == Some(OsStr::new("stop.txt")) {
                remove_stop_file(&path);
                let _ = out.flush();
                drop(watcher);
                remove_stop_file(&path);
                return Ok(());
            }
            process_watched_file(&path, output_dir, session, options, delete_input, out);
        }
    }

    drop(watcher);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::Mutex;
    use std::time::Instant;

    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    fn fixture_path(relative: &str) -> PathBuf {
        repo_root().join("tests").join("fixtures").join(relative)
    }

    fn write_test_image(path: &Path, format: ImageFormat) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(8, 8, Rgb([255, 0, 0])));
        image.save_with_format(path, format).expect("save image");
    }

    fn base_args(input: &Path, output: &Path) -> PArgs {
        PArgs {
            model: "bria-rmbg".to_string(),
            alpha_matting: false,
            alpha_matting_foreground_threshold: 240,
            alpha_matting_background_threshold: 10,
            alpha_matting_erode_size: 10,
            only_mask: false,
            post_process_mask: false,
            decontaminate: false,
            vitmatte: false,
            watch: false,
            delete_input: false,
            accept_usage_cost: false,
            bgcolor: vec![0, 0, 0, 0],
            extras: None,
            input: input.to_path_buf(),
            output: output.to_path_buf(),
        }
    }

    fn model_path_json(model_path: &Path) -> String {
        serde_json::json!({ "model_path": model_path.to_string_lossy() }).to_string()
    }

    fn with_tiny_home<T>(body: impl FnOnce(&Path, &Path) -> T) -> T {
        let _guard = ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        let model_path = home.join("models").join("custom").join("tiny.onnx");
        std::fs::create_dir_all(model_path.parent().expect("parent")).expect("create model dir");
        std::fs::copy(fixture_path("onnx/tiny_u2net.onnx"), &model_path).expect("copy tiny model");
        temp_env::with_vars(
            [
                ("REMBG_HOME", Some(home.as_os_str())),
                ("U2NET_HOME", Some(OsStr::new(""))),
                ("XDG_DATA_HOME", Some(OsStr::new(""))),
                ("MODEL_CHECKSUM_DISABLED", None),
            ],
            || body(&home, &model_path),
        )
    }

    fn run_with_io_capture(args: PArgs) -> (Result<(), CliFailure>, Vec<u8>, Vec<u8>) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        let result = run_with_io(args, &mut out, &mut err, false, &mut stdin);
        (result, out, err)
    }

    fn wait_until(mut condition: impl FnMut() -> bool, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if condition() {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    #[derive(clap::Parser)]
    struct ParserForTests {
        #[command(subcommand)]
        command: PCommandForTests,
    }

    #[derive(clap::Subcommand)]
    enum PCommandForTests {
        P(PArgs),
    }

    fn parse_p(argv: &[&str]) -> PArgs {
        let cli = <ParserForTests as clap::Parser>::try_parse_from(argv).expect("parse args");
        let PCommandForTests::P(args) = cli.command;
        args
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                if crc & 1 != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let mut crc_input = kind.to_vec();
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        out
    }

    fn huge_png_header() -> Vec<u8> {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&4_000_000_000u32.to_be_bytes());
        ihdr.extend_from_slice(&4_000_000_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn clap_parses_defaults_and_flags() {
        let defaults = parse_p(&["rembg", "p", "in", "out"]);
        assert_eq!(defaults.model, "bria-rmbg");
        assert!(!defaults.alpha_matting);
        assert_eq!(defaults.alpha_matting_foreground_threshold, 240);
        assert_eq!(defaults.alpha_matting_background_threshold, 10);
        assert_eq!(defaults.alpha_matting_erode_size, 10);
        assert!(!defaults.only_mask);
        assert!(!defaults.post_process_mask);
        assert!(!defaults.decontaminate);
        assert!(!defaults.vitmatte);
        assert!(!defaults.watch);
        assert!(!defaults.delete_input);
        assert!(!defaults.accept_usage_cost);
        assert_eq!(defaults.bgcolor, vec![0, 0, 0, 0]);
        assert_eq!(defaults.extras, None);
        assert_eq!(defaults.input, PathBuf::from("in"));
        assert_eq!(defaults.output, PathBuf::from("out"));

        let parsed = parse_p(&[
            "rembg",
            "p",
            "-m",
            "u2netp",
            "-a",
            "--alpha-matting-foreground-threshold",
            "200",
            "--alpha-matting-background-threshold",
            "30",
            "--alpha-matting-erode-size",
            "7",
            "--only-mask",
            "--post-process-mask",
            "--decontaminate",
            "--vitmatte",
            "-w",
            "--delete-input",
            "--accept-usage-cost",
            "--bgcolor",
            "1",
            "2",
            "3",
            "4",
            "-x",
            r#"{"putalpha":true}"#,
            "in",
            "out",
        ]);
        assert_eq!(parsed.model, "u2netp");
        assert!(parsed.alpha_matting);
        assert_eq!(parsed.alpha_matting_foreground_threshold, 200);
        assert_eq!(parsed.alpha_matting_background_threshold, 30);
        assert_eq!(parsed.alpha_matting_erode_size, 7);
        assert!(parsed.only_mask);
        assert!(parsed.post_process_mask);
        assert!(parsed.decontaminate);
        assert!(parsed.vitmatte);
        assert!(parsed.watch);
        assert!(parsed.delete_input);
        assert!(parsed.accept_usage_cost);
        assert_eq!(parsed.bgcolor, vec![1, 2, 3, 4]);
        assert_eq!(parsed.extras.as_deref(), Some(r#"{"putalpha":true}"#));

        let underscore = parse_p(&["rembg", "p", "-d", "in", "out"]);
        assert!(underscore.delete_input);
        let long_underscore = parse_p(&["rembg", "p", "--delete_input", "in", "out"]);
        assert!(long_underscore.delete_input);

        // Python-style short names without a dash are accepted as long
        // aliases (`main` normalizes `-af` to `--af`, etc. before clap).
        let aliases = parse_p(&[
            "rembg", "p", "--af", "201", "--ab", "31", "--ae", "8", "--om", "--ppm", "--dc",
            "--vm", "--bgc", "9", "8", "7", "6", "in", "out",
        ]);
        assert_eq!(aliases.alpha_matting_foreground_threshold, 201);
        assert_eq!(aliases.alpha_matting_background_threshold, 31);
        assert_eq!(aliases.alpha_matting_erode_size, 8);
        assert!(aliases.only_mask);
        assert!(aliases.post_process_mask);
        assert!(aliases.decontaminate);
        assert!(aliases.vitmatte);
        assert_eq!(aliases.bgcolor, vec![9, 8, 7, 6]);
    }

    #[test]
    fn parse_extras_and_flags_map_to_options() {
        let args = base_args(Path::new("in"), Path::new("out"));
        let options = parse_extras_and_build_options(&args).expect("default options");
        assert_eq!(options.session.model_path, None);
        assert_eq!(options.session.threads, None);
        assert_eq!(options.remove.bgcolor, Some([0, 0, 0, 0]));
        assert_eq!(options.remove.alpha_matting_foreground_threshold, 240);
        assert_eq!(options.remove.alpha_matting_background_threshold, 10);
        assert_eq!(options.remove.alpha_matting_erode_size, 10);
        assert!(!options.remove.alpha_matting);
        assert!(!options.remove.vitmatte);
        assert!(!options.remove.putalpha);

        let mut args = base_args(Path::new("in"), Path::new("out"));
        args.alpha_matting = true;
        args.alpha_matting_foreground_threshold = 100;
        args.alpha_matting_background_threshold = 20;
        args.alpha_matting_erode_size = 5;
        args.only_mask = true;
        args.post_process_mask = true;
        args.decontaminate = true;
        args.vitmatte = true;
        args.bgcolor = vec![1, 2, 3, 4];
        args.extras = Some(
            serde_json::json!({
                "model_path": "/tmp/model.onnx",
                "sam_model": "vit_b",
                "sam_quant": true,
                "api_key": "key",
                "model": "remote-model",
                "timeout": 1.5,
                "poll_timeout": 2.0,
                "sam_prompt": [{"type": "point", "data": [1, 2]}],
                "cc": "upper",
                "cloth_category": "lower",
                "vitmatte_model": "small",
                "putalpha": true
            })
            .to_string(),
        );
        let options = parse_extras_and_build_options(&args).expect("options");
        assert_eq!(
            options.session.model_path,
            Some(PathBuf::from("/tmp/model.onnx"))
        );
        assert_eq!(options.session.sam_model.as_deref(), Some("vit_b"));
        assert!(options.session.sam_quant);
        assert_eq!(options.session.api_key.as_deref(), Some("key"));
        assert_eq!(options.session.model.as_deref(), Some("remote-model"));
        assert_eq!(options.session.timeout, Some(1.5));
        assert_eq!(options.session.poll_timeout, Some(2.0));
        assert_eq!(options.session.threads, None);

        assert!(options.remove.alpha_matting);
        assert_eq!(options.remove.alpha_matting_foreground_threshold, 100);
        assert_eq!(options.remove.alpha_matting_background_threshold, 20);
        assert_eq!(options.remove.alpha_matting_erode_size, 5);
        assert!(options.remove.only_mask);
        assert!(options.remove.post_process_mask);
        assert!(options.remove.decontaminate);
        assert!(options.remove.vitmatte);
        assert_eq!(options.remove.bgcolor, Some([1, 2, 3, 4]));
        assert!(options.remove.putalpha);
        assert_eq!(options.remove.vitmatte_model.as_deref(), Some("small"));
        assert_eq!(
            options.remove.predict.vitmatte_model.as_deref(),
            Some("small")
        );
        assert_eq!(options.remove.predict.cc.as_deref(), Some("upper"));
        assert_eq!(
            options.remove.predict.cloth_category.as_deref(),
            Some("lower")
        );
        assert_eq!(
            options.remove.predict.sam_prompt,
            Some(serde_json::json!([{"type": "point", "data": [1, 2]}]))
        );
    }

    #[test]
    fn option_validation_rejects_bad_extras_model_and_bgcolor() {
        let mut args = base_args(Path::new("in"), Path::new("out"));
        for extras in ["{not json", "nope", "5", "[1]"] {
            args.extras = Some(extras.to_string());
            let failure = parse_extras_and_build_options(&args).unwrap_err();
            assert_eq!(failure.code, 2);
            assert!(
                failure
                    .message
                    .contains("extras must be a valid JSON string"),
                "{extras}: {}",
                failure.message
            );
        }

        args.extras = Some(r#"{"x":1}"#.to_string());
        let failure = parse_extras_and_build_options(&args).unwrap_err();
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("Unsupported extras: x"));
        assert!(failure.message.contains("Allowed:"));

        args.extras = Some(r#"{"putalpha":"yes"}"#.to_string());
        let failure = parse_extras_and_build_options(&args).unwrap_err();
        assert_eq!(failure.code, 2);
        assert!(
            failure
                .message
                .contains("extras.putalpha must be a boolean")
        );

        args.extras = None;
        args.model = "definitely-not-a-model".to_string();
        let failure = parse_extras_and_build_options(&args).unwrap_err();
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("Unknown model"));
        assert!(failure.message.contains("definitely-not-a-model"));
        assert!(failure.message.contains("Available models"));

        args.model = "bria-rmbg".to_string();
        args.bgcolor = vec![0, 0, 0, 300];
        let failure = parse_extras_and_build_options(&args).unwrap_err();
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("bgcolor"));
    }

    #[test]
    fn is_image_accepts_supported_formats_and_rejects_non_images() {
        let dir = tempfile::tempdir().expect("tempdir");
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::Tga,
            ImageFormat::Pnm,
        ] {
            let path = dir.path().join("picture");
            write_test_image(&path, format);
            assert!(is_image(&path), "format {format:?} should be recognized");
        }

        for (name, data) in [
            ("empty", b"".as_slice()),
            ("notes", b"just some notes".as_slice()),
            ("pdf", b"%PDF-1.7\n".as_slice()),
            ("broken", b"\xff\xd8\xff".as_slice()),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, data).expect("write");
            assert!(!is_image(&path), "{name} should not be an image");
        }

        assert!(!is_image(&dir.path().join("gone.png")));

        let huge = dir.path().join("huge.png");
        std::fs::write(&huge, huge_png_header()).expect("write huge png");
        assert!(is_image(&huge), "decompression bomb counts as an image");
    }

    #[test]
    fn billable_count_mirrors_processing_skips() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::create_dir_all(&input).expect("input dir");
        std::fs::create_dir_all(&output).expect("output dir");

        let counted = input.join("counted.png");
        write_test_image(&counted, ImageFormat::Png);
        let existing = input.join("existing.png");
        write_test_image(&existing, ImageFormat::Png);
        std::fs::write(output.join("existing.png"), b"earlier").expect("existing output");
        let notes = input.join("notes.txt");
        std::fs::write(&notes, b"not an image").expect("notes");
        let subdir = input.join("subdir");
        std::fs::create_dir_all(&subdir).expect("subdir");

        let inputs = vec![counted, existing, notes, subdir];
        assert_eq!(billable_count(&inputs, &output), 1);
        assert_eq!(billable_count(&[], &output), 0);
    }

    #[test]
    fn usage_cost_warning_refusal_and_confirmation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::create_dir_all(&input).expect("input dir");
        std::fs::create_dir_all(&output).expect("output dir");
        let one = input.join("one.png");
        write_test_image(&one, ImageFormat::Png);
        let two = input.join("two.png");
        write_test_image(&two, ImageFormat::Png);
        let notes = input.join("notes.txt");
        std::fs::write(&notes, b"notes").expect("notes");
        let subdir = input.join("sub");
        std::fs::create_dir_all(&subdir).expect("subdir");

        // One image is already processed.
        std::fs::write(output.join("two.png"), b"existing").expect("existing");
        let inputs = vec![one, two, notes, subdir];

        // Non-interactive, not accepted: warn and refuse.
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        let failure = confirm_usage_cost(
            "withoutbg",
            &inputs,
            &output,
            false,
            false,
            false,
            &mut stdin,
            &mut err,
        )
        .unwrap_err();
        assert_eq!(failure.code, 1);
        let err_text = String::from_utf8_lossy(&err);
        assert!(err_text.contains(
            "Warning: 'withoutbg' bills per image. This run will send 1 image to a remote service."
        ));
        assert!(
            err_text.contains("Refusing to run unattended. Pass --accept-usage-cost to proceed.")
        );

        // Accepted: warn but proceed.
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        confirm_usage_cost(
            "withoutbg",
            &inputs,
            &output,
            false,
            true,
            false,
            &mut stdin,
            &mut err,
        )
        .expect("accepted");
        assert!(String::from_utf8_lossy(&err).contains("1 image to a remote service"));

        // Two images: plural wording.
        std::fs::remove_file(output.join("two.png")).expect("remove existing");
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        let failure = confirm_usage_cost(
            "atlascloud",
            &inputs,
            &output,
            false,
            false,
            false,
            &mut stdin,
            &mut err,
        )
        .unwrap_err();
        assert_eq!(failure.code, 1);
        assert!(String::from_utf8_lossy(&err).contains(
            "Warning: 'atlascloud' bills per image. This run will send 2 images to a remote service."
        ));

        // Zero billable images: no warning, no refusal even unattended.
        std::fs::write(output.join("one.png"), b"existing").expect("existing one");
        std::fs::write(output.join("two.png"), b"existing two").expect("existing two");
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        confirm_usage_cost(
            "withoutbg",
            &inputs,
            &output,
            false,
            false,
            false,
            &mut stdin,
            &mut err,
        )
        .expect("nothing billable");
        assert!(
            err.is_empty(),
            "unexpected warning: {}",
            String::from_utf8_lossy(&err)
        );

        // Watch mode warning and refusal.
        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        let failure = confirm_usage_cost(
            "withoutbg",
            &[],
            &output,
            true,
            false,
            false,
            &mut stdin,
            &mut err,
        )
        .unwrap_err();
        assert_eq!(failure.code, 1);
        let err_text = String::from_utf8_lossy(&err);
        assert!(err_text.contains(
            "Warning: 'withoutbg' bills per image and --watch has no fixed end. Every file added to the folder will be sent and charged."
        ));
        assert!(
            err_text.contains("Refusing to run unattended. Pass --accept-usage-cost to proceed.")
        );

        let mut err = Vec::new();
        let mut stdin = Cursor::new(Vec::new());
        confirm_usage_cost(
            "withoutbg",
            &[],
            &output,
            true,
            true,
            false,
            &mut stdin,
            &mut err,
        )
        .expect("watch accepted");
        assert!(String::from_utf8_lossy(&err).contains("--watch has no fixed end"));

        // Interactive confirmation: y/yes proceed, anything else aborts.
        for answer in ["y\n", "yes\n", "Y\n"] {
            let mut err = Vec::new();
            let mut stdin = Cursor::new(answer.as_bytes().to_vec());
            confirm_usage_cost(
                "withoutbg",
                &inputs,
                &output,
                true,
                false,
                true,
                &mut stdin,
                &mut err,
            )
            .unwrap_or_else(|failure| panic!("{answer:?} should proceed: {failure}"));
            assert!(String::from_utf8_lossy(&err).contains("Continue? [y/N] "));
        }
        for answer in ["n\n", "maybe\n", ""] {
            let mut err = Vec::new();
            let mut stdin = Cursor::new(answer.as_bytes().to_vec());
            let failure = confirm_usage_cost(
                "withoutbg",
                &inputs,
                &output,
                true,
                false,
                true,
                &mut stdin,
                &mut err,
            )
            .unwrap_err();
            assert_eq!(failure.code, 1);
            assert!(String::from_utf8_lossy(&err).contains("Continue? [y/N] "));
        }
    }

    #[test]
    fn run_refuses_billable_batch_unattended_without_processing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::create_dir_all(&input).expect("input dir");
        write_test_image(&input.join("photo.png"), ImageFormat::Png);
        let mut args = base_args(&input, &output);
        args.model = "atlascloud".to_string();
        args.extras = Some(r#"{"api_key":"test-key"}"#.to_string());
        let (result, out, err) = run_with_io_capture(args);
        let failure = result.unwrap_err();
        assert_eq!(failure.code, 1);
        let err_text = String::from_utf8_lossy(&err);
        assert!(err_text.contains(
            "Warning: 'atlascloud' bills per image. This run will send 1 image to a remote service."
        ));
        assert!(
            err_text.contains("Refusing to run unattended. Pass --accept-usage-cost to proceed.")
        );
        assert!(out.is_empty());
        assert!(!output.exists());
        assert!(input.join("photo.png").exists());
    }

    #[test]
    fn run_rejects_invalid_extras_before_session_or_output() {
        for extras in ["{not json", "nope", "5", "[1]"] {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            write_test_image(&input.join("photo.jpg"), ImageFormat::Jpeg);
            let mut args = base_args(&input, &output);
            // u2net_custom needs model_path, so loading a session would fail
            // with a different exit code; extras must be rejected first.
            args.model = "u2net_custom".to_string();
            args.extras = Some(extras.to_string());
            args.delete_input = true;
            let (result, out, _err) = run_with_io_capture(args);
            let failure = result.unwrap_err();
            assert_eq!(failure.code, 2, "{extras}: {failure}");
            assert!(
                failure
                    .message
                    .contains("extras must be a valid JSON string"),
                "{extras}: {}",
                failure.message
            );
            assert!(out.is_empty());
            assert!(input.join("photo.jpg").exists());
            assert!(!output.exists());
        }
    }

    #[test]
    fn run_rejects_unknown_model_before_creating_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::create_dir_all(&input).expect("input dir");
        write_test_image(&input.join("photo.png"), ImageFormat::Png);
        let mut args = base_args(&input, &output);
        args.model = "not-a-real-model".to_string();
        let (result, _out, _err) = run_with_io_capture(args);
        let failure = result.unwrap_err();
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("Unknown model"));
        assert!(failure.message.contains("not-a-real-model"));
        assert!(!output.exists());
        assert!(input.join("photo.png").exists());
    }

    #[test]
    fn run_rejects_missing_input_and_file_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing");
        let output = dir.path().join("out");
        let args = base_args(&missing, &output);
        let (result, _out, _err) = run_with_io_capture(args);
        assert_eq!(result.unwrap_err().code, 2);

        let input = dir.path().join("in");
        std::fs::create_dir_all(&input).expect("input dir");
        let file_output = dir.path().join("out.txt");
        std::fs::write(&file_output, b"file").expect("write file");
        let args = base_args(&input, &file_output);
        let (result, _out, _err) = run_with_io_capture(args);
        assert_eq!(result.unwrap_err().code, 2);
    }

    #[test]
    fn valid_extras_reach_session_and_process_tiny_png() {
        with_tiny_home(|home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            std::fs::copy(fixture_path("tiny.png"), input.join("tiny.png")).expect("copy tiny");
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            let (result, out, _err) = run_with_io_capture(args);
            result.expect("process tiny png");

            let produced = output.join("tiny.png");
            assert!(produced.is_file());
            let decoded = image::open(&produced).expect("decode output");
            assert_eq!((decoded.width(), decoded.height()), (8, 8));
            assert_eq!(decoded.color(), image::ColorType::Rgba8);
            assert!(out.is_empty(), "no processed message without --watch");
            assert!(
                home.join("models")
                    .join("custom")
                    .join("tiny.onnx")
                    .is_file()
            );
        });
    }

    #[test]
    fn only_images_are_processed() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            write_test_image(&input.join("photo.tga"), ImageFormat::Tga);
            write_test_image(&input.join("photo2.ppm"), ImageFormat::Pnm);
            std::fs::write(input.join("notes.txt"), "not an image").expect("notes");
            std::fs::write(input.join("broken.jpg"), b"\xff\xd8\xff").expect("broken");
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            let (result, _out, _err) = run_with_io_capture(args);
            result.expect("process images");

            let mut names: Vec<String> = std::fs::read_dir(&output)
                .expect("output dir")
                .map(|entry| {
                    entry
                        .expect("entry")
                        .file_name()
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
            names.sort();
            assert_eq!(names, vec!["photo.png", "photo2.png"]);
            assert!(input.join("notes.txt").exists());
            assert!(input.join("broken.jpg").exists());
        });
    }

    #[test]
    fn delete_input_removes_processed_files() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            write_test_image(&input.join("photo.jpg"), ImageFormat::Jpeg);
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            args.delete_input = true;
            let (result, _out, _err) = run_with_io_capture(args);
            result.expect("process with delete_input");
            assert!(output.join("photo.png").is_file());
            assert!(!input.join("photo.jpg").exists());
        });
    }

    #[test]
    fn delete_input_keeps_files_whose_output_name_is_taken() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            write_test_image(&input.join("a").join("photo.jpg"), ImageFormat::Jpeg);
            write_test_image(&input.join("b").join("photo.jpg"), ImageFormat::Jpeg);
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            args.delete_input = true;
            let (result, out, _err) = run_with_io_capture(args);
            result.expect("process collisions");

            assert!(output.join("photo.png").is_file());
            assert!(!input.join("a").join("photo.jpg").exists());
            assert!(input.join("b").join("photo.jpg").exists());
            let out_text = String::from_utf8_lossy(&out);
            assert!(out_text.contains("input kept"), "{out_text}");
            assert!(out_text.contains("already exists"), "{out_text}");
            let produced = std::fs::read(output.join("photo.png")).expect("read output");
            let kept = std::fs::read(input.join("b").join("photo.jpg")).expect("read kept");
            assert_ne!(produced, kept);
        });
    }

    #[test]
    fn existing_output_is_skipped_quietly_or_kept_with_message() {
        with_tiny_home(|_home, model_path| {
            for delete_input in [false, true] {
                let dir = tempfile::tempdir().expect("tempdir");
                let input = dir.path().join("in");
                let output = dir.path().join("out");
                std::fs::create_dir_all(&input).expect("input dir");
                std::fs::create_dir_all(&output).expect("output dir");
                write_test_image(&input.join("photo.jpg"), ImageFormat::Jpeg);
                std::fs::write(output.join("photo.png"), b"earlier run").expect("earlier");
                let mut args = base_args(&input, &output);
                args.model = "u2net_custom".to_string();
                args.extras = Some(model_path_json(model_path));
                args.delete_input = delete_input;
                let (result, out, _err) = run_with_io_capture(args);
                result.expect("skip existing output");

                assert!(input.join("photo.jpg").exists());
                assert_eq!(
                    std::fs::read(output.join("photo.png")).expect("read existing"),
                    b"earlier run"
                );
                let out_text = String::from_utf8_lossy(&out);
                if delete_input {
                    assert!(out_text.contains("skipped:"), "{out_text}");
                    assert!(
                        out_text.contains("already exists, input kept"),
                        "{out_text}"
                    );
                } else {
                    assert!(out_text.is_empty(), "expected quiet skip, got: {out_text}");
                }
            }
        });
    }

    #[test]
    fn per_file_errors_are_printed_and_input_is_kept() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");

            // A PNG whose header still parses as an image but whose compressed
            // data is corrupt: is_image accepts it, decoding fails per file.
            let good = fixture_path("tiny.png");
            let mut corrupt = std::fs::read(&good).expect("read tiny png");
            let idat = corrupt
                .windows(4)
                .position(|window| window == b"IDAT")
                .expect("IDAT chunk");
            for byte in &mut corrupt[idat + 4..idat + 12] {
                *byte ^= 0xFF;
            }
            std::fs::write(input.join("corrupt.png"), &corrupt).expect("write corrupt");
            std::fs::copy(&good, input.join("ok.png")).expect("copy ok");

            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            args.delete_input = true;
            let (result, out, _err) = run_with_io_capture(args);
            result.expect("per-file errors do not fail the command");

            let out_text = String::from_utf8_lossy(&out);
            assert!(!out_text.is_empty(), "error should be printed");
            assert!(input.join("corrupt.png").exists(), "failed input kept");
            assert!(!output.join("corrupt.png").exists());
            assert!(
                output.join("ok.png").is_file(),
                "other files still processed"
            );
            assert!(!input.join("ok.png").exists());
        });
    }

    #[test]
    fn watch_processes_new_and_renamed_files_and_stops_on_stop_txt() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            let tiny = fixture_path("tiny.png");
            std::fs::copy(&tiny, input.join("initial.png")).expect("copy initial");
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            args.watch = true;

            let (tx, rx) = std::sync::mpsc::channel();
            let handle = std::thread::spawn(move || {
                let mut out = Vec::new();
                let mut err = Vec::new();
                let mut stdin = Cursor::new(Vec::new());
                let result = run_with_io(args, &mut out, &mut err, false, &mut stdin);
                let _ = tx.send((result, out, err));
            });

            // Initial pass processes files that existed before watching.
            assert!(
                wait_until(
                    || output.join("initial.png").is_file(),
                    Duration::from_secs(10)
                ),
                "initial pass did not process initial.png"
            );

            // New file added while watching. Rewrite it if the watcher was not
            // registered yet when the first event fired.
            let new_file = input.join("new.png");
            let deadline = Instant::now() + Duration::from_secs(10);
            while !output.join("new.png").is_file() {
                if Instant::now() >= deadline {
                    let _ = std::fs::write(input.join("stop.txt"), "stop");
                    panic!("watch did not process new.png");
                }
                let _ = std::fs::copy(&tiny, &new_file);
                std::thread::sleep(Duration::from_millis(50));
            }

            // A file with another name must not stop the watcher.
            std::fs::write(input.join("nonstop.txt"), "keep me").expect("nonstop");
            std::thread::sleep(Duration::from_millis(200));
            assert!(
                rx.try_recv().is_err(),
                "watcher stopped before stop.txt was created"
            );

            // Renaming a file produces an event for the destination path.
            write_test_image(&input.join("staged.jpg"), ImageFormat::Jpeg);
            assert!(
                wait_until(
                    || output.join("staged.png").is_file(),
                    Duration::from_secs(10)
                ),
                "watch did not process staged.jpg"
            );
            std::fs::rename(input.join("staged.jpg"), input.join("renamed.jpg"))
                .expect("rename staged file");
            assert!(
                wait_until(
                    || output.join("renamed.png").is_file(),
                    Duration::from_secs(10)
                ),
                "watch did not process renamed.jpg"
            );

            std::fs::write(input.join("stop.txt"), "stop").expect("write stop");
            let (result, out, _err) = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("watcher did not stop after stop.txt");
            handle.join().expect("join watch thread");
            result.expect("watch exit status");

            assert!(!input.join("stop.txt").exists());
            assert_eq!(
                std::fs::read_to_string(input.join("nonstop.txt")).expect("read nonstop"),
                "keep me"
            );
            assert!(output.join("new.png").is_file());
            assert!(output.join("renamed.png").is_file());
            let out_text = String::from_utf8_lossy(&out);
            assert!(out_text.contains("processed:"), "stdout: {out_text}");
            assert!(out_text.contains("new.png"), "stdout: {out_text}");
            assert!(out_text.contains("renamed.png"), "stdout: {out_text}");
        });
    }

    #[test]
    fn watch_billable_warning_and_accept_stops_without_network() {
        let dir = tempfile::tempdir().expect("tempdir");
        let input = dir.path().join("in");
        let output = dir.path().join("out");
        std::fs::create_dir_all(&input).expect("input dir");
        let mut args = base_args(&input, &output);
        args.model = "atlascloud".to_string();
        args.extras = Some(r#"{"api_key":"test-key"}"#.to_string());
        args.watch = true;
        args.accept_usage_cost = true;

        let (tx, rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let mut stdin = Cursor::new(Vec::new());
            let result = run_with_io(args, &mut out, &mut err, false, &mut stdin);
            let _ = tx.send((result, out, err));
        });

        // Keep touching stop.txt until the watcher has started and consumes
        // it. Once the file disappears we stop writing and wait for the result.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut wrote_stop = false;
        let (result, _out, err) = loop {
            match rx.try_recv() {
                Ok(received) => break received,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    panic!("watch thread exited without a result")
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            if Instant::now() >= deadline {
                panic!("watcher did not stop after stop.txt");
            }
            let stop = input.join("stop.txt");
            if wrote_stop && !stop.exists() {
                break rx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("watcher did not finish after consuming stop.txt");
            }
            let _ = std::fs::write(&stop, "stop");
            wrote_stop = true;
            std::thread::sleep(Duration::from_millis(50));
        };
        handle.join().expect("join watch thread");
        result.expect("watch with accepted usage cost");
        assert!(!input.join("stop.txt").exists());
        let err_text = String::from_utf8_lossy(&err);
        assert!(
            err_text.contains(
                "Warning: 'atlascloud' bills per image and --watch has no fixed end. Every file added to the folder will be sent and charged."
            ),
            "stderr: {err_text}"
        );
    }

    #[test]
    fn classify_event_filters_access_and_metadata() {
        use notify::EventKind;
        use notify::event::{AccessKind, DataChange, ModifyKind, RenameMode};

        assert_eq!(
            classify_event(EventKind::Access(AccessKind::Open(
                notify::event::AccessMode::Read
            ))),
            EventAction::Ignore
        );
        assert_eq!(
            classify_event(EventKind::Modify(ModifyKind::Metadata(
                notify::event::MetadataKind::Any
            ))),
            EventAction::Ignore
        );
        assert_eq!(
            classify_event(EventKind::Modify(ModifyKind::Name(RenameMode::From))),
            EventAction::Ignore
        );
        assert_eq!(
            classify_event(EventKind::Create(notify::event::CreateKind::File)),
            EventAction::ProcessAll
        );
        assert_eq!(
            classify_event(EventKind::Modify(ModifyKind::Data(DataChange::Content))),
            EventAction::ProcessAll
        );
        assert_eq!(
            classify_event(EventKind::Modify(ModifyKind::Name(RenameMode::To))),
            EventAction::ProcessAll
        );
        assert_eq!(
            classify_event(EventKind::Modify(ModifyKind::Name(RenameMode::Both))),
            EventAction::ProcessLast
        );
        assert_eq!(
            classify_event(EventKind::Remove(notify::event::RemoveKind::File)),
            EventAction::Ignore
        );
    }

    #[test]
    fn atomic_write_replaces_output_and_cleans_temp_files_on_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("out.png");
        std::fs::write(&target, b"old").expect("write old");
        write_file_atomic(&target, b"new").expect("atomic replace");
        assert_eq!(std::fs::read(&target).expect("read new"), b"new");

        // Renaming a file over a directory fails; the temporary file must be
        // removed and the directory left intact.
        let bad_target = dir.path().join("bad.png");
        std::fs::create_dir_all(&bad_target).expect("create dir target");
        assert!(write_file_atomic(&bad_target, b"payload").is_err());
        assert!(bad_target.is_dir());
        let leftovers: Vec<String> = std::fs::read_dir(dir.path())
            .expect("read dir")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }

    #[test]
    fn watch_reprocesses_modified_input_when_output_is_older() {
        with_tiny_home(|_home, model_path| {
            let dir = tempfile::tempdir().expect("tempdir");
            let input = dir.path().join("in");
            let output = dir.path().join("out");
            std::fs::create_dir_all(&input).expect("input dir");
            let watched_file = input.join("initial.png");
            write_test_image(&watched_file, ImageFormat::Png);
            let mut args = base_args(&input, &output);
            args.model = "u2net_custom".to_string();
            args.extras = Some(model_path_json(model_path));
            args.watch = true;

            let (tx, rx) = std::sync::mpsc::channel();
            let handle = std::thread::spawn(move || {
                let mut out = Vec::new();
                let mut err = Vec::new();
                let mut stdin = Cursor::new(Vec::new());
                let result = run_with_io(args, &mut out, &mut err, false, &mut stdin);
                let _ = tx.send((result, out, err));
            });

            let produced = output.join("initial.png");
            assert!(
                wait_until(|| produced.is_file(), Duration::from_secs(10)),
                "initial pass did not process initial.png"
            );
            let first_output = std::fs::read(&produced).expect("read first output");

            // Ensure the rewritten input has a strictly newer mtime and a
            // different size so the regenerated PNG is observably different.
            std::thread::sleep(Duration::from_millis(50));
            let blue = DynamicImage::ImageRgb8(RgbImage::from_pixel(12, 10, Rgb([0, 0, 255])));
            blue.save_with_format(&watched_file, ImageFormat::Png)
                .expect("rewrite input");

            let deadline = Instant::now() + Duration::from_secs(10);
            let mut reprocessed = false;
            while Instant::now() < deadline {
                if let Ok(bytes) = std::fs::read(&produced)
                    && bytes != first_output
                {
                    reprocessed = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            if !reprocessed {
                let _ = std::fs::write(input.join("stop.txt"), "stop");
                panic!("watch did not reprocess modified input");
            }

            std::fs::write(input.join("stop.txt"), "stop").expect("write stop");
            let (result, out, _err) = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("watcher did not stop after stop.txt");
            handle.join().expect("join watch thread");
            result.expect("watch exit status");
            assert!(!input.join("stop.txt").exists());
            let out_text = String::from_utf8_lossy(&out);
            assert!(
                out_text.matches("processed:").count() >= 2,
                "expected initial processing and reprocess: {out_text}"
            );
        });
    }
}
