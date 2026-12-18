//! `rembg m` — migrate models from the legacy flat `~/.u2net` layout.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use clap::Args;

use crate::common::CliError;

/// migrate models from the legacy ~/.u2net directory
#[derive(Debug, Args)]
pub struct MCommand {
    /// Show what would happen without touching any file
    #[arg(
        long = "dry-run",
        help = "show what would happen without touching any file"
    )]
    pub dry_run: bool,

    /// Remove each file from the legacy directory once it is copied
    #[arg(
        long = "delete-source",
        help = "remove each file from the legacy directory once it is copied"
    )]
    pub delete_source: bool,

    /// Also delete leftover tmp files from interrupted downloads
    #[arg(
        long = "clean-orphans",
        help = "also delete leftover tmp files from interrupted downloads"
    )]
    pub clean_orphans: bool,
}

/// Work out which model a file in the old flat directory belongs to.
fn model_for_file(fname: &str) -> Option<&'static str> {
    let names = rembg_core::model_names();

    // SAM ships several files, all sharing a `sam_` prefix.
    if fname.starts_with("sam_") {
        return names.iter().copied().find(|name| *name == "sam");
    }

    let stem = fname.strip_suffix(".onnx").unwrap_or(fname);
    names.iter().copied().find(|name| *name == stem)
}

/// Whether a file is a leftover from an interrupted download.
fn is_orphan(fname: &str) -> bool {
    fname.starts_with("tmp") && !fname.contains('.')
}

fn file_size(path: &Path) -> Result<u64, CliError> {
    std::fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|error| {
            CliError::runtime(format!(
                "failed to read metadata for '{}': {error}",
                path.display()
            ))
        })
}

/// Stream-compare two files byte-for-byte. Returns false on a size mismatch
/// or the first differing chunk.
fn files_have_equal_contents(a: &Path, b: &Path) -> Result<bool, CliError> {
    let len = file_size(a)?;
    if len != file_size(b)? {
        return Ok(false);
    }
    let mut reader_a = BufReader::new(File::open(a).map_err(|error| io_error("open", a, error))?);
    let mut reader_b = BufReader::new(File::open(b).map_err(|error| io_error("open", b, error))?);
    let mut buffer_a = vec![0u8; 64 * 1024];
    let mut buffer_b = vec![0u8; 64 * 1024];
    let mut remaining = len;
    while remaining > 0 {
        let chunk = remaining.min(buffer_a.len() as u64) as usize;
        reader_a
            .read_exact(&mut buffer_a[..chunk])
            .map_err(|error| io_error("read", a, error))?;
        reader_b
            .read_exact(&mut buffer_b[..chunk])
            .map_err(|error| io_error("read", b, error))?;
        if buffer_a[..chunk] != buffer_b[..chunk] {
            return Ok(false);
        }
        remaining -= chunk as u64;
    }
    Ok(true)
}

fn display_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

fn io_error(action: &str, path: &Path, error: std::io::Error) -> CliError {
    CliError::runtime(format!("failed to {action} '{}': {error}", path.display()))
}

impl MCommand {
    pub fn run(self) -> Result<(), CliError> {
        let legacy = rembg_core::paths::legacy_home();
        let target_root = rembg_core::paths::rembg_home();

        if legacy == target_root {
            eprintln!(
                "Legacy and current directories are the same ({}); nothing to migrate.",
                legacy.display()
            );
            return Ok(());
        }

        if !legacy.is_dir() {
            println!(
                "No legacy directory at {}; nothing to migrate.",
                legacy.display()
            );
            return Ok(());
        }

        let mut entries: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&legacy)
            .map_err(|error| io_error("read directory", &legacy, error))?
        {
            let path = entry
                .map_err(|error| io_error("read directory entry in", &legacy, error))?
                .path();
            if path.is_file() {
                entries.push(path);
            }
        }
        entries.sort();

        if entries.is_empty() {
            println!(
                "Legacy directory {} is empty; nothing to migrate.",
                legacy.display()
            );
            return Ok(());
        }

        let mut planned: Vec<(PathBuf, PathBuf)> = Vec::new();
        let mut orphans: Vec<PathBuf> = Vec::new();
        let mut skipped: Vec<(PathBuf, &'static str)> = Vec::new();
        let mut reclaimable: Vec<PathBuf> = Vec::new();

        for src in &entries {
            let name_os: OsString = match src.file_name() {
                Some(name) => name.to_os_string(),
                None => continue,
            };
            let name = name_os.to_string_lossy();

            if is_orphan(&name) {
                orphans.push(src.clone());
                continue;
            }

            let Some(model) = model_for_file(&name) else {
                skipped.push((src.clone(), "unrecognised file"));
                continue;
            };

            let dst = target_root.join("models").join(model).join(&name_os);
            if dst.exists() {
                if self.delete_source && files_have_equal_contents(&dst, src)? {
                    reclaimable.push(src.clone());
                } else {
                    skipped.push((src.clone(), "already present in the new layout"));
                }
                continue;
            }

            planned.push((src.clone(), dst));
        }

        let prefix = if self.dry_run { "[dry-run] " } else { "" };

        for (src, dst) in &planned {
            let size_mb = file_size(src)? as f64 / (1024.0 * 1024.0);
            let dst_parent = dst.parent().unwrap_or(dst.as_path());
            println!(
                "{prefix}{} -> {} ({size_mb:.1} MB)",
                display_name(src),
                dst_parent.display()
            );

            if self.dry_run {
                continue;
            }

            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| io_error("create directory", parent, error))?;
            }
            // Copy first, then remove the source, so an interrupted run cannot
            // lose the file.
            std::fs::copy(src, dst).map_err(|error| {
                CliError::runtime(format!(
                    "failed to copy '{}' to '{}': {error}",
                    src.display(),
                    dst.display()
                ))
            })?;
            if self.delete_source {
                std::fs::remove_file(src).map_err(|error| io_error("remove", src, error))?;
            }
        }

        for src in &reclaimable {
            let size_mb = file_size(src)? as f64 / (1024.0 * 1024.0);
            println!(
                "{prefix}removing {} from the legacy directory (already migrated, {size_mb:.1} MB)",
                display_name(src)
            );
            if !self.dry_run {
                std::fs::remove_file(src).map_err(|error| io_error("remove", src, error))?;
            }
        }

        for (src, reason) in &skipped {
            println!("{prefix}skipped {}: {reason}", display_name(src));
        }

        if !orphans.is_empty() {
            let mut total_bytes = 0u64;
            for path in &orphans {
                total_bytes += file_size(path)?;
            }
            let total_mb = total_bytes as f64 / (1024.0 * 1024.0);

            if self.clean_orphans {
                for src in &orphans {
                    println!("{prefix}removing orphan {}", display_name(src));
                    if !self.dry_run {
                        std::fs::remove_file(src)
                            .map_err(|error| io_error("remove", src, error))?;
                    }
                }
            } else {
                println!(
                    "{prefix}found {} leftover download file(s) totalling {total_mb:.1} MB; pass --clean-orphans to delete them",
                    orphans.len()
                );
            }
        }

        println!(
            "{prefix}migrated {} file(s), reclaimed {}, skipped {}, orphans {}",
            planned.len(),
            reclaimable.len(),
            skipped.len(),
            orphans.len()
        );

        if !planned.is_empty() && !self.delete_source && !self.dry_run {
            println!(
                "The originals are still in {}. Re-run with --delete-source once you have verified the new layout.",
                legacy.display()
            );
        }

        Ok(())
    }
}
