//! Model storage path resolution and validation.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

use crate::error::{RembgError, Result};

/// Return `name`'s value when it is set and non-empty.
///
/// Python's `os.getenv(...)` checks treat an empty environment variable as
/// unset in the truthiness checks used by the path helpers; we mirror that so
/// `U2NET_HOME=""` does not turn into an empty path.
fn env_non_empty(name: &str) -> Option<OsString> {
    std::env::var_os(name).filter(|value| !value.is_empty())
}

/// Resolve the user's home directory.
///
/// Uses `HOME` on Unix and `USERPROFILE` on Windows, falling back to
/// [`std::env::home_dir`] when the primary variable is missing or empty.
fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let primary = "USERPROFILE";
    #[cfg(not(windows))]
    let primary = "HOME";

    if let Some(value) = env_non_empty(primary) {
        return Some(PathBuf::from(value));
    }

    std::env::home_dir()
}

/// Expand a leading `~`, `~/` or `~\` using the user's home directory.
///
/// Paths that do not start with a bare `~` component (for example `~user/foo`
/// or relative/absolute paths) are returned unchanged.
pub fn expand_user(path: &str) -> PathBuf {
    let home = home_dir();

    if path == "~" {
        return home.unwrap_or_else(|| PathBuf::from(path));
    }

    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        if let Some(home) = home {
            let rest = rest.trim_start_matches(['/', '\\']);
            return if rest.is_empty() {
                home
            } else {
                home.join(rest)
            };
        }
    }

    PathBuf::from(path)
}

/// Expand `~` in an environment-provided path, preserving non-UTF-8 paths.
fn expand_user_path(path: &Path) -> PathBuf {
    match path.to_str() {
        Some(text) => expand_user(text),
        None => path.to_path_buf(),
    }
}

/// The pre-0.0.0 flat model directory, kept for reading only.
///
/// `U2NET_HOME` still wins when set and non-empty; otherwise the directory is
/// `$XDG_DATA_HOME/.u2net` (or `~/.u2net` when `XDG_DATA_HOME` is unset).
/// Empty environment variables are treated as unset.
pub fn legacy_home() -> PathBuf {
    if let Some(u2net) = env_non_empty("U2NET_HOME") {
        return expand_user_path(Path::new(&u2net));
    }

    if let Some(xdg) = env_non_empty("XDG_DATA_HOME") {
        let base = PathBuf::from(xdg).join(".u2net");
        return expand_user_path(&base);
    }

    expand_user("~/.u2net")
}

/// Root directory for rembg data.
///
/// `U2NET_HOME` still wins when set and non-empty, so anyone who already
/// points it at a shared or pre-seeded directory keeps working. Otherwise
/// `REMBG_HOME` overrides the default of `$XDG_DATA_HOME/rembg` (or
/// `~/.rembg` when `XDG_DATA_HOME` is unset). Empty environment variables are
/// treated as unset, consistent with Python truthiness.
pub fn rembg_home() -> PathBuf {
    if env_non_empty("U2NET_HOME").is_some() {
        return legacy_home();
    }

    let default = if let Some(xdg) = env_non_empty("XDG_DATA_HOME") {
        expand_user_path(&PathBuf::from(xdg).join("rembg"))
    } else {
        expand_user("~/.rembg")
    };

    if let Some(rembg) = env_non_empty("REMBG_HOME") {
        return expand_user_path(Path::new(&rembg));
    }

    default
}

/// Deprecated alias for [`rembg_home`].
pub fn u2net_home() -> PathBuf {
    rembg_home()
}

/// Directory holding a model's files: `<home>/models/<model_name>`.
pub fn model_dir(model_name: &str) -> PathBuf {
    rembg_home().join("models").join(model_name)
}

/// Return an already-downloaded copy of `fname`, or `None`.
///
/// Looks in the per-model directory first, then in the old flat layout, so a
/// model downloaded by an earlier version is reused instead of fetched again.
pub fn resolve_existing(model_name: &str, fname: &str) -> Option<PathBuf> {
    let candidates = [model_dir(model_name).join(fname), legacy_home().join(fname)];

    candidates.into_iter().find(|path| path.exists())
}

/// Resolve `path` the way `os.path.realpath` does, without requiring the
/// final component to exist.
///
/// Existing paths are canonicalized directly (resolving symlinks). For paths
/// that do not exist yet, each component is resolved in order: existing
/// components are canonicalized (so symlinks in ancestors are followed) while
/// missing components are appended lexically, with `.` ignored and `..`
/// applied by popping the current resolved path.
fn canonicalize_lenient(path: &Path) -> std::io::Result<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Ok(canonical);
    }

    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };

    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => {
                resolved.push(component.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(part) => {
                let candidate = resolved.join(part);
                match std::fs::canonicalize(&candidate) {
                    Ok(canonical) => resolved = canonical,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        resolved = candidate;
                    }
                    Err(err) => return Err(err),
                }
            }
        }
    }

    Ok(resolved)
}

/// Resolve the caller's `model_path`, refusing anything outside the model
/// directories.
///
/// Both the current root and the legacy one are accepted, so a custom model
/// that was placed under `~/.u2net` keeps loading after the move. An empty
/// path yields [`RembgError::ModelPathRequired`]; anything resolving outside
/// the allowed roots yields [`RembgError::ModelPathOutside`].
pub fn validate_model_path(model_path: &str) -> Result<PathBuf> {
    if model_path.is_empty() {
        return Err(RembgError::ModelPathRequired);
    }

    let expanded = expand_user(model_path);
    let abs_path = canonicalize_lenient(&expanded)?;

    let rembg_root = canonicalize_lenient(&rembg_home())?;
    let legacy_root = canonicalize_lenient(&legacy_home())?;

    if abs_path.starts_with(&rembg_root) || abs_path.starts_with(&legacy_root) {
        return Ok(abs_path);
    }

    Err(RembgError::ModelPathOutside(rembg_root))
}

/// Whether model checksum verification is disabled via the environment.
pub fn checksum_disabled() -> bool {
    std::env::var_os("MODEL_CHECKSUM_DISABLED").is_some()
}
