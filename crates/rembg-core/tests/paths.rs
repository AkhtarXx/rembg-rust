use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use rembg_core::RembgError;
use rembg_core::paths::{
    expand_user, legacy_home, model_dir, rembg_home, resolve_existing, u2net_home,
    validate_model_path,
};

/// Serialize all environment-mutating tests in this binary.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Run `f` with the rembg path variables cleared, plus `overrides`.
///
/// Empty values in `overrides` are intentionally kept so tests can verify
/// that empty environment variables are treated as unset.
fn with_env<T>(overrides: &[(&str, Option<&str>)], f: impl FnOnce() -> T) -> T {
    let _guard = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut vars: Vec<(&str, Option<&str>)> = vec![
        ("U2NET_HOME", None),
        ("REMBG_HOME", None),
        ("XDG_DATA_HOME", None),
    ];
    vars.extend(overrides.iter().copied());
    temp_env::with_vars(vars, f)
}

fn tempdir() -> tempfile::TempDir {
    tempfile::tempdir().expect("create temp directory")
}

fn path_str(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

#[cfg(windows)]
const HOME_VAR: &str = "USERPROFILE";
#[cfg(not(windows))]
const HOME_VAR: &str = "HOME";

#[test]
fn defaults_to_dot_rembg() {
    with_env(&[], || {
        assert_eq!(rembg_home(), expand_user("~/.rembg"));
        assert_eq!(legacy_home(), expand_user("~/.u2net"));
    });
}

#[test]
fn rembg_home_env_wins_over_default() {
    let tmp = tempdir();
    let custom = tmp.path().join("somewhere");
    let custom_str = path_str(&custom);

    with_env(&[("REMBG_HOME", Some(custom_str.as_str()))], || {
        assert_eq!(rembg_home(), custom);
    });
}

#[test]
fn xdg_data_home_has_no_leading_dot() {
    let tmp = tempdir();
    let xdg = tmp.path().join("xdg");
    let xdg_str = path_str(&xdg);

    with_env(&[("XDG_DATA_HOME", Some(xdg_str.as_str()))], || {
        assert_eq!(rembg_home(), xdg.join("rembg"));
        assert_eq!(legacy_home(), xdg.join(".u2net"));
    });
}

#[test]
fn legacy_env_still_takes_precedence() {
    let tmp = tempdir();
    let legacy = tmp.path().join("legacy");
    let new = tmp.path().join("new");
    let legacy_str = path_str(&legacy);
    let new_str = path_str(&new);

    with_env(
        &[
            ("U2NET_HOME", Some(legacy_str.as_str())),
            ("REMBG_HOME", Some(new_str.as_str())),
        ],
        || {
            assert_eq!(rembg_home(), legacy);
            assert_eq!(legacy_home(), legacy);
        },
    );
}

#[test]
fn u2net_home_is_an_alias_for_rembg_home() {
    with_env(&[], || {
        assert_eq!(u2net_home(), rembg_home());
    });

    let tmp = tempdir();
    let custom = tmp.path().join("custom");
    let custom_str = path_str(&custom);
    with_env(&[("REMBG_HOME", Some(custom_str.as_str()))], || {
        assert_eq!(u2net_home(), rembg_home());
    });
}

#[test]
fn model_dir_is_per_model() {
    let tmp = tempdir();
    let home = tmp.path().join("home");
    let home_str = path_str(&home);

    with_env(&[("REMBG_HOME", Some(home_str.as_str()))], || {
        assert_eq!(model_dir("u2net"), home.join("models").join("u2net"));
    });
}

#[test]
fn empty_env_vars_are_treated_as_unset() {
    with_env(
        &[
            ("U2NET_HOME", Some("")),
            ("REMBG_HOME", Some("")),
            ("XDG_DATA_HOME", Some("")),
        ],
        || {
            assert_eq!(rembg_home(), expand_user("~/.rembg"));
            assert_eq!(legacy_home(), expand_user("~/.u2net"));
        },
    );
}

#[test]
fn resolve_existing_prefers_new_layout() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let legacy_base = tmp.path().join("legacy_base");
    let new_file = new_home.join("models").join("u2net").join("u2net.onnx");
    let legacy_file = legacy_base.join(".u2net").join("u2net.onnx");

    std::fs::create_dir_all(new_file.parent().expect("new parent")).expect("create new dir");
    std::fs::create_dir_all(legacy_file.parent().expect("legacy parent"))
        .expect("create legacy dir");
    std::fs::write(&new_file, b"new").expect("write new model");
    std::fs::write(&legacy_file, b"old").expect("write legacy model");

    let new_str = path_str(&new_home);
    let legacy_str = path_str(&legacy_base);
    with_env(
        &[
            ("REMBG_HOME", Some(new_str.as_str())),
            ("XDG_DATA_HOME", Some(legacy_str.as_str())),
            ("U2NET_HOME", Some("")),
        ],
        || {
            assert_eq!(
                resolve_existing("u2net", "u2net.onnx"),
                Some(new_file.clone())
            );
        },
    );
}

#[test]
fn resolve_existing_falls_back_to_legacy() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let legacy_base = tmp.path().join("legacy_base");
    let legacy_dir = legacy_base.join(".u2net");
    let legacy_file = legacy_dir.join("u2net.onnx");

    std::fs::create_dir_all(&legacy_dir).expect("create legacy dir");
    std::fs::write(&legacy_file, b"old").expect("write legacy model");

    let new_str = path_str(&new_home);
    let legacy_str = path_str(&legacy_base);
    with_env(
        &[
            ("REMBG_HOME", Some(new_str.as_str())),
            ("XDG_DATA_HOME", Some(legacy_str.as_str())),
        ],
        || {
            assert_eq!(
                resolve_existing("u2net", "u2net.onnx"),
                Some(legacy_file.clone())
            );
        },
    );
}

#[test]
fn resolve_existing_returns_none_when_absent() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let legacy_base = tmp.path().join("legacy_base");
    let new_str = path_str(&new_home);
    let legacy_str = path_str(&legacy_base);

    with_env(
        &[
            ("REMBG_HOME", Some(new_str.as_str())),
            ("XDG_DATA_HOME", Some(legacy_str.as_str())),
        ],
        || {
            assert_eq!(resolve_existing("u2net", "u2net.onnx"), None);
        },
    );
}

#[test]
fn validate_model_path_accepts_both_roots() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let legacy_base = tmp.path().join("legacy_base");
    let inside_new = new_home.join("models").join("custom").join("m.onnx");
    let inside_legacy = legacy_base.join(".u2net").join("m.onnx");

    // Make the new-layout file exist while leaving the legacy root and file
    // absent, exercising both direct canonicalization and lenient resolution.
    std::fs::create_dir_all(inside_new.parent().expect("new parent")).expect("create new dir");
    std::fs::write(&inside_new, b"").expect("write new model");

    let new_str = path_str(&new_home);
    let legacy_str = path_str(&legacy_base);
    let inside_new_str = path_str(&inside_new);
    let inside_legacy_str = path_str(&inside_legacy);

    with_env(
        &[
            ("REMBG_HOME", Some(new_str.as_str())),
            ("XDG_DATA_HOME", Some(legacy_str.as_str())),
        ],
        || {
            let expected_new = std::fs::canonicalize(&inside_new).expect("canonicalize new");
            assert_eq!(
                validate_model_path(&inside_new_str).expect("accept new root"),
                expected_new
            );

            let expected_legacy = std::fs::canonicalize(tmp.path())
                .expect("canonicalize tmp")
                .join("legacy_base")
                .join(".u2net")
                .join("m.onnx");
            assert_eq!(
                validate_model_path(&inside_legacy_str).expect("accept legacy root"),
                expected_legacy
            );
        },
    );
}

#[test]
fn validate_model_path_rejects_outside_paths() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let outside = tmp.path().join("outside.onnx");
    let new_str = path_str(&new_home);
    let outside_str = path_str(&outside);

    with_env(&[("REMBG_HOME", Some(new_str.as_str()))], || {
        assert!(matches!(
            validate_model_path(&outside_str),
            Err(RembgError::ModelPathOutside(_))
        ));
        assert!(matches!(
            validate_model_path("/etc/passwd"),
            Err(RembgError::ModelPathOutside(_))
        ));

        match validate_model_path(&outside_str) {
            Err(RembgError::ModelPathOutside(root)) => {
                let expected_root = std::fs::canonicalize(tmp.path())
                    .expect("canonicalize tmp")
                    .join("new");
                assert_eq!(root, expected_root);
            }
            other => panic!("expected ModelPathOutside, got {other:?}"),
        }
    });
}

#[test]
fn validate_model_path_rejects_traversal() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let traversed = new_home.join("..").join("..").join("etc").join("passwd");
    let new_str = path_str(&new_home);
    let traversed_str = path_str(&traversed);

    with_env(&[("REMBG_HOME", Some(new_str.as_str()))], || {
        assert!(matches!(
            validate_model_path(&traversed_str),
            Err(RembgError::ModelPathOutside(_))
        ));
    });
}

#[test]
fn validate_model_path_rejects_sibling_prefix() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let sibling = tmp.path().join("new-evil").join("m.onnx");
    let new_str = path_str(&new_home);
    let sibling_str = path_str(&sibling);

    with_env(&[("REMBG_HOME", Some(new_str.as_str()))], || {
        assert!(matches!(
            validate_model_path(&sibling_str),
            Err(RembgError::ModelPathOutside(_))
        ));
    });
}

#[test]
fn validate_model_path_requires_the_argument() {
    with_env(&[], || {
        assert!(matches!(
            validate_model_path(""),
            Err(RembgError::ModelPathRequired)
        ));
    });
}

#[test]
fn validate_model_path_rejects_symlink_escape() {
    let tmp = tempdir();
    let new_home = tmp.path().join("new");
    let models = new_home.join("models");
    std::fs::create_dir_all(&models).expect("create models dir");
    let outside = tmp.path().join("outside.onnx");
    std::fs::write(&outside, b"").expect("write outside file");
    let link = models.join("link.onnx");

    #[cfg(windows)]
    let symlink_result = std::os::windows::fs::symlink_file(&outside, &link);
    #[cfg(not(windows))]
    let symlink_result = std::os::unix::fs::symlink(&outside, &link);

    let new_str = path_str(&new_home);
    let link_str = path_str(&link);
    with_env(
        &[("REMBG_HOME", Some(new_str.as_str()))],
        || match symlink_result {
            Ok(()) => {
                assert!(matches!(
                    validate_model_path(&link_str),
                    Err(RembgError::ModelPathOutside(_))
                ));
            }
            Err(err) => {
                #[cfg(not(windows))]
                panic!("failed to create symlink: {err}");
                #[cfg(windows)]
                eprintln!("skipping symlink escape assertion: cannot create symlink: {err}");
            }
        },
    );
}

#[test]
fn expand_user_handles_tilde_and_leaves_other_paths_unchanged() {
    let tmp = tempdir();
    let fake_home = tmp.path().join("home");
    std::fs::create_dir_all(&fake_home).expect("create fake home");
    let home_str = path_str(&fake_home);

    with_env(&[(HOME_VAR, Some(home_str.as_str()))], || {
        assert_eq!(expand_user("~"), fake_home);
        assert_eq!(expand_user("~/models"), fake_home.join("models"));
        assert_eq!(expand_user("~\\models"), fake_home.join("models"));
        assert_eq!(expand_user("~other/models"), PathBuf::from("~other/models"));
        assert_eq!(expand_user("relative/path"), PathBuf::from("relative/path"));
        assert_eq!(
            expand_user("/absolute/path"),
            PathBuf::from("/absolute/path")
        );
    });
}

#[test]
fn env_paths_expand_leading_tilde() {
    let tmp = tempdir();
    let fake_home = tmp.path().join("home");
    let home_str = path_str(&fake_home);

    with_env(
        &[
            (HOME_VAR, Some(home_str.as_str())),
            ("REMBG_HOME", Some("~/custom-rembg")),
            ("XDG_DATA_HOME", Some("~/xdg")),
        ],
        || {
            assert_eq!(rembg_home(), fake_home.join("custom-rembg"));
            assert_eq!(legacy_home(), fake_home.join("xdg").join(".u2net"));
        },
    );
}

#[test]
fn validate_model_path_expands_user() {
    let tmp = tempdir();
    let fake_home = tmp.path().join("home");
    let new_home = fake_home.join("new");
    let target = new_home.join("models").join("m.onnx");
    std::fs::create_dir_all(target.parent().expect("target parent")).expect("create target dir");
    std::fs::write(&target, b"").expect("write target");

    let home_str = path_str(&fake_home);
    let new_str = path_str(&new_home);
    with_env(
        &[
            (HOME_VAR, Some(home_str.as_str())),
            ("REMBG_HOME", Some(new_str.as_str())),
        ],
        || {
            assert_eq!(
                validate_model_path("~/new/models/m.onnx").expect("accept expanded path"),
                std::fs::canonicalize(&target).expect("canonicalize target")
            );
        },
    );
}
