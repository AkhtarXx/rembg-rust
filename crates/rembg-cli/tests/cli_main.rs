//! Integration tests for the `rembg` CLI (i/b/d/m commands).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use image::ColorType;
use rembg_core::onnx::MAX_SESSION_REPLICAS;
use tempfile::TempDir;

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
const PNG_IEND: &[u8] = b"\x00\x00\x00\x00IEND\xaeB`\x82";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn fixture(relative: &str) -> PathBuf {
    repo_root().join("tests").join("fixtures").join(relative)
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rembg")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn model_home() -> (TempDir, PathBuf, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let model_dir = home.join("models").join("custom");
    std::fs::create_dir_all(&model_dir).expect("create model dir");
    let model_path = model_dir.join("tiny.onnx");
    std::fs::copy(fixture("onnx/tiny_u2net.onnx"), &model_path).expect("copy tiny model");
    let extras = serde_json::json!({
        "model_path": model_path.to_string_lossy().into_owned()
    })
    .to_string();
    (dir, home, extras)
}

fn base_command(home: &Path) -> Command {
    let mut command = Command::new(bin());
    command
        .env("REMBG_HOME", home)
        .env("U2NET_HOME", "")
        .env("XDG_DATA_HOME", "")
        .env_remove("MODEL_CHECKSUM_DISABLED");
    command
}

fn run_with_stdin(mut command: Command, stdin_data: &[u8]) -> Output {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn rembg");
    let mut stdin = child.stdin.take().expect("child stdin");
    let data = stdin_data.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let output = child.wait_with_output().expect("wait for rembg");
    writer.join().expect("join stdin writer");
    output
}

fn rgb_frame(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut frame = Vec::with_capacity((width * height * 3) as usize);
    for _ in 0..(width * height) {
        frame.extend_from_slice(&color);
    }
    frame
}

fn split_pngs(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut offset = 0usize;
    while let Some(found) = data[offset..]
        .windows(PNG_SIGNATURE.len())
        .position(|window| window == PNG_SIGNATURE)
    {
        starts.push(offset + found);
        offset += found + PNG_SIGNATURE.len();
    }
    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| {
            let end = starts.get(index + 1).copied().unwrap_or(data.len());
            &data[start..end]
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Version and help
// ---------------------------------------------------------------------------

#[test]
fn version_flags_print_python_style_version() {
    for flag in ["--version", "-V"] {
        let output = Command::new(bin()).arg(flag).output().expect("run rembg");
        assert!(output.status.success(), "{flag}: {:?}", output.status);
        let stdout = text(&output.stdout);
        let expected = format!("rembg, version {}", env!("CARGO_PKG_VERSION"));
        assert_eq!(stdout.trim(), expected, "{flag}");
        assert!(stdout.contains("rembg, version"));
        assert!(
            output.stderr.is_empty(),
            "{flag} stderr: {}",
            text(&output.stderr)
        );
    }
}

#[test]
fn root_help_lists_subcommands_and_subcommand_help_works() {
    let output = Command::new(bin())
        .arg("--help")
        .output()
        .expect("run rembg");
    assert!(output.status.success());
    let stdout = text(&output.stdout);
    assert!(stdout.contains("for a file as input"), "{stdout}");
    assert!(stdout.contains("for a byte stream as input"), "{stdout}");
    assert!(stdout.contains("download models"), "{stdout}");
    assert!(
        stdout.contains("migrate models from the legacy"),
        "{stdout}"
    );
    for sub in ["i", "b", "d", "m"] {
        assert!(
            stdout
                .lines()
                .any(|line| line.trim_start().starts_with(&format!("{sub} "))),
            "missing subcommand {sub} in help: {stdout}"
        );
    }

    let i_help = Command::new(bin())
        .args(["i", "--help"])
        .output()
        .expect("run rembg i --help");
    assert!(i_help.status.success());
    let i_help = text(&i_help.stdout);
    assert!(i_help.contains("--model"), "{i_help}");
    assert!(i_help.contains("--extras"), "{i_help}");
    assert!(i_help.contains("--only-mask"), "{i_help}");
    assert!(i_help.contains("--bgcolor"), "{i_help}");
    assert!(i_help.contains("INPUT"), "{i_help}");
    assert!(i_help.contains("OUTPUT"), "{i_help}");

    let b_help = Command::new(bin())
        .args(["b", "--help"])
        .output()
        .expect("run rembg b --help");
    assert!(b_help.status.success());
    let b_help = text(&b_help.stdout);
    assert!(b_help.contains("--output_specifier"), "{b_help}");
    assert!(b_help.contains("IMAGE_WIDTH"), "{b_help}");
    assert!(b_help.contains("IMAGE_HEIGHT"), "{b_help}");

    let m_help = Command::new(bin())
        .args(["m", "--help"])
        .output()
        .expect("run rembg m --help");
    assert!(m_help.status.success());
    let m_help = text(&m_help.stdout);
    assert!(m_help.contains("--dry-run"), "{m_help}");
    assert!(m_help.contains("--delete-source"), "{m_help}");
    assert!(m_help.contains("--clean-orphans"), "{m_help}");

    let d_help = Command::new(bin())
        .args(["d", "--help"])
        .output()
        .expect("run rembg d --help");
    assert!(d_help.status.success());
}

#[test]
fn s_rejects_session_replicas_above_cap() {
    let too_many = (MAX_SESSION_REPLICAS + 1).to_string();
    let output = Command::new(bin())
        .args(["s", "--session-replicas", &too_many])
        .output()
        .expect("run rembg s");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("session-replicas"), "{stderr}");
}

// ---------------------------------------------------------------------------
// i command
// ---------------------------------------------------------------------------

#[test]
fn i_processes_file_to_explicit_output() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");
    let output_path = work.path().join("out.png");

    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg(&input)
        .arg(&output_path)
        .output()
        .expect("run rembg i");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(output.stdout.is_empty());
    let bytes = std::fs::read(&output_path).expect("read output");
    assert_eq!(&bytes[..PNG_SIGNATURE.len()], PNG_SIGNATURE);
    let decoded = image::load_from_memory(&bytes).expect("decode output");
    assert_eq!((decoded.width(), decoded.height()), (8, 8));
    let rgba = decoded.to_rgba8();
    assert!(rgba.pixels().any(|pixel| pixel[3] > 0));
}

#[test]
fn i_omitted_output_writes_stdout_when_stdout_is_not_a_tty() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");

    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg(&input)
        .output()
        .expect("run rembg i");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(output.stdout.starts_with(PNG_SIGNATURE));
    let decoded = image::load_from_memory(&output.stdout).expect("decode stdout png");
    assert_eq!((decoded.width(), decoded.height()), (8, 8));
    assert!(!work.path().join("input.out.png").exists());
}

#[test]
fn i_reads_stdin_when_input_is_omitted_or_dash() {
    let (_dir, home, extras) = model_home();
    let input = std::fs::read(fixture("tiny.png")).expect("read tiny png");

    for args in [vec!["i"], vec!["i", "-", "-"]] {
        let mut command = base_command(&home);
        command
            .arg(args[0])
            .args(&args[1..])
            .arg("-m")
            .arg("u2net_custom")
            .arg("-x")
            .arg(&extras);
        let output = run_with_stdin(command, &input);
        assert!(
            output.status.success(),
            "args {args:?} stderr: {}",
            text(&output.stderr)
        );
        assert!(output.stdout.starts_with(PNG_SIGNATURE));
        let decoded = image::load_from_memory(&output.stdout).expect("decode stdout png");
        assert_eq!((decoded.width(), decoded.height()), (8, 8));
    }
}

#[test]
fn i_rejects_invalid_extras_before_loading_model_or_writing_output() {
    let (_dir, home, _extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");

    for (index, bad) in ["{not json", "nope", "5", "[1]"].into_iter().enumerate() {
        let output_path = work.path().join(format!("out-{index}.png"));
        let output = base_command(&home)
            .arg("i")
            .arg("-m")
            .arg("u2net_custom")
            .arg("-x")
            .arg(bad)
            .arg(&input)
            .arg(&output_path)
            .output()
            .expect("run rembg i");

        assert_eq!(output.status.code(), Some(2), "bad extras: {bad}");
        let stderr = text(&output.stderr);
        assert!(
            stderr.contains("extras must be a valid JSON string"),
            "bad extras {bad}: {stderr}"
        );
        assert!(
            !output_path.exists(),
            "output must not be created for {bad}"
        );
    }

    let output_path = work.path().join("out-unknown.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(r#"{"bogus": 1}"#)
        .arg(&input)
        .arg(&output_path)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("Unsupported extras"), "{stderr}");
    assert!(!output_path.exists());

    let output_path = work.path().join("out-wrong-type.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(r#"{"model_path": 5}"#)
        .arg(&input)
        .arg(&output_path)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("must be a string"), "{stderr}");
    assert!(!output_path.exists());
}

#[test]
fn i_only_mask_outputs_l8_png() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");
    let output_path = work.path().join("mask.png");

    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-om")
        .arg(&input)
        .arg(&output_path)
        .output()
        .expect("run rembg i");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded =
        image::load_from_memory(&std::fs::read(&output_path).expect("read mask")).expect("decode");
    assert_eq!(decoded.color(), ColorType::L8);
    assert_eq!((decoded.width(), decoded.height()), (8, 8));

    // Long-form flag works too.
    let output_path_long = work.path().join("mask-long.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("--only-mask")
        .arg(&input)
        .arg(&output_path_long)
        .output()
        .expect("run rembg i");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded = image::load_from_memory(&std::fs::read(&output_path_long).expect("read mask"))
        .expect("decode");
    assert_eq!(decoded.color(), ColorType::L8);
}

#[test]
fn i_bgcolor_default_and_flag() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");

    // Explicit opaque background: every output pixel is opaque.
    let opaque = work.path().join("opaque.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-bgc")
        .arg("255")
        .arg("255")
        .arg("255")
        .arg("255")
        .arg(&input)
        .arg(&opaque)
        .output()
        .expect("run rembg i");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded =
        image::load_from_memory(&std::fs::read(&opaque).expect("read opaque")).expect("decode");
    let rgba = decoded.to_rgba8();
    assert!(
        rgba.pixels().all(|pixel| pixel[3] == 255),
        "opaque bgcolor must make all pixels opaque"
    );

    // Long-form flag and default (transparent black) both produce RGBA.
    let default_bg = work.path().join("default-bg.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("--bgcolor")
        .arg("10")
        .arg("20")
        .arg("30")
        .arg("128")
        .arg(&input)
        .arg(&default_bg)
        .output()
        .expect("run rembg i");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded =
        image::load_from_memory(&std::fs::read(&default_bg).expect("read bg")).expect("decode");
    assert_eq!(decoded.color(), ColorType::Rgba8);

    // Out-of-range values are rejected before loading the model.
    let invalid = work.path().join("invalid-bg.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-bgc")
        .arg("256")
        .arg("0")
        .arg("0")
        .arg("0")
        .arg(&input)
        .arg(&invalid)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("between 0 and 255"), "{stderr}");
    assert!(!invalid.exists());

    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-bgc")
        .arg("-1")
        .arg("0")
        .arg("0")
        .arg("0")
        .arg(&input)
        .arg(&invalid)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("between 0 and 255"), "{stderr}");
    assert!(!invalid.exists());
}

#[test]
fn i_rejects_unknown_model_and_runtime_errors_exit_one() {
    let (_dir, home, _extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");

    let out = work.path().join("unknown-model.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("no-such-model")
        .arg(&input)
        .arg(&out)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("no-such-model"), "{stderr}");
    assert!(stderr.contains("Choose from:"), "{stderr}");
    assert!(stderr.contains("bria-rmbg"), "{stderr}");
    assert!(!out.exists());

    // A known model that fails to load (custom model without model_path) is a
    // runtime error: exit code 1 and no output file.
    let out = work.path().join("missing-model-path.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg(&input)
        .arg(&out)
        .output()
        .expect("run rembg i");
    assert_eq!(output.status.code(), Some(1));
    let stderr = text(&output.stderr);
    assert!(stderr.contains("model_path is required"), "{stderr}");
    assert!(!out.exists());
}

#[test]
fn i_accepts_shared_processing_flags_and_putalpha() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let input = work.path().join("input.png");
    std::fs::copy(fixture("tiny.png"), &input).expect("copy input");
    let out = work.path().join("processed.png");

    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-a")
        .arg("-af")
        .arg("250")
        .arg("-ab")
        .arg("5")
        .arg("-ae")
        .arg("3")
        .arg("-ppm")
        .arg("-dc")
        .arg(&input)
        .arg(&out)
        .output()
        .expect("run rembg i");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded =
        image::load_from_memory(&std::fs::read(&out).expect("read output")).expect("decode");
    assert_eq!((decoded.width(), decoded.height()), (8, 8));

    let extras_with_putalpha = serde_json::json!({
        "model_path": serde_json::from_str::<serde_json::Value>(&extras)
            .expect("parse extras")["model_path"]
            .clone(),
        "putalpha": true
    })
    .to_string();
    let out_putalpha = work.path().join("putalpha.png");
    let output = base_command(&home)
        .arg("i")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras_with_putalpha)
        .arg(&input)
        .arg(&out_putalpha)
        .output()
        .expect("run rembg i");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let decoded = image::load_from_memory(&std::fs::read(&out_putalpha).expect("read output"))
        .expect("decode");
    assert_eq!((decoded.width(), decoded.height()), (8, 8));
}

// ---------------------------------------------------------------------------
// b command
// ---------------------------------------------------------------------------

#[test]
fn b_writes_numbered_frames_from_stdin() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let spec = work.path().join("frames").join("frame-%d.png");

    let mut frames = Vec::new();
    frames.extend(rgb_frame(4, 2, [255, 0, 0]));
    frames.extend(rgb_frame(4, 2, [0, 255, 0]));
    frames.extend(rgb_frame(4, 2, [0, 0, 255]));

    let mut command = base_command(&home);
    command
        .arg("b")
        .arg("4")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-o")
        .arg(&spec);
    let output = run_with_stdin(command, &frames);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(output.stdout.is_empty());
    for index in 0..3 {
        let path = work
            .path()
            .join("frames")
            .join(format!("frame-{index}.png"));
        let bytes = std::fs::read(&path).unwrap_or_else(|_| panic!("missing {}", path.display()));
        assert_eq!(&bytes[..PNG_SIGNATURE.len()], PNG_SIGNATURE);
        let decoded = image::load_from_memory(&bytes).expect("decode frame");
        assert_eq!((decoded.width(), decoded.height()), (4, 2));
        assert_eq!(decoded.color(), ColorType::Rgba8);
    }
    assert!(!work.path().join("frames").join("frame-3.png").exists());
}

#[test]
fn b_expands_tilde_and_creates_parent_with_percent_home() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let fake_home = work.path().join("100% home");
    std::fs::create_dir_all(&fake_home).expect("create fake home");

    let mut command = base_command(&home);
    command
        .env("HOME", &fake_home)
        .env("USERPROFILE", &fake_home)
        .arg("b")
        .arg("2")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-o")
        .arg("~/video/frame-%03d.png");
    let output = run_with_stdin(command, &vec![0u8; 12]);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let frame = fake_home.join("video").join("frame-000.png");
    let bytes = std::fs::read(&frame).expect("read frame from expanded home");
    let decoded = image::load_from_memory(&bytes).expect("decode frame");
    assert_eq!((decoded.width(), decoded.height()), (2, 2));
    assert_eq!(&bytes[..PNG_SIGNATURE.len()], PNG_SIGNATURE);
}

#[test]
fn b_supports_percent_escape_and_u_specifier() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let spec = work.path().join("100%%-%03u.png");

    let mut command = base_command(&home);
    command
        .arg("b")
        .arg("2")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-o")
        .arg(&spec);
    let output = run_with_stdin(command, &vec![10u8; 12]);
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(work.path().join("100%-000.png").exists());
}

#[test]
fn b_writes_concatenated_pngs_to_stdout() {
    let (_dir, home, extras) = model_home();
    let mut frames = Vec::new();
    frames.extend(rgb_frame(4, 2, [255, 0, 0]));
    frames.extend(rgb_frame(4, 2, [0, 255, 0]));

    let mut command = base_command(&home);
    command
        .arg("b")
        .arg("4")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras);
    let output = run_with_stdin(command, &frames);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(output.stdout.starts_with(PNG_SIGNATURE));
    let pngs = split_pngs(&output.stdout);
    assert_eq!(pngs.len(), 2, "expected two concatenated PNG frames");
    for png in pngs {
        assert!(
            png.ends_with(PNG_IEND),
            "frame has unexpected trailing data or logs"
        );
        let decoded = image::load_from_memory(png).expect("decode png frame");
        assert_eq!((decoded.width(), decoded.height()), (4, 2));
    }
}

#[test]
fn b_ignores_partial_trailing_frame() {
    let (_dir, home, extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let spec = work.path().join("frame-%d.png");

    let mut frames = Vec::new();
    frames.extend(rgb_frame(4, 2, [255, 0, 0]));
    frames.extend(rgb_frame(4, 2, [0, 255, 0]));
    frames.extend_from_slice(&[1, 2, 3, 4, 5]); // partial trailing frame

    let mut command = base_command(&home);
    command
        .arg("b")
        .arg("4")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg(&extras)
        .arg("-o")
        .arg(&spec);
    let output = run_with_stdin(command, &frames);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(work.path().join("frame-0.png").exists());
    assert!(work.path().join("frame-1.png").exists());
    assert!(!work.path().join("frame-2.png").exists());
}

#[test]
fn b_rejects_sizes_below_one_before_loading_model() {
    let (_dir, home, _extras) = model_home();
    let cases: [&[&str]; 3] = [
        &["-m", "u2net_custom", "0", "2"],
        &["-m", "u2net_custom", "4", "0"],
        &["-m", "u2net_custom", "--", "-2", "2"],
    ];

    for args in cases {
        let mut command = base_command(&home);
        command.arg("b").args(args);
        let output = run_with_stdin(command, b"");
        assert_eq!(
            output.status.code(),
            Some(2),
            "args {args:?} stderr: {}",
            text(&output.stderr)
        );
        let stderr = text(&output.stderr);
        assert!(
            stderr.contains("must be at least 1"),
            "args {args:?}: {stderr}"
        );
    }
}

#[test]
fn b_rejects_invalid_extras_before_loading_model_or_creating_output() {
    let (_dir, home, _extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");
    let output_dir = work.path().join("newdir");
    let spec = output_dir.join("frame-%d.png");

    let mut command = base_command(&home);
    command
        .arg("b")
        .arg("4")
        .arg("2")
        .arg("-m")
        .arg("u2net_custom")
        .arg("-x")
        .arg("{not json")
        .arg("-o")
        .arg(&spec);
    let output = run_with_stdin(command, b"");

    assert_eq!(output.status.code(), Some(2));
    let stderr = text(&output.stderr);
    assert!(
        stderr.contains("extras must be a valid JSON string"),
        "{stderr}"
    );
    assert!(!output_dir.exists(), "output directory must not be created");
}

#[test]
fn b_rejects_invalid_output_specifier_before_loading_model() {
    let (_dir, home, _extras) = model_home();
    let work = tempfile::tempdir().expect("tempdir");

    for (index, spec) in [
        "frame.png",
        "frame-%s.png",
        "frame-%q.png",
        "frame-%",
        "frame-%d-%d.png",
        "frame-%%",
    ]
    .into_iter()
    .enumerate()
    {
        let dir = work.path().join(format!("bad-{index}"));
        let full_spec = dir.join(spec);
        let mut command = base_command(&home);
        command
            .arg("b")
            .arg("2")
            .arg("2")
            .arg("-m")
            .arg("u2net_custom")
            .arg("-o")
            .arg(&full_spec);
        let output = run_with_stdin(command, b"");
        assert_eq!(
            output.status.code(),
            Some(2),
            "spec {spec} stderr: {}",
            text(&output.stderr)
        );
        let stderr = text(&output.stderr);
        assert!(stderr.contains("specifier"), "spec {spec}: {stderr}");
        assert!(!dir.exists(), "spec {spec} must not create output dir");
    }
}

// ---------------------------------------------------------------------------
// d command
// ---------------------------------------------------------------------------

#[test]
fn d_skips_remote_models() {
    let (_dir, home, _extras) = model_home();
    let output = base_command(&home)
        .arg("d")
        .arg("atlascloud")
        .output()
        .expect("run rembg d");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("Skipping atlascloud: remote backend, nothing to download"),
        "{stdout}"
    );
}

#[test]
fn d_unknown_model_exits_one() {
    let (_dir, home, _extras) = model_home();
    let output = base_command(&home)
        .arg("d")
        .arg("no-such-model")
        .output()
        .expect("run rembg d");
    assert_eq!(output.status.code(), Some(1));
    let combined = format!("{}{}", text(&output.stdout), text(&output.stderr));
    assert!(
        combined.contains("Error: no model found: no-such-model"),
        "{combined}"
    );
}

#[test]
fn d_custom_model_reports_error_and_continues() {
    let (_dir, home, _extras) = model_home();
    let output = base_command(&home)
        .arg("d")
        .arg("u2net_custom")
        .output()
        .expect("run rembg d");
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("Downloading model: u2net_custom"),
        "{stdout}"
    );
    assert!(stdout.contains("Error downloading model:"), "{stdout}");
    assert!(stdout.contains("model_path is required"), "{stdout}");
}

// ---------------------------------------------------------------------------
// m command (ports tests/test_migrate.py)
// ---------------------------------------------------------------------------

struct MigrateLayout {
    _tmp: TempDir,
    root: PathBuf,
    legacy: PathBuf,
    new: PathBuf,
}

fn migrate_layout() -> MigrateLayout {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().to_path_buf();
    let legacy_base = root.join("legacy_base");
    let legacy = legacy_base.join(".u2net");
    std::fs::create_dir_all(&legacy).expect("create legacy dir");
    let new = root.join("new");

    std::fs::write(legacy.join("u2net.onnx"), "u2net").expect("write u2net");
    std::fs::write(legacy.join("silueta.onnx"), "silueta").expect("write silueta");
    std::fs::write(legacy.join("sam_vit_b_01ec64.encoder.onnx"), "enc").expect("write sam enc");
    std::fs::write(legacy.join("sam_vit_b_01ec64.decoder.onnx"), "dec").expect("write sam dec");
    std::fs::write(legacy.join("unknown-thing.onnx"), "mystery").expect("write unknown");
    std::fs::write(legacy.join("tmpABC123"), "interrupted download").expect("write orphan");

    MigrateLayout {
        _tmp: tmp,
        root,
        legacy,
        new,
    }
}

fn migrate_command(layout: &MigrateLayout) -> Command {
    let mut command = Command::new(bin());
    command
        .env("REMBG_HOME", &layout.new)
        .env("XDG_DATA_HOME", layout.root.join("legacy_base"))
        .env("U2NET_HOME", "")
        .env_remove("MODEL_CHECKSUM_DISABLED");
    command
}

fn run_m(layout: &MigrateLayout, args: &[&str]) -> Output {
    let mut command = migrate_command(layout);
    command.arg("m").args(args);
    command.output().expect("run rembg m")
}

#[test]
fn m_dry_run_touches_nothing() {
    let layout = migrate_layout();
    let output = run_m(&layout, &["--dry-run"]);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(stdout.contains("[dry-run]"), "{stdout}");
    assert!(
        stdout.contains("[dry-run] migrated 4 file(s), reclaimed 0, skipped 1, orphans 1"),
        "{stdout}"
    );
    assert!(!layout.new.exists());
    assert_eq!(
        std::fs::read_dir(&layout.legacy)
            .expect("read legacy")
            .count(),
        6
    );
}

#[test]
fn m_dry_run_with_delete_and_clean_touches_nothing() {
    let layout = migrate_layout();
    let output = run_m(
        &layout,
        &["--dry-run", "--delete-source", "--clean-orphans"],
    );

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("[dry-run] removing orphan tmpABC123"),
        "{stdout}"
    );
    assert!(!layout.new.exists());
    assert_eq!(
        std::fs::read_dir(&layout.legacy)
            .expect("read legacy")
            .count(),
        6
    );
}

#[test]
fn m_migrate_copies_into_per_model_dirs() {
    let layout = migrate_layout();
    let output = run_m(&layout, &[]);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert_eq!(
        std::fs::read_to_string(layout.new.join("models").join("u2net").join("u2net.onnx"))
            .expect("read migrated u2net"),
        "u2net"
    );
    assert!(
        layout
            .new
            .join("models")
            .join("silueta")
            .join("silueta.onnx")
            .exists()
    );

    let sam_dir = layout.new.join("models").join("sam");
    assert!(sam_dir.join("sam_vit_b_01ec64.encoder.onnx").exists());
    assert!(sam_dir.join("sam_vit_b_01ec64.decoder.onnx").exists());
    assert!(!layout.new.join("models").join("unknown-thing").exists());

    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("migrated 4 file(s), reclaimed 0, skipped 1, orphans 1"),
        "{stdout}"
    );
    assert!(stdout.contains("--delete-source"), "{stdout}");
}

#[test]
fn m_migrate_keeps_originals_by_default() {
    let layout = migrate_layout();
    let output = run_m(&layout, &[]);
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(layout.legacy.join("u2net.onnx").exists());
    assert!(layout.legacy.join("silueta.onnx").exists());
}

#[test]
fn m_unrecognised_files_are_never_moved() {
    let layout = migrate_layout();
    let output = run_m(&layout, &["--delete-source", "--clean-orphans"]);
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));

    assert!(layout.legacy.join("unknown-thing.onnx").exists());
    assert!(!layout.new.join("models").join("unknown-thing").exists());
    assert!(!layout.legacy.join("tmpABC123").exists());
    assert!(!layout.legacy.join("u2net.onnx").exists());
    assert!(
        layout
            .new
            .join("models")
            .join("u2net")
            .join("u2net.onnx")
            .exists()
    );
    let stdout = text(&output.stdout);
    assert!(stdout.contains("unrecognised file"), "{stdout}");
}

#[test]
fn m_orphans_are_kept_unless_asked() {
    let layout = migrate_layout();
    let output = run_m(&layout, &[]);
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(layout.legacy.join("tmpABC123").exists());
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains(
            "found 1 leftover download file(s) totalling 0.0 MB; pass --clean-orphans to delete them"
        ),
        "{stdout}"
    );
}

#[test]
fn m_clean_orphans_removes_them() {
    let layout = migrate_layout();
    let output = run_m(&layout, &["--clean-orphans"]);
    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert!(!layout.legacy.join("tmpABC123").exists());
    let stdout = text(&output.stdout);
    assert!(stdout.contains("removing orphan tmpABC123"), "{stdout}");
}

#[test]
fn m_migrate_is_idempotent() {
    let layout = migrate_layout();
    let first = run_m(&layout, &[]);
    let second = run_m(&layout, &[]);

    assert!(first.status.success(), "stderr: {}", text(&first.stderr));
    assert!(second.status.success(), "stderr: {}", text(&second.stderr));
    assert!(text(&second.stdout).contains("migrated 0 file(s)"));
}

#[test]
fn m_second_pass_reclaims_already_migrated_files() {
    let layout = migrate_layout();
    let first = run_m(&layout, &[]);
    assert!(first.status.success(), "stderr: {}", text(&first.stderr));
    assert!(layout.legacy.join("u2net.onnx").exists());

    let second = run_m(&layout, &["--delete-source"]);
    assert!(second.status.success(), "stderr: {}", text(&second.stderr));
    assert!(!layout.legacy.join("u2net.onnx").exists());
    assert!(!layout.legacy.join("silueta.onnx").exists());
    assert!(!layout.legacy.join("sam_vit_b_01ec64.encoder.onnx").exists());
    assert!(
        layout
            .new
            .join("models")
            .join("u2net")
            .join("u2net.onnx")
            .exists()
    );
    let stdout = text(&second.stdout);
    assert!(
        stdout.contains("removing u2net.onnx from the legacy directory (already migrated"),
        "{stdout}"
    );
    assert!(
        stdout.contains("reclaimed 4"),
        "expected all four migrated files reclaimed: {stdout}"
    );
}

#[test]
fn m_mismatched_copy_is_left_alone() {
    let layout = migrate_layout();
    let first = run_m(&layout, &[]);
    assert!(first.status.success(), "stderr: {}", text(&first.stderr));

    let dst = layout.new.join("models").join("u2net").join("u2net.onnx");
    std::fs::write(&dst, "").expect("truncate destination");

    let second = run_m(&layout, &["--delete-source"]);
    assert!(second.status.success(), "stderr: {}", text(&second.stderr));
    assert!(layout.legacy.join("u2net.onnx").exists());
    let stdout = text(&second.stdout);
    assert!(
        stdout.contains("skipped u2net.onnx: already present in the new layout"),
        "{stdout}"
    );
}

#[test]
fn m_same_size_different_content_is_left_alone() {
    let layout = migrate_layout();
    let first = run_m(&layout, &[]);
    assert!(first.status.success(), "stderr: {}", text(&first.stderr));

    let dst = layout.new.join("models").join("u2net").join("u2net.onnx");
    // Same byte length as the source ("u2net"), different content.
    std::fs::write(&dst, "U2NET").expect("corrupt destination with same size");
    assert_eq!(
        std::fs::metadata(&dst).expect("dst metadata").len(),
        std::fs::metadata(layout.legacy.join("u2net.onnx"))
            .expect("src metadata")
            .len()
    );

    let second = run_m(&layout, &["--delete-source"]);
    assert!(second.status.success(), "stderr: {}", text(&second.stderr));
    assert!(
        layout.legacy.join("u2net.onnx").exists(),
        "source must be kept when destination content differs"
    );
    let stdout = text(&second.stdout);
    assert!(
        stdout.contains("skipped u2net.onnx: already present in the new layout"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("removing u2net.onnx"),
        "u2net.onnx must not be reclaimed: {stdout}"
    );
    assert!(
        stdout.contains("reclaimed 3"),
        "the three identical files should still be reclaimed: {stdout}"
    );
}

#[test]
fn m_missing_legacy_dir_is_not_an_error() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let output = Command::new(bin())
        .arg("m")
        .env("REMBG_HOME", root.join("new"))
        .env("XDG_DATA_HOME", root.join("nothing_here"))
        .env("U2NET_HOME", "")
        .output()
        .expect("run rembg m");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let combined = format!("{}{}", text(&output.stdout), text(&output.stderr));
    assert!(combined.contains("nothing to migrate"), "{combined}");
}

#[test]
fn m_empty_legacy_dir_reports_nothing_to_migrate() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path();
    let legacy = root.join("legacy_base").join(".u2net");
    std::fs::create_dir_all(&legacy).expect("create legacy");
    let output = Command::new(bin())
        .arg("m")
        .env("REMBG_HOME", root.join("new"))
        .env("XDG_DATA_HOME", root.join("legacy_base"))
        .env("U2NET_HOME", "")
        .output()
        .expect("run rembg m");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stdout = text(&output.stdout);
    assert!(stdout.contains("is empty; nothing to migrate."), "{stdout}");
}

#[test]
fn m_same_source_and_target_is_refused() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let shared = tmp.path().join("shared");
    std::fs::create_dir_all(&shared).expect("create shared");
    let output = Command::new(bin())
        .arg("m")
        .env("U2NET_HOME", &shared)
        .env_remove("REMBG_HOME")
        .env_remove("XDG_DATA_HOME")
        .output()
        .expect("run rembg m");

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    let stderr = text(&output.stderr);
    assert!(
        stderr.contains("Legacy and current directories are the same"),
        "{stderr}"
    );
    assert!(stderr.contains("nothing to migrate"), "{stderr}");
}
