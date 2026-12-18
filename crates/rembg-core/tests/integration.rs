//! End-to-end integration tests using real ONNX Runtime inference.
//!
//! The tiny ONNX graphs in `tests/fixtures/onnx` are genuine ONNX models
//! executed by ONNX Runtime. They exercise the complete Rust pipeline (image
//! decode, normalization, ORT execution, mask post-processing, cutout, PNG
//! encoding) without downloading gigabyte checkpoints.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage};
use rembg_core::session::{PredictOptions, RemoveOptions, SessionOptions};
use rembg_core::{download_model, new_session, remove_bytes, remove_image, vitmatte};

static ENV_LOCK: Mutex<()> = Mutex::new(());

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

fn copy_fixture(source: &Path, destination: &Path) {
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::copy(source, destination).expect("copy fixture");
}

/// Run `body` with a clean, isolated rembg home directory.
fn with_home<T>(body: impl FnOnce(&Path) -> T) -> T {
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    std::fs::create_dir_all(&home).expect("create home");
    let result = temp_env::with_vars(
        [
            ("REMBG_HOME", Some(home.as_os_str())),
            ("U2NET_HOME", Some(std::ffi::OsStr::new(""))),
            ("XDG_DATA_HOME", Some(std::ffi::OsStr::new(""))),
            // These tests install tiny synthetic ONNX fixtures (or an
            // explicitly supplied local model) under pinned model filenames;
            // skip checksum verification so they never touch the network.
            ("MODEL_CHECKSUM_DISABLED", Some(std::ffi::OsStr::new("1"))),
        ],
        || body(&home),
    );
    result
}

fn custom_session(home: &Path, model_fixture: &str) -> (SessionOptions, rembg_core::BoxSession) {
    let model_path = home.join("models").join("custom").join("tiny.onnx");
    copy_fixture(&fixture(&format!("onnx/{model_fixture}")), &model_path);
    let options = SessionOptions {
        model_path: Some(model_path),
        ..SessionOptions::default()
    };
    let session = new_session("u2net_custom", &options).expect("load tiny u2net model");
    (options, session)
}

#[test]
fn tiny_u2net_custom_runs_full_pipeline() {
    with_home(|home| {
        let (_options, session) = custom_session(home, "tiny_u2net.onnx");
        let input = std::fs::read(fixture("tiny.png")).expect("read tiny png");
        let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())
            .expect("remove background");
        assert_eq!(&output[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = image::load_from_memory(&output).expect("decode output png");
        assert_eq!(decoded.width(), 8);
        assert_eq!(decoded.height(), 8);
        let rgba = decoded.to_rgba8();
        let alphas: Vec<u8> = rgba.pixels().map(|p| p[3]).collect();
        assert!(
            alphas.iter().any(|&a| a > 0),
            "tiny model should keep some foreground"
        );
    });
}

#[test]
fn tiny_u2net_only_mask_and_bgcolor() {
    with_home(|home| {
        let (_options, session) = custom_session(home, "tiny_u2net.onnx");
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(8, 8, |x, y| {
            Rgb([(x * 31) as u8, (y * 37) as u8, ((x + y) * 19) as u8])
        }));

        let only_mask = RemoveOptions {
            only_mask: true,
            bgcolor: Some([255, 255, 255, 255]),
            ..RemoveOptions::default()
        };
        let mask = remove_image(&image, session.as_ref(), &only_mask).expect("only mask");
        assert_eq!(mask.color(), image::ColorType::L8);
        assert_eq!(mask.width(), 8);

        let bg = RemoveOptions {
            bgcolor: Some([255, 255, 255, 255]),
            ..RemoveOptions::default()
        };
        let cutout = remove_image(&image, session.as_ref(), &bg).expect("bgcolor");
        assert_eq!(cutout.color(), image::ColorType::Rgba8);
        let rgba = cutout.to_rgba8();
        assert!(rgba.pixels().all(|p| p[3] == 255), "opaque background");
    });
}

#[test]
fn tiny_vitmatte_refines_a_mask_end_to_end() {
    with_home(|home| {
        let model = home
            .join("models")
            .join("vitmatte")
            .join("vitmatte-small-distinctions-646.onnx");
        copy_fixture(&fixture("onnx/tiny_vitmatte.onnx"), &model);

        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([120, 140, 160])));
        let mut mask = GrayImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let v = if (16..48).contains(&x) && (16..48).contains(&y) {
                    255
                } else {
                    0
                };
                mask.put_pixel(x, y, Luma([v]));
            }
        }
        let alpha =
            vitmatte::vitmatte_alpha(&image, &mask, None, 240, 10, 10).expect("run tiny vitmatte");
        assert_eq!(alpha.dimensions(), (64, 64));
        assert_eq!(alpha.get_pixel(32, 32)[0], 255);
        assert_eq!(alpha.get_pixel(0, 0)[0], 0);
        let unique: std::collections::BTreeSet<u8> = alpha.pixels().map(|p| p[0]).collect();
        assert!(
            unique.iter().any(|&v| v > 0 && v < 255),
            "trimap unknown band should be present, got {unique:?}"
        );
    });
}

#[test]
fn tiny_sam_session_prepares_and_predicts() {
    with_home(|home| {
        let sam_dir = home.join("models").join("sam");
        copy_fixture(
            &fixture("onnx/tiny_sam_encoder.onnx"),
            &sam_dir.join("sam_vit_b_01ec64.encoder.onnx"),
        );
        copy_fixture(
            &fixture("onnx/tiny_sam_decoder.onnx"),
            &sam_dir.join("sam_vit_b_01ec64.decoder.onnx"),
        );
        let session =
            rembg_core::sam::SamSession::new(&SessionOptions::default()).expect("load tiny sam");
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(40, 30, |x, y| {
            Rgb([(x * 5) as u8 + 20, (y * 7) as u8 + 20, 100])
        }));

        let masks =
            rembg_core::session::Session::predict(&session, &image, &PredictOptions::default())
                .expect("default sam prompt");
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].dimensions(), (40, 30));
        assert!(masks[0].pixels().all(|p| p[0] == 255));

        let prepared = session.prepare_image(&image).expect("prepare image");
        let point = serde_json::json!([{"type": "point", "data": [10, 10], "label": 1}]);
        let rect = serde_json::json!([
            {"type": "rectangle", "data": [5, 5, 20, 20]},
            {"type": "point", "data": [10, 10], "label": 0}
        ]);
        assert!(prepared.predict(Some(&point)).expect("point").len() == 1);
        assert!(prepared.predict(Some(&rect)).expect("rect").len() == 1);
        let bad = serde_json::json!({"not": "an array"});
        assert!(prepared.predict(Some(&bad)).is_err());
    });
}

#[test]
fn fp16_conversion_is_cached_and_keeps_io_float() {
    with_home(|home| {
        let source = home
            .join("models")
            .join("birefnet-general")
            .join("birefnet-general.onnx");
        copy_fixture(&fixture("onnx/tiny_fp16_source.onnx"), &source);

        let first = download_model("birefnet-general-fp16", &SessionOptions::default())
            .expect("convert fp16");
        let target = home
            .join("models")
            .join("birefnet-general-fp16")
            .join("birefnet-general-fp16.onnx");
        assert_eq!(first, target);
        assert!(target.is_file());
        assert!(std::fs::metadata(&target).expect("metadata").len() > 100);
        let first_modified = std::fs::metadata(&target)
            .expect("metadata")
            .modified()
            .expect("mtime");

        let second = download_model("birefnet-general-fp16", &SessionOptions::default())
            .expect("cached fp16");
        assert_eq!(second, target);
        let second_modified = std::fs::metadata(&target)
            .expect("metadata")
            .modified()
            .expect("mtime");
        assert_eq!(first_modified, second_modified);
    });
}

#[test]
fn real_u2netp_matches_python_reference_statistics() {
    // Opt-in test: set REMBG_U2NETP_PATH to a downloaded u2netp.onnx.
    let Ok(model_path) = std::env::var("REMBG_U2NETP_PATH") else {
        return;
    };
    with_home(|home| {
        let target = home.join("models").join("u2netp").join("u2netp.onnx");
        copy_fixture(Path::new(&model_path), &target);
        let session = new_session("u2netp", &SessionOptions::default()).expect("load u2netp");
        let input = std::fs::read(fixture("anime-girl-1.jpg")).expect("read fixture");
        let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())
            .expect("remove with real u2netp");
        let decoded = image::load_from_memory(&output).expect("decode output");
        assert_eq!((decoded.width(), decoded.height()), (850, 601));
        let rgba = decoded.to_rgba8();
        let alphas: Vec<u8> = rgba.pixels().map(|p| p[3]).collect();
        let min_alpha = *alphas.iter().min().expect("pixels");
        let max_alpha = *alphas.iter().max().expect("pixels");
        let coverage = alphas.iter().filter(|&&a| a > 127).count() as f64 / alphas.len() as f64;
        assert_eq!(min_alpha, 0);
        assert_eq!(max_alpha, 255);
        // Python rembg 2.x with u2netp on the same fixture: 0.19466 coverage.
        assert!(
            (coverage - 0.194_66).abs() < 0.03,
            "coverage {coverage:.5} drifted from Python reference 0.19466"
        );
    });
}

#[test]
fn real_u2netp_matches_python_golden_masks() {
    // Opt-in test: set REMBG_U2NETP_PATH to a downloaded u2netp.onnx.
    let Ok(model_path) = std::env::var("REMBG_U2NETP_PATH") else {
        return;
    };
    with_home(|home| {
        let target = home.join("models").join("u2netp").join("u2netp.onnx");
        copy_fixture(Path::new(&model_path), &target);
        let session = new_session("u2netp", &SessionOptions::default()).expect("load u2netp");
        for name in ["anime-girl-1", "car-1", "cloth-1", "plants-1"] {
            let input = std::fs::read(fixture(&format!("{name}.jpg"))).expect("read fixture");
            let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())
                .expect("remove with real u2netp");
            let decoded = image::load_from_memory(&output).expect("decode output");
            let actual = decoded.to_rgba8();
            let golden = image::open(fixture(&format!("u2netp-golden/{name}-alpha.png")))
                .expect("open golden alpha")
                .to_luma8();
            assert_eq!(
                actual.dimensions(),
                golden.dimensions(),
                "{name}: dimensions"
            );
            let mut intersection = 0_u64;
            let mut union = 0_u64;
            let mut diff_sum = 0_u64;
            let mut max_diff = 0_u8;
            for (&golden_alpha, pixel) in golden.as_raw().iter().zip(actual.pixels()) {
                let alpha = pixel[3];
                let g_fg = golden_alpha >= 128;
                let a_fg = alpha >= 128;
                if g_fg && a_fg {
                    intersection += 1;
                }
                if g_fg || a_fg {
                    union += 1;
                }
                let diff = golden_alpha.abs_diff(alpha);
                diff_sum += u64::from(diff);
                max_diff = max_diff.max(diff);
            }
            let pixels = u64::try_from(actual.pixels().len()).expect("pixel count");
            let iou = intersection as f64 / union.max(1) as f64;
            let mae = diff_sum as f64 / pixels as f64;
            assert!(
                iou >= 0.9995,
                "{name}: mask IoU {iou:.6} below 0.9995 (Python golden)"
            );
            assert!(
                mae <= 0.1,
                "{name}: alpha MAE {mae:.4}/255 above 0.1 (Python golden)"
            );
            assert!(
                max_diff <= 2,
                "{name}: alpha max diff {max_diff} above 2 (Python golden)"
            );
        }
    });
}

#[test]
fn custom_model_path_requires_argument_and_must_be_inside_home() {
    with_home(|home| {
        let missing = download_model("u2net_custom", &SessionOptions::default());
        assert!(missing.is_err());

        let outside = home.parent().expect("parent").join("outside.onnx");
        copy_fixture(&fixture("onnx/tiny_u2net.onnx"), &outside);
        let options = SessionOptions {
            model_path: Some(outside),
            ..SessionOptions::default()
        };
        let result = download_model("u2net_custom", &options);
        assert!(result.is_err(), "model_path outside home must be rejected");
    });
}
