#![allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;

use image::{Rgb, RgbImage};
use md5::{Digest, Md5};
use rembg_core::error::RembgError;
use rembg_core::sam::{
    MAX_PROMPT_MARKS, PromptMark, SAM_CHECKSUMS, SAM_MODELS, apply_coords,
    assemble_sidecar_from_parts, download_models, file_matches_hash, get_input_points,
    get_preprocess_shape, invert_3x3, known_hash, sidecar_checksum_path, validate_prompt,
    verify_existing_file, verify_existing_sidecar, verify_sidecar_checksum, warp_affine_f64,
    warp_affine_rgb, write_sidecar_checksum,
};
use rembg_core::session::SessionOptions;
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Allowlist and checksum tests (ported from tests/test_sam_model_allowlist.py)
// ---------------------------------------------------------------------------

#[test]
fn allowlist_holds_only_published_checkpoints() {
    assert_eq!(
        SAM_MODELS,
        &["sam_vit_b_01ec64", "sam_vit_l_0b3195", "sam_vit_h_4b8939"]
    );
    let mut sorted = SAM_MODELS.to_vec();
    sorted.sort_unstable();
    assert_eq!(
        sorted,
        vec!["sam_vit_b_01ec64", "sam_vit_h_4b8939", "sam_vit_l_0b3195"]
    );
}

#[test]
fn download_models_rejects_injected_names() {
    let injected = [
        "../../../../etc/rembg_evil",
        "sam_vit_b_01ec64/../../../evil",
        "sam_vit_b_01ec64#/../../evil",
        "/etc/passwd",
        "sam_vit_b_01ec64\0evil",
        "",
    ];
    for sam_model in injected {
        let options = SessionOptions {
            sam_model: Some(sam_model.to_string()),
            ..SessionOptions::default()
        };
        // paths/download are todo!() stubs in this worktree; validation must
        // happen first so this returns an error instead of panicking.
        match download_models(&options) {
            Err(RembgError::InvalidInput(message)) | Err(RembgError::Other(message)) => {
                assert!(
                    message.contains("unknown sam_model"),
                    "unexpected message for {sam_model:?}: {message}"
                );
                for expected in SAM_MODELS {
                    assert!(
                        message.contains(*expected),
                        "message did not list {expected}: {message}"
                    );
                }
                assert!(
                    message.contains("sam_vit_b_01ec64, sam_vit_h_4b8939, sam_vit_l_0b3195"),
                    "expected sorted model names in message: {message}"
                );
            }
            Err(other) => panic!("unexpected error for {sam_model:?}: {other}"),
            Ok(paths) => panic!("injected sam_model {sam_model:?} was accepted: {paths:?}"),
        }
    }
}

#[test]
fn every_allowed_model_has_pinned_checksums() {
    for model in SAM_MODELS {
        for part in ["encoder", "decoder"] {
            for suffix in [".onnx", ".quant.onnx"] {
                let fname = format!("{model}.{part}{suffix}");
                let hash = SAM_CHECKSUMS
                    .iter()
                    .find(|(name, _)| *name == fname.as_str())
                    .map(|(_, hash)| *hash)
                    .unwrap_or_else(|| panic!("missing checksum for {fname}"));
                assert!(
                    hash.starts_with("md5:"),
                    "checksum for {fname} is not md5: {hash}"
                );
                assert_eq!(hash.len(), 4 + 32, "unexpected digest length for {fname}");
            }
        }
    }
}

#[test]
fn vit_h_sidecar_blobs_are_pinned() {
    for i in 1..=3 {
        let fname = format!("sam_vit_h_4b8939.encoder_data.{i}.bin");
        let hash = SAM_CHECKSUMS
            .iter()
            .find(|(name, _)| *name == fname.as_str())
            .map(|(_, hash)| *hash)
            .unwrap_or_else(|| panic!("missing checksum for {fname}"));
        assert!(
            hash.starts_with("md5:"),
            "checksum for {fname} is not md5: {hash}"
        );
        assert_eq!(hash.len(), 4 + 32, "unexpected digest length for {fname}");
    }
}

#[test]
fn checksums_cover_only_allowed_models() {
    assert_eq!(SAM_CHECKSUMS.len(), 15);
    for (fname, hash) in SAM_CHECKSUMS {
        assert!(
            SAM_MODELS
                .iter()
                .any(|model| fname.starts_with(&format!("{model}."))),
            "checksum for unknown model asset: {fname}"
        );
        assert!(hash.starts_with("md5:"), "non-md5 checksum for {fname}");
    }
    let mut names: Vec<&str> = SAM_CHECKSUMS.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(
        names.len(),
        SAM_CHECKSUMS.len(),
        "duplicate checksum entries"
    );
}

#[test]
fn known_hash_looks_up_pinned_digests() {
    let disabled = std::env::var_os("MODEL_CHECKSUM_DISABLED").is_some();
    for (fname, expected) in SAM_CHECKSUMS {
        let actual = known_hash(fname);
        if disabled {
            assert_eq!(actual, None);
        } else {
            assert_eq!(actual, Some(*expected));
        }
    }
    assert_eq!(known_hash("not-a-sam-asset.onnx"), None);
}

fn md5_hex(data: &[u8]) -> String {
    let mut hasher = Md5::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[test]
fn file_matches_hash_accepts_matching_digest_and_rejects_mismatch() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let file = temp.path().join("asset.bin");
    let data = b"sam checksum payload";
    std::fs::write(&file, data).expect("write asset");

    let matching = format!("md5:{}", md5_hex(data));
    assert!(file_matches_hash(&file, &matching).expect("valid hash spec"));
    let uppercase = format!("MD5:{}", md5_hex(data).to_uppercase());
    assert!(file_matches_hash(&file, &uppercase).expect("uppercase hash spec"));

    let mismatched = format!("md5:{}", "0".repeat(32));
    assert!(!file_matches_hash(&file, &mismatched).expect("valid hash spec"));
    assert!(file_matches_hash(&file, "md5:not-a-digest").is_err());
}

#[test]
fn verify_existing_file_rejects_tampered_sam_asset() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let fname = "sam_vit_b_01ec64.encoder.onnx";
    let file = temp.path().join(fname);
    std::fs::write(&file, b"tampered encoder").expect("write asset");

    if std::env::var_os("MODEL_CHECKSUM_DISABLED").is_some() {
        assert!(verify_existing_file(fname, &file));
    } else {
        assert!(!verify_existing_file(fname, &file));
    }
    assert!(!verify_existing_file(
        fname,
        &temp.path().join("missing.onnx")
    ));
}

// ---------------------------------------------------------------------------
// Pure preprocessing / geometry helpers
// ---------------------------------------------------------------------------

#[test]
fn get_preprocess_shape_preserves_aspect_and_rounds() {
    assert_eq!(get_preprocess_shape(1000, 500, 1024), (1024, 512));
    assert_eq!(get_preprocess_shape(500, 1000, 1024), (512, 1024));
    assert_eq!(get_preprocess_shape(1, 1, 1024), (1024, 1024));
    assert_eq!(get_preprocess_shape(4, 1, 10), (10, 3));
    assert_eq!(get_preprocess_shape(3, 2, 2), (2, 1));
    assert_eq!(get_preprocess_shape(684, 1024, 1024), (684, 1024));
    assert_eq!(get_preprocess_shape(0, 0, 1024), (0, 0));
}

#[test]
fn apply_coords_scales_coordinates() {
    let scaled = apply_coords(&[[100.0, 50.0]], (1000, 500), 1024);
    assert_eq!(scaled.len(), 1);
    assert!((scaled[0][0] - 102.4).abs() < 1e-9);
    assert!((scaled[0][1] - 51.2).abs() < 1e-9);

    // The Python decoder passes _INPUT_SIZE=(684, 1024) with target 1024,
    // which is an identity scaling.
    let identity = apply_coords(&[[12.0, 34.0], [0.0, 0.0]], (684, 1024), 1024);
    assert_eq!(identity, vec![[12.0, 34.0], [0.0, 0.0]]);

    let multiple = apply_coords(&[[0.0, 0.0], [1.0, 1.0]], (100, 100), 50);
    assert_eq!(multiple, vec![[0.0, 0.0], [0.5, 0.5]]);
}

#[test]
fn warp_affine_rgb_identity_translation_and_scale() {
    let image = RgbImage::from_fn(3, 2, |x, y| {
        let value = (x * 10 + y * 100) as u8;
        Rgb([value, value.wrapping_add(1), value.wrapping_add(2)])
    });

    let identity = warp_affine_rgb(&image, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 3, 2);
    assert_eq!(identity, image);

    // Translation right by one: destination x=0 samples source x=-1 (zero),
    // destination x=1..2 samples source x=0..1.
    let translated = warp_affine_rgb(&image, &[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], 3, 2);
    for y in 0..2 {
        assert_eq!(translated.get_pixel(0, y), &Rgb([0, 0, 0]));
        for x in 1..3 {
            assert_eq!(translated.get_pixel(x, y), image.get_pixel(x - 1, y));
        }
    }

    // Scale by 2 from a 2x2 image into a 4x4 output.
    let square = RgbImage::from_fn(2, 2, |x, y| {
        let value = match (x, y) {
            (0, 0) => 10,
            (1, 0) => 20,
            (0, 1) => 30,
            _ => 40,
        };
        Rgb([value, value, value])
    });
    let scaled = warp_affine_rgb(&square, &[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], 4, 4);
    let red = |x, y| scaled.get_pixel(x, y)[0];
    assert_eq!(red(0, 0), 10);
    assert_eq!(red(1, 0), 15);
    assert_eq!(red(2, 0), 20);
    assert_eq!(red(3, 0), 0);
    assert_eq!(red(0, 1), 20);
    assert_eq!(red(1, 1), 25);
    assert_eq!(red(2, 1), 30);
    assert_eq!(red(3, 1), 0);
    assert_eq!(red(0, 2), 30);
    assert_eq!(red(1, 2), 35);
    assert_eq!(red(2, 2), 40);
    assert_eq!(red(3, 2), 0);
    for x in 0..4 {
        assert_eq!(red(x, 3), 0);
    }
}

#[test]
fn warp_affine_rgb_half_pixel_and_out_of_bounds() {
    // Two pixels: black then 100. Translation by 0.5 maps destination x=0 to
    // source x=-0.5 (outside -> 0), x=1 to 0.5 (bilinear average 50), x=2 to
    // 1.5 (outside -> 0).
    let row = RgbImage::from_fn(2, 1, |x, _| {
        let value = if x == 0 { 0 } else { 100 };
        Rgb([value, value, value])
    });
    let shifted = warp_affine_rgb(&row, &[[1.0, 0.0, 0.5], [0.0, 1.0, 0.0]], 3, 1);
    assert_eq!(shifted.get_pixel(0, 0)[0], 0);
    assert_eq!(shifted.get_pixel(1, 0)[0], 50);
    assert_eq!(shifted.get_pixel(2, 0)[0], 0);

    // Vertical half-pixel interpolation.
    let column = RgbImage::from_fn(1, 2, |_, y| {
        let value = if y == 0 { 0 } else { 100 };
        Rgb([value, value, value])
    });
    let shifted_down = warp_affine_rgb(&column, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.5]], 1, 3);
    assert_eq!(shifted_down.get_pixel(0, 0)[0], 0);
    assert_eq!(shifted_down.get_pixel(0, 1)[0], 50);
    assert_eq!(shifted_down.get_pixel(0, 2)[0], 0);
}

#[test]
fn warp_affine_f64_hwc_and_special_cases() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let identity = warp_affine_f64(&data, 3, 1, 2, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 3, 1);
    assert_eq!(identity, data);

    let gray = vec![10.0, 20.0, 30.0, 40.0];
    let scaled = warp_affine_f64(&gray, 2, 2, 1, &[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], 3, 3);
    assert_eq!(
        scaled,
        vec![10.0, 15.0, 20.0, 20.0, 25.0, 30.0, 30.0, 35.0, 40.0]
    );

    // Any coordinate outside [0, w-1] x [0, h-1] is constant zero, including
    // fractional coordinates just past the boundary.
    let translated = warp_affine_f64(&gray, 2, 2, 1, &[[1.0, 0.0, 0.25], [0.0, 1.0, 0.0]], 2, 2);
    assert_eq!(translated, vec![0.0, 17.5, 0.0, 37.5]);

    // Singular matrices and non-finite transforms return zeros rather than
    // panicking.
    let singular = warp_affine_f64(&gray, 2, 2, 1, &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 2, 2);
    assert_eq!(singular, vec![0.0; 4]);
    let nan_matrix = warp_affine_f64(
        &gray,
        2,
        2,
        1,
        &[[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]],
        2,
        2,
    );
    assert_eq!(nan_matrix, vec![0.0; 4]);

    // Empty input dimensions produce zeroed output.
    let empty = warp_affine_f64(&[], 0, 0, 3, &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 2, 1);
    assert_eq!(empty, vec![0.0; 6]);
}

#[test]
fn invert_3x3_handles_affine_and_singular_matrices() {
    let transform = [[2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]];
    let inverse = invert_3x3(&transform).expect("invertible transform");
    assert!((inverse[0][0] - 0.5).abs() < 1e-12);
    assert!((inverse[1][1] - 0.25).abs() < 1e-12);
    assert!((inverse[2][2] - 1.0).abs() < 1e-12);

    assert!(invert_3x3(&[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).is_none());
}

// ---------------------------------------------------------------------------
// Prompt validation and conversion
// ---------------------------------------------------------------------------

fn invalid_prompt_value(value: &Value) {
    let result = validate_prompt(Some(value), (100, 100));
    assert!(
        matches!(result, Err(RembgError::InvalidPrompt(_))),
        "expected InvalidPrompt for {value}, got {result:?}"
    );
}

#[test]
fn validate_prompt_defaults_to_image_centre() {
    let marks = validate_prompt(None, (100, 200)).expect("default prompt");
    assert_eq!(
        marks,
        vec![PromptMark {
            point: [100.0, 50.0],
            label: 1.0,
        }]
    );

    // Integer division, matching Python's int(width / 2), int(height / 2).
    let odd = validate_prompt(None, (101, 201)).expect("default prompt");
    assert_eq!(
        odd,
        vec![PromptMark {
            point: [100.0, 50.0],
            label: 1.0,
        }]
    );
}

#[test]
fn validate_prompt_accepts_point_and_rectangle_marks() {
    let point_prompt = json!([
        {"type": "point", "label": 1, "data": [400, 165]}
    ]);
    let marks = validate_prompt(Some(&point_prompt), (512, 512)).expect("point prompt");
    assert_eq!(
        marks,
        vec![PromptMark {
            point: [400.0, 165.0],
            label: 1.0,
        }]
    );

    let float_point = json!([
        {"type": "point", "label": 0, "data": [1.5, 2.25, 99], "extra": true}
    ]);
    let marks = validate_prompt(Some(&float_point), (512, 512)).expect("float point");
    assert_eq!(
        marks,
        vec![PromptMark {
            point: [1.5, 2.25],
            label: 0.0,
        }]
    );

    // fastjsonschema treats an integral JSON number like 1.0 as an integer.
    let integral_float_label = json!([
        {"type": "point", "label": 1.0, "data": [2, 3]}
    ]);
    let marks =
        validate_prompt(Some(&integral_float_label), (512, 512)).expect("integral float label");
    assert_eq!(
        marks,
        vec![PromptMark {
            point: [2.0, 3.0],
            label: 1.0,
        }]
    );

    let rectangle_prompt = json!([
        {"type": "rectangle", "label": 7, "data": [10, 20, 30, 40, 50]}
    ]);
    let marks = validate_prompt(Some(&rectangle_prompt), (512, 512)).expect("rectangle");
    assert_eq!(
        marks,
        vec![
            PromptMark {
                point: [10.0, 20.0],
                label: 2.0,
            },
            PromptMark {
                point: [30.0, 40.0],
                label: 3.0,
            },
        ]
    );

    let mixed = json!([
        {"type": "polygon"},
        {"type": "point", "label": 1, "data": [1, 2]},
        {"type": "rectangle", "data": [3, 4, 5, 6]},
        {"type": "unknown", "data": [7, 8]}
    ]);
    let marks = validate_prompt(Some(&mixed), (512, 512)).expect("mixed prompt");
    assert_eq!(marks.len(), 3);
    assert_eq!(marks[0].point, [1.0, 2.0]);
    assert_eq!(marks[1].point, [3.0, 4.0]);
    assert_eq!(marks[2].point, [5.0, 6.0]);

    let empty = validate_prompt(Some(&json!([])), (512, 512)).expect("empty prompt");
    assert!(empty.is_empty());
}

#[test]
fn validate_prompt_rejects_schema_violations() {
    invalid_prompt_value(&json!({"type": "point"}));
    invalid_prompt_value(&json!("not an array"));
    invalid_prompt_value(&json!(null));
    invalid_prompt_value(&json!(12));
    invalid_prompt_value(&json!([1]));
    invalid_prompt_value(&json!(["point"]));
    invalid_prompt_value(&json!([{"type": 1}]));
    invalid_prompt_value(&json!([{"type": null}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1.5, "data": [1, 2]}]));
    invalid_prompt_value(&json!([{"type": "point", "label": "1", "data": [1, 2]}]));
    invalid_prompt_value(&json!([{"type": "point", "label": true, "data": [1, 2]}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1, "data": "nope"}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1, "data": [1, "2"]}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1, "data": [1, null]}]));
    invalid_prompt_value(&json!([{"type": "rectangle", "data": [1, 2, "3", 4]}]));
    invalid_prompt_value(&json!([{"type": "unknown", "data": [1, true]}]));
}

#[test]
fn validate_prompt_rejects_malformed_point_and_rectangle_marks() {
    invalid_prompt_value(&json!([{"label": 1, "data": [1, 2]}]));
    invalid_prompt_value(&json!([{"data": [1, 2]}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1}]));
    invalid_prompt_value(&json!([{"type": "point", "label": 1, "data": [1]}]));
    invalid_prompt_value(&json!([{"type": "point", "data": [1, 2]}]));
    invalid_prompt_value(&json!([{"type": "rectangle"}]));
    invalid_prompt_value(&json!([{"type": "rectangle", "data": [1, 2, 3]}]));
}

#[test]
fn validate_prompt_rejects_too_many_marks() {
    let too_many: Vec<Value> = (0..=MAX_PROMPT_MARKS)
        .map(|index| json!({"type": "point", "label": 1, "data": [index % 100, index % 50]}))
        .collect();
    let result = validate_prompt(Some(&json!(too_many)), (100, 100));
    assert!(
        matches!(result, Err(RembgError::InvalidPrompt(_))),
        "{result:?}"
    );
    let message = result.unwrap_err().to_string();
    assert!(message.contains("at most"), "{message}");
    assert!(message.contains(&MAX_PROMPT_MARKS.to_string()), "{message}");

    let at_limit: Vec<Value> = (0..MAX_PROMPT_MARKS)
        .map(|index| json!({"type": "point", "label": 1, "data": [index % 100, index % 50]}))
        .collect();
    let accepted = validate_prompt(Some(&json!(at_limit)), (100, 100)).expect("at limit");
    assert_eq!(accepted.len(), MAX_PROMPT_MARKS);

    // Ignored mark types still count toward the raw prompt mark cap.
    let ignored: Vec<Value> = (0..=MAX_PROMPT_MARKS)
        .map(|_| json!({"type": "polygon"}))
        .collect();
    assert!(matches!(
        validate_prompt(Some(&json!(ignored)), (100, 100)),
        Err(RembgError::InvalidPrompt(_))
    ));
}

#[test]
fn vit_h_sidecar_checksum_helpers_detect_tampering_and_reassemble() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let target = temp.path();
    let parts: Vec<PathBuf> = (0..3u8)
        .map(|index| {
            let path = target.join(format!("part-{index}.bin"));
            std::fs::write(&path, vec![b'a' + index; 17 + usize::from(index) * 5])
                .expect("write part");
            path
        })
        .collect();
    let expected: Vec<u8> = parts
        .iter()
        .flat_map(|path| std::fs::read(path).expect("read part"))
        .collect();

    let sidecar = target.join("sam_vit_h_4b8939.encoder_data.bin");
    let checksum = sidecar_checksum_path(&sidecar);
    assert_eq!(
        checksum,
        target.join("sam_vit_h_4b8939.encoder_data.bin.sha256")
    );

    assemble_sidecar_from_parts(target, &sidecar, &parts).expect("assemble");
    assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), expected);
    assert!(verify_sidecar_checksum(&sidecar, &checksum));
    let stored = std::fs::read_to_string(&checksum).expect("read checksum");
    assert_eq!(stored.trim().len(), 64);
    assert!(stored.trim().bytes().all(|byte| byte.is_ascii_hexdigit()));

    // Tamper sidecar -> rejected; reassembling from verified parts repairs it.
    let mut tampered = std::fs::read(&sidecar).expect("read sidecar");
    tampered[0] ^= 0xff;
    std::fs::write(&sidecar, &tampered).expect("tamper sidecar");
    assert!(!verify_sidecar_checksum(&sidecar, &checksum));
    assemble_sidecar_from_parts(target, &sidecar, &parts).expect("reassemble");
    assert_eq!(std::fs::read(&sidecar).expect("read sidecar"), expected);
    assert!(verify_sidecar_checksum(&sidecar, &checksum));

    // Tamper or remove metadata -> rejected; rewriting metadata repairs it.
    std::fs::write(&checksum, "0".repeat(64)).expect("tamper checksum");
    assert!(!verify_sidecar_checksum(&sidecar, &checksum));
    std::fs::remove_file(&checksum).expect("remove checksum");
    assert!(!verify_sidecar_checksum(&sidecar, &checksum));
    write_sidecar_checksum(&sidecar, &checksum).expect("write checksum");
    assert!(verify_sidecar_checksum(&sidecar, &checksum));

    // Missing sidecar is rejected even when metadata exists.
    let other = target.join("missing.bin");
    let other_checksum = sidecar_checksum_path(&other);
    std::fs::write(
        &other_checksum,
        std::fs::read(&checksum).expect("read checksum"),
    )
    .expect("write other checksum");
    assert!(!verify_sidecar_checksum(&other, &other_checksum));
}

#[test]
fn verify_existing_sidecar_requires_metadata_unless_checksums_disabled() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let sidecar = temp.path().join("sam_vit_h_4b8939.encoder_data.bin");
    std::fs::write(&sidecar, b"fake sidecar").expect("write sidecar");
    let disabled = std::env::var_os("MODEL_CHECKSUM_DISABLED").is_some();
    if disabled {
        assert!(verify_existing_sidecar(&sidecar));
    } else {
        assert!(!verify_existing_sidecar(&sidecar));
        write_sidecar_checksum(&sidecar, &sidecar_checksum_path(&sidecar)).expect("write checksum");
        assert!(verify_existing_sidecar(&sidecar));
    }
    assert!(!verify_existing_sidecar(&temp.path().join("missing.bin")));
}

#[test]
fn get_input_points_expands_marks_in_order() {
    let prompt = json!([
        {"type": "point", "label": 1, "data": [10, 20]},
        {"type": "rectangle", "data": [30, 40, 50, 60]},
        {"type": "point", "label": 0, "data": [70, 80]}
    ]);
    let marks = validate_prompt(Some(&prompt), (200, 200)).expect("valid prompt");
    let (points, labels) = get_input_points(&marks);
    assert_eq!(
        points,
        vec![[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]]
    );
    assert_eq!(labels, vec![1.0, 2.0, 3.0, 0.0]);

    let (empty_points, empty_labels) = get_input_points(&[]);
    assert!(empty_points.is_empty());
    assert!(empty_labels.is_empty());
}
