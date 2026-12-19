//! Segment Anything (SAM) encoder/decoder session and prompt handling.

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{DynamicImage, GrayImage, Luma, RgbImage};
use serde_json::Value;

use crate::download;
use crate::error::{RembgError, Result};
use crate::image_ops::ensure_pixel_budget;
use crate::onnx::{OrtLoadOptions, OrtModel};
use crate::paths;
use crate::session::{Mask, PredictOptions, Session, SessionOptions};

pub const INPUT_HEIGHT: u32 = 684;
pub const INPUT_WIDTH: u32 = 1024;
pub const ENCODER_SIDE: u32 = 1024;

/// Maximum original image pixel count accepted by SAM.
///
/// Covers 4000x3000 (12M) while bounding the full-frame `f64` RGB source
/// conversion (~24 bytes/pixel) and mask warp buffers.
pub(crate) const MAX_SAM_INPUT_PIXELS: u64 = 12_000_000;
/// Maximum estimated float working-set bytes for a SAM affine warp (source
/// `f64` values plus destination `f64` values).
const MAX_SAM_WARP_BYTES: u64 = 512 * 1024 * 1024;

/// Check the estimated `f64` working-set budget for a SAM affine warp.
///
/// `warp_affine_f64` (and `warp_affine_rgb`, which converts the source image
/// to `f64`) allocates `source_pixels * channels` and
/// `output_pixels * channels` `f64` values at 8 bytes each.
fn ensure_sam_warp_budget(
    source_w: u32,
    source_h: u32,
    channels: usize,
    out_w: u32,
    out_h: u32,
    operation: &str,
) -> Result<()> {
    let channels = u64::try_from(channels)
        .map_err(|_| RembgError::InvalidInput(format!("{operation} channel count overflow")))?;
    let source_values = u64::from(source_w)
        .checked_mul(u64::from(source_h))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| RembgError::InvalidInput(format!("{operation} dimensions overflow")))?;
    let out_values = u64::from(out_w)
        .checked_mul(u64::from(out_h))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| {
            RembgError::InvalidInput(format!("{operation} output dimensions overflow"))
        })?;
    let estimated_bytes = source_values
        .checked_add(out_values)
        .and_then(|values| values.checked_mul(8))
        .ok_or_else(|| RembgError::InvalidInput(format!("{operation} memory estimate overflow")))?;
    if estimated_bytes > MAX_SAM_WARP_BYTES {
        return Err(RembgError::InvalidInput(format!(
            "{operation} requires about {} MiB of float working memory (limit {} MiB)",
            estimated_bytes.div_ceil(1024 * 1024),
            MAX_SAM_WARP_BYTES / (1024 * 1024)
        )));
    }
    Ok(())
}

const DEFAULT_SAM_MODEL: &str = "sam_vit_b_01ec64";
const RELEASE_URL: &str = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/";
const VIT_H_ENCODER_FNAME: &str = "sam_vit_h_4b8939.encoder.onnx";
const VIT_H_SIDECAR_FNAME: &str = "sam_vit_h_4b8939.encoder_data.bin";

/// Allowlisted SAM checkpoint names.
pub const SAM_MODELS: &[&str] = &["sam_vit_b_01ec64", "sam_vit_l_0b3195", "sam_vit_h_4b8939"];

/// Maximum number of prompt marks accepted per SAM request.
///
/// Rectangles expand into two points, so this bounds the decoder point tensors
/// to at most `2 * MAX_PROMPT_MARKS + 1` entries and rejects oversized prompt
/// payloads before tensor construction.
pub const MAX_PROMPT_MARKS: usize = 256;

/// md5 of every SAM release asset, keyed by filename.
///
/// `sam_model` reaches this module straight from the public `extras` payload
/// of `/api/remove`, and its value is interpolated into both download URLs and
/// local filenames, so a name outside [`SAM_MODELS`] is rejected before it can
/// steer a path or a URL. The digests pin what is fetched.
pub const SAM_CHECKSUMS: &[(&str, &str)] = &[
    (
        "sam_vit_b_01ec64.encoder.onnx",
        "md5:a780f8ba09bceceaa1435724ed354848",
    ),
    (
        "sam_vit_b_01ec64.decoder.onnx",
        "md5:c4218b16ec1cb09889fcd6eb7a42a7c9",
    ),
    (
        "sam_vit_b_01ec64.encoder.quant.onnx",
        "md5:26fc0e01d2fa34ed2d3f91259118482d",
    ),
    (
        "sam_vit_b_01ec64.decoder.quant.onnx",
        "md5:45391530307d1aee79b2a1507769e6c7",
    ),
    (
        "sam_vit_l_0b3195.encoder.onnx",
        "md5:6e7c5e3e97b50a9e833e55062ae35182",
    ),
    (
        "sam_vit_l_0b3195.decoder.onnx",
        "md5:dc760a2912862c05ec3ac2658162a1b5",
    ),
    (
        "sam_vit_l_0b3195.encoder.quant.onnx",
        "md5:83f7fe08c2f8b94b6d08c3e44cf1de0e",
    ),
    (
        "sam_vit_l_0b3195.decoder.quant.onnx",
        "md5:e78ca201f5ae92288945623f48088b7c",
    ),
    (
        "sam_vit_h_4b8939.encoder.onnx",
        "md5:2630bbbf7f256ff82455ecce70467734",
    ),
    (
        "sam_vit_h_4b8939.decoder.onnx",
        "md5:2241a15c7c5e5b6ac018223d1a795a94",
    ),
    (
        "sam_vit_h_4b8939.encoder.quant.onnx",
        "md5:391503beb5e5d7d1ae6f55d0cecabd50",
    ),
    (
        "sam_vit_h_4b8939.decoder.quant.onnx",
        "md5:4c86ebeecbe2e6325203b641b8702a5b",
    ),
    (
        "sam_vit_h_4b8939.encoder_data.1.bin",
        "md5:22316455879cd64f1414bc2cc84772ab",
    ),
    (
        "sam_vit_h_4b8939.encoder_data.2.bin",
        "md5:3ca4efe12cd9a686e60364a628546440",
    ),
    (
        "sam_vit_h_4b8939.encoder_data.3.bin",
        "md5:635041e6eac1c3e6ac7eceeef1ed1f38",
    ),
];

/// Return the pinned digest for a SAM release asset.
///
/// Returns `None` when `MODEL_CHECKSUM_DISABLED` is set, matching the Python
/// `known_hash` helper.
pub fn known_hash(fname: &str) -> Option<&'static str> {
    if paths::checksum_disabled() {
        return None;
    }
    SAM_CHECKSUMS
        .iter()
        .find_map(|&(name, hash)| (name == fname).then_some(hash))
}

/// Check whether `path` matches the expected `alg:digest` hash string.
///
/// Invalid hash specifications and unreadable files yield an error.
pub fn file_matches_hash(path: &Path, expected_hash: &str) -> Result<bool> {
    let spec = download::parse_hash(expected_hash)?;
    let actual = download::file_hash(path, spec.algorithm)?;
    Ok(actual == spec.digest)
}

/// Whether an existing SAM asset can be reused without downloading it again.
///
/// When checksum verification is enabled the file must match its pinned digest
/// from [`SAM_CHECKSUMS`]; a missing, unreadable, or mismatched file returns
/// `false` so the caller re-downloads it. When `MODEL_CHECKSUM_DISABLED` is set
/// any regular file is accepted, matching the historical behavior.
pub fn verify_existing_file(fname: &str, path: &Path) -> bool {
    if !is_regular_file(path) {
        return false;
    }
    let Some(expected) = known_hash(fname) else {
        return true;
    };
    file_matches_hash(path, expected).unwrap_or(false)
}

fn is_regular_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
}

/// Path of the SHA-256 metadata file stored next to an assembled `vit_h` sidecar.
pub fn sidecar_checksum_path(sidecar_path: &Path) -> PathBuf {
    let mut name = sidecar_path
        .file_name()
        .map_or_else(OsString::new, ToOwned::to_owned);
    name.push(".sha256");
    sidecar_path.with_file_name(name)
}

/// Verify a `vit_h` encoder data sidecar against its stored SHA-256 metadata.
///
/// Both files must be regular files and the metadata must contain the
/// lowercase or uppercase SHA-256 hex digest of the sidecar (optionally
/// prefixed with `sha256:`). This helper does not consult
/// `MODEL_CHECKSUM_DISABLED`.
pub fn verify_sidecar_checksum(sidecar_path: &Path, checksum_path: &Path) -> bool {
    if !is_regular_file(sidecar_path) || !is_regular_file(checksum_path) {
        return false;
    }
    let Ok(metadata) = std::fs::read_to_string(checksum_path) else {
        return false;
    };
    let expected = metadata.trim();
    let expected = expected.strip_prefix("sha256:").unwrap_or(expected);
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return false;
    }
    let expected = expected.to_ascii_lowercase();
    download::file_hash(sidecar_path, download::HashAlgorithm::Sha256)
        .is_ok_and(|actual| actual == expected)
}

/// Atomically write SHA-256 metadata for an assembled `vit_h` sidecar.
pub fn write_sidecar_checksum(sidecar_path: &Path, checksum_path: &Path) -> Result<()> {
    let digest = download::file_hash(sidecar_path, download::HashAlgorithm::Sha256)?;
    let parent = checksum_path.parent().unwrap_or_else(|| Path::new("."));
    let mut tmp = tempfile::Builder::new()
        .prefix(".sam_vit_h_sidecar_sha256.")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    {
        let mut writer = BufWriter::new(&mut tmp);
        writer.write_all(digest.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(checksum_path).map_err(|error| error.error)?;
    Ok(())
}

fn finalize_sidecar(tmp: tempfile::NamedTempFile, sidecar_path: &Path) -> Result<()> {
    tmp.as_file().sync_all()?;
    tmp.persist(sidecar_path).map_err(|error| error.error)?;
    write_sidecar_checksum(sidecar_path, &sidecar_checksum_path(sidecar_path))
}

/// Assemble a `vit_h` encoder data sidecar from verified part files and write
/// its SHA-256 metadata atomically.
///
/// The caller is responsible for verifying each part before passing its path.
pub fn assemble_sidecar_from_parts(
    target: &Path,
    sidecar_path: &Path,
    part_paths: &[PathBuf],
) -> Result<()> {
    let mut tmp = tempfile::Builder::new()
        .prefix(".sam_vit_h_4b8939.encoder_data.")
        .suffix(".tmp")
        .tempfile_in(target)?;
    {
        let mut writer = BufWriter::new(&mut tmp);
        for part_path in part_paths {
            let mut part_file = File::open(part_path)?;
            std::io::copy(&mut part_file, &mut writer)?;
        }
        writer.flush()?;
    }
    finalize_sidecar(tmp, sidecar_path)
}

/// Whether an existing `vit_h` sidecar is reusable.
///
/// With checksum verification enabled the sidecar must be a regular file whose
/// SHA-256 matches the adjacent `.sha256` metadata file. When
/// `MODEL_CHECKSUM_DISABLED` is set any regular file is accepted, matching the
/// historical behavior for other SAM assets.
pub fn verify_existing_sidecar(sidecar_path: &Path) -> bool {
    if !is_regular_file(sidecar_path) {
        return false;
    }
    if paths::checksum_disabled() {
        return true;
    }
    verify_sidecar_checksum(sidecar_path, &sidecar_checksum_path(sidecar_path))
}

fn vit_h_part_paths(target: &Path) -> Vec<(String, String, PathBuf)> {
    (1..=3u32)
        .map(|part| {
            let fname = format!("sam_vit_h_4b8939.encoder_data.{part}.bin");
            let url = format!("{RELEASE_URL}{fname}");
            let path = target.join(&fname);
            (fname, url, path)
        })
        .collect()
}

fn vit_h_parts_verified(target: &Path) -> bool {
    vit_h_part_paths(target)
        .iter()
        .all(|(fname, _, path)| verify_existing_file(fname, path))
}

fn assemble_vit_h_sidecar(target: &Path, sidecar_path: &Path) -> Result<()> {
    let mut tmp = tempfile::Builder::new()
        .prefix(".sam_vit_h_4b8939.encoder_data.")
        .suffix(".tmp")
        .tempfile_in(target)?;
    {
        let mut writer = BufWriter::new(&mut tmp);
        for (part_fname, part_url, part_path) in vit_h_part_paths(target) {
            download::retrieve(
                &part_url,
                known_hash(&part_fname),
                &part_fname,
                target,
                true,
            )?;
            let mut part_file = File::open(&part_path)?;
            std::io::copy(&mut part_file, &mut writer)?;
            drop(part_file);
            std::fs::remove_file(&part_path)?;
        }
        writer.flush()?;
    }
    finalize_sidecar(tmp, sidecar_path)
}

/// Validate `sam_model` before any filesystem or network work happens.
fn validate_sam_model(model_name: &str) -> Result<()> {
    if SAM_MODELS.contains(&model_name) {
        return Ok(());
    }
    let mut expected = SAM_MODELS.to_vec();
    expected.sort_unstable();
    Err(RembgError::InvalidInput(format!(
        "unknown sam_model {model_name:?}; expected one of {}",
        expected.join(", ")
    )))
}

/// Download SAM encoder/decoder files (plus the `vit_h` sidecar blob).
pub fn download_models(options: &SessionOptions) -> Result<(PathBuf, PathBuf)> {
    let model_name = options.sam_model.as_deref().unwrap_or(DEFAULT_SAM_MODEL);
    // Reject names outside the allowlist before touching paths or the network.
    validate_sam_model(model_name)?;

    let mut fname_encoder = format!("{model_name}.encoder.onnx");
    let mut fname_decoder = format!("{model_name}.decoder.onnx");
    if options.sam_quant {
        fname_encoder = format!("{model_name}.encoder.quant.onnx");
        fname_decoder = format!("{model_name}.decoder.quant.onnx");
    }

    let existing_encoder = paths::resolve_existing("sam", &fname_encoder)
        .filter(|path| verify_existing_file(&fname_encoder, path));
    let existing_decoder = paths::resolve_existing("sam", &fname_decoder)
        .filter(|path| verify_existing_file(&fname_decoder, path));

    // The large encoder loads `encoder_data.bin` as a sidecar from its own
    // directory, so encoder and blob have to stay together. Only reuse a
    // previous download when the whole set is present in one place and the
    // assembled sidecar matches its SHA-256 metadata. If the sidecar or its
    // metadata was tampered with, try rebuilding it from verified parts that
    // are already present before falling through to the download path.
    if let (Some(encoder), Some(decoder)) = (existing_encoder, existing_decoder) {
        let encoder_dir = encoder.parent();
        let same_dir = encoder_dir == decoder.parent();
        let needs_blob = fname_encoder == VIT_H_ENCODER_FNAME;
        if same_dir
            && needs_blob
            && let Some(dir) = encoder_dir
        {
            let sidecar_path = dir.join(VIT_H_SIDECAR_FNAME);
            if !verify_existing_sidecar(&sidecar_path) && vit_h_parts_verified(dir) {
                assemble_vit_h_sidecar(dir, &sidecar_path)?;
            }
        }
        let blob_ok = !needs_blob
            || encoder_dir
                .is_some_and(|dir| verify_existing_sidecar(&dir.join(VIT_H_SIDECAR_FNAME)));
        if same_dir && blob_ok {
            return Ok((encoder, decoder));
        }
    }

    let target = paths::model_dir("sam");
    std::fs::create_dir_all(&target)?;

    let encoder_url = format!("{RELEASE_URL}{fname_encoder}");
    download::retrieve(
        &encoder_url,
        known_hash(&fname_encoder),
        &fname_encoder,
        &target,
        true,
    )?;

    let decoder_url = format!("{RELEASE_URL}{fname_decoder}");
    download::retrieve(
        &decoder_url,
        known_hash(&fname_decoder),
        &fname_decoder,
        &target,
        true,
    )?;

    let sidecar_path = target.join(VIT_H_SIDECAR_FNAME);
    if fname_encoder == VIT_H_ENCODER_FNAME && !verify_existing_sidecar(&sidecar_path) {
        assemble_vit_h_sidecar(&target, &sidecar_path)?;
    }

    Ok((target.join(&fname_encoder), target.join(&fname_decoder)))
}

/// Compute the resized dimensions preserving aspect ratio, matching
/// `get_preprocess_shape`.
pub fn get_preprocess_shape(old_h: u32, old_w: u32, long_side: u32) -> (u32, u32) {
    let max_side = old_h.max(old_w);
    if max_side == 0 {
        return (0, 0);
    }
    let scale = f64::from(long_side) / f64::from(max_side);
    let new_h = (f64::from(old_h) * scale + 0.5).floor() as u32;
    let new_w = (f64::from(old_w) * scale + 0.5).floor() as u32;
    (new_h, new_w)
}

/// Rescale point coordinates from `original_size` to the preprocessed size.
pub fn apply_coords(
    points: &[[f64; 2]],
    original_size: (u32, u32),
    target_length: u32,
) -> Vec<[f64; 2]> {
    let (old_h, old_w) = original_size;
    let (new_h, new_w) = get_preprocess_shape(old_h, old_w, target_length);
    let scale_x = f64::from(new_w) / f64::from(old_w);
    let scale_y = f64::from(new_h) / f64::from(old_h);
    points
        .iter()
        .map(|&[x, y]| [x * scale_x, y * scale_y])
        .collect()
}

/// Invert a 3x3 matrix, returning `None` for singular or non-finite matrices.
pub fn invert_3x3(matrix: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *matrix;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inv_det = 1.0 / det;
    let result = [
        [
            (e * i - f * h) * inv_det,
            (c * h - b * i) * inv_det,
            (b * f - c * e) * inv_det,
        ],
        [
            (f * g - d * i) * inv_det,
            (a * i - c * g) * inv_det,
            (c * d - a * f) * inv_det,
        ],
        [
            (d * h - e * g) * inv_det,
            (b * g - a * h) * inv_det,
            (a * e - b * d) * inv_det,
        ],
    ];
    if result.iter().flatten().any(|value| !value.is_finite()) {
        return None;
    }
    Some(result)
}

/// Invert a 2x3 affine matrix as a full 3x3 homogeneous matrix.
pub fn invert_affine(matrix: &[[f64; 3]; 2]) -> Option<[[f64; 3]; 3]> {
    invert_3x3(&[matrix[0], matrix[1], [0.0, 0.0, 1.0]])
}

/// Warp a float HWC image with an affine matrix using bilinear sampling.
///
/// The matrix maps source coordinates to destination coordinates. Sampling
/// matches `scipy.ndimage.map_coordinates(..., order=1, mode="constant",
/// cval=0)`: coordinates outside `[0, width-1] x [0, height-1]` sample zero.
pub fn warp_affine_f64(
    image: &[f64],
    w: u32,
    h: u32,
    channels: usize,
    matrix: &[[f64; 3]; 2],
    out_w: u32,
    out_h: u32,
) -> Vec<f64> {
    let out_len = (out_w as usize)
        .checked_mul(out_h as usize)
        .and_then(|pixels| pixels.checked_mul(channels))
        .unwrap_or(0);
    let mut output = vec![0.0; out_len];
    if out_len == 0 || w == 0 || h == 0 || channels == 0 {
        return output;
    }
    let Some(inverse) = invert_affine(matrix) else {
        return output;
    };

    let width = w as usize;
    let height = h as usize;
    let out_width = out_w as usize;
    let max_x = f64::from(w - 1);
    let max_y = f64::from(h - 1);
    let [inv00, inv01, inv02] = inverse[0];
    let [inv10, inv11, inv12] = inverse[1];

    for out_y in 0..out_h {
        let y = f64::from(out_y);
        for out_x in 0..out_w {
            let x = f64::from(out_x);
            let src_x = inv00 * x + inv01 * y + inv02;
            let src_y = inv10 * x + inv11 * y + inv12;
            if !src_x.is_finite()
                || !src_y.is_finite()
                || src_x < 0.0
                || src_x > max_x
                || src_y < 0.0
                || src_y > max_y
            {
                continue;
            }

            let x0 = src_x.floor() as usize;
            let y0 = src_y.floor() as usize;
            let x1 = (x0 + 1).min(width - 1);
            let y1 = (y0 + 1).min(height - 1);
            let fx = src_x - x0 as f64;
            let fy = src_y - y0 as f64;

            let weight00 = (1.0 - fy) * (1.0 - fx);
            let weight01 = (1.0 - fy) * fx;
            let weight10 = fy * (1.0 - fx);
            let weight11 = fy * fx;

            let index00 = (y0 * width + x0) * channels;
            let index01 = (y0 * width + x1) * channels;
            let index10 = (y1 * width + x0) * channels;
            let index11 = (y1 * width + x1) * channels;
            let out_index = ((out_y as usize) * out_width + out_x as usize) * channels;

            for channel in 0..channels {
                let value00 = image.get(index00 + channel).copied().unwrap_or(0.0);
                let value01 = image.get(index01 + channel).copied().unwrap_or(0.0);
                let value10 = image.get(index10 + channel).copied().unwrap_or(0.0);
                let value11 = image.get(index11 + channel).copied().unwrap_or(0.0);
                output[out_index + channel] = weight00 * value00
                    + weight01 * value01
                    + weight10 * value10
                    + weight11 * value11;
            }
        }
    }

    output
}

/// Warp an 8-bit RGB image with an affine matrix, matching `warp_affine`.
pub fn warp_affine_rgb(
    image: &RgbImage,
    matrix: &[[f64; 3]; 2],
    out_w: u32,
    out_h: u32,
) -> RgbImage {
    let source: Vec<f64> = image
        .as_raw()
        .iter()
        .map(|&value| f64::from(value))
        .collect();
    let warped = warp_affine_f64(
        &source,
        image.width(),
        image.height(),
        3,
        matrix,
        out_w,
        out_h,
    );
    let bytes: Vec<u8> = warped
        .into_iter()
        .map(|value| value.clamp(0.0, 255.0) as u8)
        .collect();
    RgbImage::from_raw(out_w, out_h, bytes).unwrap_or_else(|| RgbImage::new(out_w, out_h))
}

/// A validated SAM prompt point with its SAM label.
///
/// Rectangles are expanded into two points with labels 2 and 3, matching
/// `get_input_points`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptMark {
    pub point: [f64; 2],
    pub label: f64,
}

fn invalid_prompt(message: impl Into<String>) -> RembgError {
    RembgError::InvalidPrompt(message.into())
}

fn json_integer(value: &Value) -> Option<f64> {
    let Value::Number(number) = value else {
        return None;
    };
    if number.is_i64() {
        number.as_i64().map(|value| value as f64)
    } else if number.is_u64() {
        number.as_u64().map(|value| value as f64)
    } else {
        // JSON Schema treats finite numbers with a zero fractional part as
        // integers; fastjsonschema accepts `1.0` for an integer field.
        number
            .as_f64()
            .filter(|value| value.is_finite() && value.fract() == 0.0)
    }
}

fn json_number(value: &Value, context: &str) -> Result<f64> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| invalid_prompt(format!("{context} must be a number"))),
        _ => Err(invalid_prompt(format!("{context} must be a number"))),
    }
}

/// Validate a SAM prompt and expand it into point marks.
///
/// A missing prompt (`None`) defaults to a single foreground point at the
/// centre of the image. Schema validation mirrors the fastjsonschema check in
/// the Python session: an array of objects with optional string `type`,
/// integer `label`, and numeric-array `data`. Point and rectangle marks must
/// also have well-formed data, otherwise [`RembgError::InvalidPrompt`] is
/// returned. Marks with other `type` values are ignored, like
/// `get_input_points`.
pub fn validate_prompt(
    prompt: Option<&Value>,
    original_size: (u32, u32),
) -> Result<Vec<PromptMark>> {
    let Some(value) = prompt else {
        let (height, width) = original_size;
        return Ok(vec![PromptMark {
            point: [f64::from(width / 2), f64::from(height / 2)],
            label: 1.0,
        }]);
    };

    let items = value
        .as_array()
        .ok_or_else(|| invalid_prompt("prompt must be an array of marks"))?;
    if items.len() > MAX_PROMPT_MARKS {
        return Err(invalid_prompt(format!(
            "prompt contains {} marks; at most {MAX_PROMPT_MARKS} marks are supported",
            items.len()
        )));
    }

    // Schema pass, equivalent to the fastjsonschema check in Python.
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| invalid_prompt(format!("mark {index} must be an object")))?;
        if let Some(kind) = object.get("type")
            && !kind.is_string()
        {
            return Err(invalid_prompt(format!(
                "mark {index} field 'type' must be a string"
            )));
        }
        if let Some(label) = object.get("label")
            && json_integer(label).is_none()
        {
            return Err(invalid_prompt(format!(
                "mark {index} field 'label' must be an integer"
            )));
        }
        if let Some(data) = object.get("data") {
            let data_items = data.as_array().ok_or_else(|| {
                invalid_prompt(format!(
                    "mark {index} field 'data' must be an array of numbers"
                ))
            })?;
            for (data_index, element) in data_items.iter().enumerate() {
                if !matches!(element, Value::Number(_)) {
                    return Err(invalid_prompt(format!(
                        "mark {index} field 'data[{data_index}]' must be a number"
                    )));
                }
            }
        }
    }

    // Conversion pass, equivalent to get_input_points plus validation of the
    // keys it reads (the schema does not require them).
    let mut marks = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| invalid_prompt(format!("mark {index} must be an object")))?;
        let kind = object
            .get("type")
            .ok_or_else(|| invalid_prompt(format!("mark {index} is missing field 'type'")))?
            .as_str()
            .ok_or_else(|| invalid_prompt(format!("mark {index} field 'type' must be a string")))?;
        match kind {
            "point" => {
                let data = object.get("data").ok_or_else(|| {
                    invalid_prompt(format!("point mark {index} is missing field 'data'"))
                })?;
                let data = data.as_array().ok_or_else(|| {
                    invalid_prompt(format!(
                        "point mark {index} field 'data' must be an array of numbers"
                    ))
                })?;
                if data.len() < 2 {
                    return Err(invalid_prompt(format!(
                        "point mark {index} requires at least two coordinates"
                    )));
                }
                let x = json_number(&data[0], "point x coordinate")?;
                let y = json_number(&data[1], "point y coordinate")?;
                let label = object.get("label").ok_or_else(|| {
                    invalid_prompt(format!("point mark {index} is missing field 'label'"))
                })?;
                let label = json_integer(label).ok_or_else(|| {
                    invalid_prompt(format!(
                        "point mark {index} field 'label' must be an integer"
                    ))
                })?;
                marks.push(PromptMark {
                    point: [x, y],
                    label,
                });
            }
            "rectangle" => {
                let data = object.get("data").ok_or_else(|| {
                    invalid_prompt(format!("rectangle mark {index} is missing field 'data'"))
                })?;
                let data = data.as_array().ok_or_else(|| {
                    invalid_prompt(format!(
                        "rectangle mark {index} field 'data' must be an array of numbers"
                    ))
                })?;
                if data.len() < 4 {
                    return Err(invalid_prompt(format!(
                        "rectangle mark {index} requires four coordinates"
                    )));
                }
                let x1 = json_number(&data[0], "rectangle x1 coordinate")?;
                let y1 = json_number(&data[1], "rectangle y1 coordinate")?;
                let x2 = json_number(&data[2], "rectangle x2 coordinate")?;
                let y2 = json_number(&data[3], "rectangle y2 coordinate")?;
                marks.push(PromptMark {
                    point: [x1, y1],
                    label: 2.0,
                });
                marks.push(PromptMark {
                    point: [x2, y2],
                    label: 3.0,
                });
            }
            _ => {}
        }
    }

    Ok(marks)
}

/// Split validated prompt marks into point coordinates and labels.
pub fn get_input_points(marks: &[PromptMark]) -> (Vec<[f64; 2]>, Vec<f64>) {
    let mut points = Vec::with_capacity(marks.len());
    let mut labels = Vec::with_capacity(marks.len());
    for mark in marks {
        points.push(mark.point);
        labels.push(mark.label);
    }
    (points, labels)
}

/// A loaded SAM session. The encoder runs once per image; the decoder can be
/// queried repeatedly with different prompts via [`SamSession::prepare_image`].
pub struct SamSession {
    encoder: Arc<OrtModel>,
    decoder: Arc<OrtModel>,
}

impl SamSession {
    pub fn new(options: &SessionOptions) -> Result<Self> {
        let (encoder_path, decoder_path) = download_models(options)?;
        let threads = options.threads.or_else(|| {
            std::env::var("OMP_NUM_THREADS")
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
        });
        let load_options = OrtLoadOptions {
            threads,
            providers: options.providers.clone(),
        };
        let encoder = Arc::new(OrtModel::load_with_replicas(
            &encoder_path,
            &load_options,
            options.session_replicas,
        )?);
        let decoder = Arc::new(OrtModel::load_with_replicas(
            &decoder_path,
            &load_options,
            options.session_replicas,
        )?);
        Ok(Self { encoder, decoder })
    }

    pub fn prepare_image(&self, image: &DynamicImage) -> Result<PreparedSamImage> {
        let (width, height) = (image.width(), image.height());
        if width == 0 || height == 0 {
            return Err(RembgError::InvalidInput(
                "SAM input image has zero width or height".into(),
            ));
        }
        ensure_pixel_budget(width, height, MAX_SAM_INPUT_PIXELS, "SAM input image")?;
        let rgb = image.to_rgb8();
        let (width, height) = (rgb.width(), rgb.height());

        let scale_x = f64::from(INPUT_WIDTH) / f64::from(width);
        let scale_y = f64::from(INPUT_HEIGHT) / f64::from(height);
        let scale = scale_x.min(scale_y);
        let transform_2x3 = [[scale, 0.0, 0.0], [0.0, scale, 0.0]];
        let transform = [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]];

        ensure_sam_warp_budget(width, height, 3, INPUT_WIDTH, INPUT_HEIGHT, "SAM RGB warp")?;
        let warped = warp_affine_rgb(&rgb, &transform_2x3, INPUT_WIDTH, INPUT_HEIGHT);
        let encoder_input: Vec<f32> = warped
            .as_raw()
            .iter()
            .map(|&value| f32::from(value))
            .collect();
        // Match Python's 3D HWC array shape: the SAM encoder asset takes the
        // warped image directly as [INPUT_HEIGHT, INPUT_WIDTH, 3] float32.
        let encoder_shape = vec![i64::from(INPUT_HEIGHT), i64::from(INPUT_WIDTH), 3];
        let (embedding_shape, embedding) = self.encoder.run(encoder_shape, encoder_input)?;
        if embedding_shape.is_empty() || embedding.is_empty() {
            return Err(RembgError::Ort(
                "SAM encoder returned an empty embedding".into(),
            ));
        }
        let expected_len = embedding_shape.iter().try_fold(1usize, |acc, &dim| {
            let dim = usize::try_from(dim).ok()?;
            acc.checked_mul(dim)
        });
        if expected_len != Some(embedding.len()) {
            return Err(RembgError::Ort(format!(
                "SAM encoder returned inconsistent embedding shape {embedding_shape:?} for {} values",
                embedding.len()
            )));
        }

        Ok(PreparedSamImage {
            decoder: Arc::clone(&self.decoder),
            embedding_shape,
            embedding,
            original_size: (height, width),
            transform,
        })
    }
}

/// Image embedding plus the decoder needed to answer repeated prompts.
pub struct PreparedSamImage {
    decoder: Arc<OrtModel>,
    embedding_shape: Vec<i64>,
    embedding: Vec<f32>,
    original_size: (u32, u32),
    transform: [[f64; 3]; 3],
}

impl PreparedSamImage {
    pub fn predict(&self, prompt: Option<&Value>) -> Result<Vec<Mask>> {
        let marks = validate_prompt(prompt, self.original_size)?;
        let (input_points, input_labels) = get_input_points(&marks);

        let mut coords = input_points;
        coords.push([0.0, 0.0]);
        let mut labels: Vec<f32> = input_labels.into_iter().map(|label| label as f32).collect();
        labels.push(-1.0);

        let scaled = apply_coords(&coords, (INPUT_HEIGHT, INPUT_WIDTH), ENCODER_SIDE);
        let point_count = i64::try_from(scaled.len())
            .map_err(|_| RembgError::Ort("too many SAM prompt points".into()))?;
        let mut point_coords = Vec::with_capacity(scaled.len() * 2);
        for [x, y] in scaled {
            let out_x = self.transform[0][0] * x + self.transform[0][1] * y + self.transform[0][2];
            let out_y = self.transform[1][0] * x + self.transform[1][1] * y + self.transform[1][2];
            point_coords.push(out_x as f32);
            point_coords.push(out_y as f32);
        }

        let mask_input = vec![0.0f32; 256 * 256];
        let inputs = vec![
            (
                "image_embeddings",
                self.embedding_shape.clone(),
                self.embedding.clone(),
            ),
            ("point_coords", vec![1, point_count, 2], point_coords),
            ("point_labels", vec![1, point_count], labels),
            ("mask_input", vec![1, 1, 256, 256], mask_input),
            ("has_mask_input", vec![1], vec![0.0f32]),
            (
                "orig_im_size",
                vec![2],
                vec![INPUT_HEIGHT as f32, INPUT_WIDTH as f32],
            ),
        ];

        let outputs = self.decoder.run_named(inputs)?;
        let (mask_shape, mask_data) = outputs
            .into_iter()
            .next()
            .ok_or_else(|| RembgError::Ort("SAM decoder returned no outputs".into()))?;
        if mask_shape.len() != 4 {
            return Err(RembgError::Ort(format!(
                "SAM decoder returned masks with rank {}, expected 4 (shape {mask_shape:?})",
                mask_shape.len()
            )));
        }
        let dims: Vec<usize> = mask_shape
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    RembgError::Ort(format!(
                        "SAM decoder returned invalid mask shape {mask_shape:?}"
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let [batch, num_masks, mask_h, mask_w] = [dims[0], dims[1], dims[2], dims[3]];
        if batch == 0 || num_masks == 0 || mask_h == 0 || mask_w == 0 {
            return Err(RembgError::Ort(format!(
                "SAM decoder returned empty masks with shape {mask_shape:?}"
            )));
        }
        let mask_h_u32 = u32::try_from(mask_h).map_err(|_| {
            RembgError::Ort(format!(
                "SAM decoder returned oversized mask height in shape {mask_shape:?}"
            ))
        })?;
        let mask_w_u32 = u32::try_from(mask_w).map_err(|_| {
            RembgError::Ort(format!(
                "SAM decoder returned oversized mask width in shape {mask_shape:?}"
            ))
        })?;
        let expected_len = batch
            .checked_mul(num_masks)
            .and_then(|value| value.checked_mul(mask_h))
            .and_then(|value| value.checked_mul(mask_w));
        if expected_len != Some(mask_data.len()) {
            return Err(RembgError::Ort(format!(
                "SAM decoder returned shape {mask_shape:?} inconsistent with {} values",
                mask_data.len()
            )));
        }

        let inverse = invert_3x3(&self.transform)
            .ok_or_else(|| RembgError::Matting("SAM transform matrix is singular".into()))?;
        let inverse_2x3 = [
            [inverse[0][0], inverse[0][1], inverse[0][2]],
            [inverse[1][0], inverse[1][1], inverse[1][2]],
        ];
        let (orig_h, orig_w) = self.original_size;
        let output_pixels =
            ensure_pixel_budget(orig_w, orig_h, MAX_SAM_INPUT_PIXELS, "SAM mask output")?;
        let output_len = usize::try_from(output_pixels)
            .map_err(|_| RembgError::Matting("SAM mask dimensions overflow".into()))?;
        let plane = mask_h
            .checked_mul(mask_w)
            .ok_or_else(|| RembgError::Ort("SAM mask plane size overflow".into()))?;
        ensure_sam_warp_budget(mask_w_u32, mask_h_u32, 1, orig_w, orig_h, "SAM mask warp")?;
        let mut union = vec![false; output_len];
        for mask_index in 0..num_masks {
            let start = mask_index
                .checked_mul(plane)
                .ok_or_else(|| RembgError::Ort("SAM mask offset overflow".into()))?;
            let end = start
                .checked_add(plane)
                .ok_or_else(|| RembgError::Ort("SAM mask offset overflow".into()))?;
            let mask_slice = mask_data.get(start..end).ok_or_else(|| {
                RembgError::Ort("SAM decoder mask data shorter than its shape".into())
            })?;
            let mask_f64: Vec<f64> = mask_slice.iter().map(|&value| f64::from(value)).collect();
            let warped = warp_affine_f64(
                &mask_f64,
                mask_w_u32,
                mask_h_u32,
                1,
                &inverse_2x3,
                orig_w,
                orig_h,
            );
            if warped.len() != union.len() {
                return Err(RembgError::Matting(format!(
                    "warped SAM mask has {} values, expected {}",
                    warped.len(),
                    union.len()
                )));
            }
            for (flag, &value) in union.iter_mut().zip(warped.iter()) {
                if value > 0.0 {
                    *flag = true;
                }
            }
        }

        let mask = GrayImage::from_fn(orig_w, orig_h, |x, y| {
            let index = (y as usize) * (orig_w as usize) + (x as usize);
            let active = union.get(index).copied().unwrap_or(false);
            Luma([if active { 255 } else { 0 }])
        });
        Ok(vec![mask])
    }
}

impl Session for SamSession {
    fn model_name(&self) -> &'static str {
        "sam"
    }

    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<GrayImage>> {
        // Validate before encoding so malformed prompts fail cheaply.
        validate_prompt(options.sam_prompt.as_ref(), (image.height(), image.width()))?;
        let prepared = self.prepare_image(image)?;
        prepared.predict(options.sam_prompt.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam_input_pixel_budget_accepts_4000x3000_and_rejects_larger() {
        assert!(ensure_pixel_budget(4000, 3000, MAX_SAM_INPUT_PIXELS, "SAM input image").is_ok());
        assert!(ensure_pixel_budget(3840, 2160, MAX_SAM_INPUT_PIXELS, "SAM input image").is_ok());
        let err = ensure_pixel_budget(4000, 3001, MAX_SAM_INPUT_PIXELS, "SAM input image")
            .expect_err("over SAM input budget");
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("exceeding the limit"), "{err}");
        assert!(ensure_pixel_budget(8000, 8000, MAX_SAM_INPUT_PIXELS, "SAM input image").is_err());
    }

    #[test]
    fn sam_warp_budget_accepts_12m_rgb_and_rejects_oversized_estimates() {
        ensure_sam_warp_budget(4000, 3000, 3, INPUT_WIDTH, INPUT_HEIGHT, "SAM RGB warp")
            .expect("4000x3000 RGB warp within budget");
        ensure_sam_warp_budget(684, 1024, 1, 4000, 3000, "SAM mask warp")
            .expect("4000x3000 mask warp within budget");

        // 10,000 x 10,000 single-channel f64 source + output estimate (~1.6 GiB)
        // exceeds the 512 MiB warp budget without allocating anything.
        let err = ensure_sam_warp_budget(10_000, 10_000, 1, 10_000, 10_000, "SAM mask warp")
            .expect_err("oversized warp estimate");
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("MiB"), "{err}");
    }
}
