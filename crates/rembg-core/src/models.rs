//! Model registry, local ONNX sessions and session construction.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{DynamicImage, GrayImage, Luma};

use crate::download::HashAlgorithm;
use crate::error::{RembgError, Result};
use crate::image_ops::{ensure_pixel_budget, resize_mask_lanczos, resize_mask_nearest, resize_rgb};
use crate::onnx::{OrtLoadOptions, OrtModel};
use crate::session::{BoxSession, Mask, PredictOptions, Session, SessionOptions};

// Python `rembg` uses plain float literals (IEEE-754 f64) for these constants,
// and NumPy computes the normalization lookup table in float64 before casting
// to float32. Keep them as f64 so the lookup table matches bit-for-bit.
const IMAGENET_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f64; 3] = [0.229, 0.224, 0.225];
const HALF_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
const UNIT_STD: [f64; 3] = [1.0, 1.0, 1.0];
/// Maximum target image pixel count for cloth segmentation.
///
/// Cloth segmentation materializes up to three full-size masks and the
/// removal pipeline builds a full RGBA cutout for each plus a stacked canvas.
/// Bounding the target at 12M pixels (covering 4000x3000) keeps those
/// allocations bounded while the decode cap already limits input frames.
const MAX_CLOTH_SEG_PIXELS: u64 = 12_000_000;
/// Maximum bytes read from an fp16 conversion checksum sidecar.
const FP16_CHECKSUM_SIDECAR_MAX_BYTES: u64 = 4096;

/// All registered model names, in the same order as the Python registry.
pub const MODEL_NAMES: &[&str] = &[
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-general-fp16",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "birefnet-cod",
    "birefnet-massive",
    "birefnet-dynamic",
    "isnet-anime",
    "dis_custom",
    "isnet-general-use",
    "sam",
    "silueta",
    "u2net_cloth_seg",
    "u2net_custom",
    "u2net_human_seg",
    "u2net",
    "u2netp",
    "bria-rmbg",
    "ben3",
    "ben_custom",
    "withoutbg",
    "atlascloud",
];

pub fn model_names() -> &'static [&'static str] {
    MODEL_NAMES
}

pub fn model_requires_credentials(name: &str) -> bool {
    matches!(name, "withoutbg" | "atlascloud")
}

pub fn model_has_usage_cost(name: &str) -> bool {
    matches!(name, "withoutbg" | "atlascloud")
}

pub fn model_is_local(name: &str) -> bool {
    MODEL_NAMES.contains(&name) && !model_requires_credentials(name)
}

pub fn no_credentials_model_names() -> Vec<&'static str> {
    MODEL_NAMES
        .iter()
        .copied()
        .filter(|name| !model_requires_credentials(name))
        .collect()
}

pub fn downloadable_model_names() -> Vec<&'static str> {
    MODEL_NAMES
        .iter()
        .copied()
        .filter(|name| model_is_local(name))
        .collect()
}

/// How a raw model output tensor is converted into mask images.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Min-max normalization over the output plane. `clip` mirrors the
    /// Python sessions that explicitly clip before scaling.
    MinMax { clip: bool },
    /// Apply a sigmoid to the logits, then min-max normalize.
    SigmoidMinMax,
    /// Output is already in `[0, 1]`; clip and scale directly.
    Clip01,
    /// Four-class cloth segmentation labels.
    ClothSeg,
}

/// Static description of a registered model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelSpec {
    pub name: &'static str,
    pub url: Option<&'static str>,
    pub filename: &'static str,
    pub checksum: Option<&'static str>,
    pub input_size: u32,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub output: OutputMode,
    pub requires_model_path: bool,
}

static MODEL_SPECS: &[ModelSpec] = &[
    ModelSpec {
        name: "birefnet-general",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        ),
        filename: "birefnet-general.onnx",
        checksum: Some("md5:7a35a0141cbbc80de11d9c9a28f52697"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-general-lite",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        ),
        filename: "birefnet-general-lite.onnx",
        checksum: Some("md5:4fab47adc4ff364be1713e97b7e66334"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-portrait",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx",
        ),
        filename: "birefnet-portrait.onnx",
        checksum: Some("md5:c3a64a6abf20250d090cd055f12a3b67"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-dis",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-DIS-epoch_590.onnx",
        ),
        filename: "birefnet-dis.onnx",
        checksum: Some("md5:2d4d44102b446f33a4ebb2e56c051f2b"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-hrsod",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-HRSOD_DHU-epoch_115.onnx",
        ),
        filename: "birefnet-hrsod.onnx",
        checksum: Some("md5:c017ade5de8a50ff0fd74d790d268dda"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-cod",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-COD-epoch_125.onnx",
        ),
        filename: "birefnet-cod.onnx",
        checksum: Some("md5:f6d0d21ca89d287f17e7afe9f5fd3b45"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-massive",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.onnx",
        ),
        filename: "birefnet-massive.onnx",
        checksum: Some("md5:33e726a2136a3d59eb0fdf613e31e3e9"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "birefnet-dynamic",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet_dynamic-1024x1024.onnx",
        ),
        filename: "birefnet-dynamic.onnx",
        checksum: Some("md5:4f9c4b2d2e16fe1788f98184e7f43d2b"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::SigmoidMinMax,
        requires_model_path: false,
    },
    ModelSpec {
        name: "isnet-anime",
        url: Some("https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx"),
        filename: "isnet-anime.onnx",
        checksum: Some("md5:6f184e756bb3bd901c8849220a83e38e"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: UNIT_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "dis_custom",
        url: None,
        filename: "dis_custom.onnx",
        checksum: None,
        input_size: 1024,
        mean: HALF_MEAN,
        std: UNIT_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: true,
    },
    ModelSpec {
        name: "isnet-general-use",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        ),
        filename: "isnet-general-use.onnx",
        checksum: Some("md5:fc16ebd8b0c10d971d3513d564d01e29"),
        input_size: 1024,
        mean: HALF_MEAN,
        std: UNIT_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "silueta",
        url: Some("https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx"),
        filename: "silueta.onnx",
        checksum: Some("md5:55e59e0d8062d2f5d013f4725ee84782"),
        input_size: 320,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "u2net_cloth_seg",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx",
        ),
        filename: "u2net_cloth_seg.onnx",
        checksum: Some("md5:2434d1f3cb744e0e49386c906e5a08bb"),
        input_size: 768,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::ClothSeg,
        requires_model_path: false,
    },
    ModelSpec {
        name: "u2net_custom",
        url: None,
        filename: "u2net_custom.onnx",
        checksum: None,
        input_size: 320,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: true,
    },
    ModelSpec {
        name: "u2net_human_seg",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx",
        ),
        filename: "u2net_human_seg.onnx",
        checksum: Some("md5:c09ddc2e0104f800e3e1bb4652583d1f"),
        input_size: 320,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "u2net",
        url: Some("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"),
        filename: "u2net.onnx",
        checksum: Some("md5:60024c5c889badc19c04ad937298a77b"),
        input_size: 320,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: true },
        requires_model_path: false,
    },
    ModelSpec {
        name: "u2netp",
        url: Some("https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"),
        filename: "u2netp.onnx",
        checksum: Some("md5:8e83ca70e441ab06c318d82300c84806"),
        input_size: 320,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "bria-rmbg",
        url: Some(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx",
        ),
        filename: "bria-rmbg.onnx",
        checksum: Some("sha256:5b486f08200f513f460da46dd701db5fbb47d79b4be4b708a19444bcd4e79958"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    },
    ModelSpec {
        name: "ben3",
        url: Some("https://github.com/danielgatis/rembg/releases/download/v0.0.0/ben3.onnx"),
        filename: "ben3.onnx",
        checksum: Some("sha256:798ff57f5cd8eef08eb8475f663369644ace44af14e2f3f261146e2322379af2"),
        input_size: 1024,
        mean: IMAGENET_MEAN,
        std: IMAGENET_STD,
        output: OutputMode::Clip01,
        requires_model_path: false,
    },
    ModelSpec {
        name: "ben_custom",
        url: None,
        filename: "ben_custom.onnx",
        checksum: None,
        input_size: 1024,
        mean: HALF_MEAN,
        std: UNIT_STD,
        output: OutputMode::MinMax { clip: false },
        requires_model_path: true,
    },
];

/// The float16 variant shares BiRefNet-General's preprocessing and output
/// handling; only its cached converted file differs.
static BIREFNET_GENERAL_FP16_SPEC: ModelSpec = ModelSpec {
    name: "birefnet-general-fp16",
    url: None,
    filename: "birefnet-general-fp16.onnx",
    checksum: None,
    input_size: 1024,
    mean: IMAGENET_MEAN,
    std: IMAGENET_STD,
    output: OutputMode::SigmoidMinMax,
    requires_model_path: false,
};

/// Look up the static spec for a local model.
///
/// Returns `None` for remote models, `sam`, `birefnet-general-fp16`, and
/// unknown names.
pub fn model_spec(name: &str) -> Option<&'static ModelSpec> {
    MODEL_SPECS.iter().find(|spec| spec.name == name)
}

/// Return whether `path` matches a pinned `alg:digest` checksum.
pub fn file_matches_checksum(path: &Path, checksum: &str) -> Result<bool> {
    let spec = crate::download::parse_hash(checksum)?;
    Ok(crate::download::file_hash(path, spec.algorithm)? == spec.digest)
}

/// Resolve an existing model file, verifying it against `checksum` when given.
///
/// Returns `Ok(None)` when the file is missing or its contents do not match
/// the pinned checksum, so callers can fall through to download/convert.
pub fn resolve_existing_verified(
    model_name: &str,
    fname: &str,
    checksum: Option<&str>,
) -> Result<Option<PathBuf>> {
    let Some(existing) = crate::paths::resolve_existing(model_name, fname) else {
        return Ok(None);
    };
    let Some(checksum) = checksum else {
        return Ok(Some(existing));
    };
    if file_matches_checksum(&existing, checksum)? {
        Ok(Some(existing))
    } else {
        Ok(None)
    }
}

/// Download (or validate) the model files for `model_name`.
pub fn download_model(model_name: &str, options: &SessionOptions) -> Result<PathBuf> {
    match model_name {
        "withoutbg" | "atlascloud" => return Ok(PathBuf::new()),
        "sam" => return crate::sam::download_models(options).map(|(encoder, _)| encoder),
        "birefnet-general-fp16" => {
            let fname = "birefnet-general-fp16.onnx";
            // Always validate the source checkpoint before reusing the cached
            // fp16 conversion: the converted file has no pinned checksum of
            // its own, so its trust root is the verified source model.
            let source = download_model("birefnet-general", options)?;
            let target = crate::paths::resolve_existing(model_name, fname)
                .unwrap_or_else(|| crate::paths::model_dir(model_name).join(fname));
            // With verification enabled, require the cached target to match
            // the SHA-256 recorded in its sidecar; tampered or unverified
            // outputs are regenerated from the verified source checkpoint.
            // Disabled verification keeps the legacy non-empty-file behavior.
            let verify = !crate::paths::checksum_disabled();
            ensure_fp16_converted(&source, &target, verify)?;
            return Ok(target);
        }
        _ => {}
    }

    let spec = model_spec(model_name)
        .ok_or_else(|| RembgError::UnsupportedModel(model_name.to_string()))?;

    if spec.requires_model_path {
        let model_path = options
            .model_path
            .as_ref()
            .ok_or(RembgError::ModelPathRequired)?;
        let path_str = model_path
            .to_str()
            .ok_or_else(|| RembgError::InvalidInput("model_path is not valid UTF-8".into()))?;
        return crate::paths::validate_model_path(path_str);
    }

    let fname = spec.filename;
    let known_hash = if crate::paths::checksum_disabled() {
        None
    } else {
        spec.checksum
    };
    if let Some(existing) = resolve_existing_verified(model_name, fname, known_hash)? {
        return Ok(existing);
    }

    let url = spec
        .url
        .ok_or_else(|| RembgError::Other(format!("model '{model_name}' has no download URL")))?;
    crate::download::retrieve(
        url,
        known_hash,
        fname,
        &crate::paths::model_dir(model_name),
        true,
    )?;
    Ok(crate::paths::model_dir(model_name).join(fname))
}

/// Sidecar path holding the SHA-256 digest of a converted fp16 model.
fn fp16_checksum_path(target: &Path) -> PathBuf {
    let mut path = target.as_os_str().to_os_string();
    path.push(".sha256");
    PathBuf::from(path)
}

/// Atomically write `<target>.sha256` with the converted model's digest.
fn write_fp16_checksum_sidecar(target: &Path) -> Result<()> {
    let digest = crate::download::file_hash(target, HashAlgorithm::Sha256)?;
    let sidecar = fp16_checksum_path(target);
    let parent = sidecar
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    temp.write_all(digest.as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(&sidecar)
        .map_err(|error| RembgError::Io(error.error))?;
    Ok(())
}

/// Whether `target` exists as a regular non-empty file (not a symlink) and
/// matches its regular `.sha256` sidecar.
fn fp16_sidecar_matches(target: &Path) -> Result<bool> {
    let metadata = match std::fs::symlink_metadata(target) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(RembgError::Io(error)),
    };
    if !metadata.file_type().is_file() || metadata.len() == 0 {
        return Ok(false);
    }
    let sidecar = fp16_checksum_path(target);
    let sidecar_metadata = match std::fs::symlink_metadata(&sidecar) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(RembgError::Io(error)),
    };
    if !sidecar_metadata.file_type().is_file() {
        return Ok(false);
    }
    let sidecar_file = match std::fs::File::open(&sidecar) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(RembgError::Io(error)),
    };
    let mut bytes = Vec::new();
    sidecar_file
        .take(FP16_CHECKSUM_SIDECAR_MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > FP16_CHECKSUM_SIDECAR_MAX_BYTES {
        return Ok(false);
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return Ok(false);
    };
    let expected = text.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(false);
    }
    let actual = crate::download::file_hash(target, HashAlgorithm::Sha256)?;
    Ok(actual.eq_ignore_ascii_case(&expected))
}

/// Ensure the cached fp16 model at `target` is present and, when verification
/// is enabled, matches the digest recorded in its sidecar.
///
/// The converter writes a temporary file and persists it atomically, replacing
/// any existing target without a fixed temp-name race.
fn ensure_fp16_converted(source: &Path, target: &Path, verify_sidecar: bool) -> Result<()> {
    if verify_sidecar {
        if fp16_sidecar_matches(target)? {
            return Ok(());
        }
    } else if std::fs::symlink_metadata(target)
        .is_ok_and(|metadata| metadata.file_type().is_file() && metadata.len() > 0)
    {
        return Ok(());
    }
    if let Some(parent) = target.parent().filter(|path| !path.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    crate::onnx_convert::convert_float_to_float16_file(source, target)?;
    if verify_sidecar {
        write_fp16_checksum_sidecar(target)?;
    }
    Ok(())
}

/// Create a new session for `model_name`.
pub fn new_session(model_name: &str, options: &SessionOptions) -> Result<BoxSession> {
    match model_name {
        "withoutbg" => Ok(Arc::new(crate::remote::withoutbg::WithoutBgSession::new(
            options,
        )?)),
        "atlascloud" => Ok(Arc::new(crate::remote::atlascloud::AtlasCloudSession::new(
            options,
        )?)),
        "sam" => Ok(Arc::new(crate::sam::SamSession::new(options)?)),
        "birefnet-general-fp16" => {
            let path = download_model(model_name, options)?;
            let session = OnnxSession::from_model_file(
                model_name,
                &BIREFNET_GENERAL_FP16_SPEC,
                &path,
                options,
            )?;
            Ok(Arc::new(session))
        }
        _ => {
            let spec = model_spec(model_name)
                .ok_or_else(|| RembgError::UnsupportedModel(model_name.to_string()))?;
            let path = download_model(model_name, options)?;
            let session = OnnxSession::from_model_file(model_name, spec, &path, options)?;
            Ok(Arc::new(session))
        }
    }
}

/// Resize an RGB image to `(width, height)` and normalize it into a
/// `1 x 3 x height x width` NCHW float tensor.
///
/// Matches `BaseSession.normalize`: the image is divided by its own peak pixel
/// value (`max(peak, 1e-6)`), then `(value - mean) / std` per channel.
pub fn normalize_image(
    image: &DynamicImage,
    mean: [f64; 3],
    std: [f64; 3],
    width: u32,
    height: u32,
) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let converted;
    let rgb = if let Some(rgb) = image.as_rgb8() {
        rgb
    } else {
        converted = crate::image_ops::to_rgb8(image);
        &converted
    };
    let resized;
    let resized = if rgb.dimensions() == (width, height) {
        rgb
    } else {
        resized = resize_rgb(rgb, width, height);
        &resized
    };

    let peak = resized.as_raw().iter().copied().max().unwrap_or(0);
    let denom = f64::from(peak).max(1e-6);

    let mut lookups = [[0.0f32; 256]; 3];
    for c in 0..3 {
        let channel_mean = mean[c];
        let channel_std = std[c];
        for (value, slot) in lookups[c].iter_mut().enumerate() {
            let level = value as f64 / denom;
            *slot = ((level - channel_mean) / channel_std) as f32;
        }
    }

    let plane = (width as usize) * (height as usize);
    let mut tensor = vec![0.0f32; 3 * plane];
    for (index, pixel) in resized.as_raw().as_chunks::<3>().0.iter().enumerate() {
        tensor[index] = lookups[0][usize::from(pixel[0])];
        tensor[plane + index] = lookups[1][usize::from(pixel[1])];
        tensor[2 * plane + index] = lookups[2][usize::from(pixel[2])];
    }
    tensor
}

/// Convert a raw model output tensor into one or more masks.
pub fn postprocess_output(
    mode: OutputMode,
    output: &[f32],
    model_size: u32,
    target_w: u32,
    target_h: u32,
    predict: &PredictOptions,
) -> Result<Vec<Mask>> {
    if model_size == 0 || target_w == 0 || target_h == 0 {
        return Err(RembgError::InvalidInput(
            "model and target dimensions must be non-zero".into(),
        ));
    }

    match mode {
        OutputMode::MinMax { clip } => Ok(vec![minmax_mask(
            output, model_size, target_w, target_h, false, clip,
        )?]),
        OutputMode::SigmoidMinMax => Ok(vec![minmax_mask(
            output, model_size, target_w, target_h, true, false,
        )?]),
        OutputMode::Clip01 => Ok(vec![clip01_mask(output, model_size, target_w, target_h)?]),
        OutputMode::ClothSeg => cloth_seg_masks(output, model_size, target_w, target_h, predict),
    }
}

/// Naive float32 sigmoid matching Python's `1 / (1 + np.exp(-x))`.
///
/// For very negative inputs `exp(-x)` overflows to infinity, yielding 0.0,
/// exactly as NumPy does (unlike a stable formulation that keeps subnormals).
fn naive_sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn minmax_mask(
    output: &[f32],
    model_size: u32,
    target_w: u32,
    target_h: u32,
    sigmoid_first: bool,
    clip: bool,
) -> Result<Mask> {
    let size = model_size as usize;
    let count = size
        .checked_mul(size)
        .ok_or_else(|| RembgError::InvalidInput("model size overflow".into()))?;
    if output.len() < count {
        return Err(RembgError::InvalidInput(format!(
            "model output has {} values, expected at least {count}",
            output.len()
        )));
    }

    let sigmoid_values;
    let values: &[f32] = if sigmoid_first {
        sigmoid_values = output[..count]
            .iter()
            .map(|&value| naive_sigmoid(value))
            .collect::<Vec<f32>>();
        &sigmoid_values
    } else {
        &output[..count]
    };

    // NumPy's max/min propagate NaN, making every normalized value NaN and
    // therefore 0 after casting to uint8.
    if values.iter().any(|value| value.is_nan()) {
        let labels = GrayImage::new(model_size, model_size);
        return Ok(resize_mask_lanczos(&labels, target_w, target_h));
    }

    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &value in values {
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }

    let range = max - min;
    let mut pixels = vec![0u8; count];
    for (pixel, &value) in pixels.iter_mut().zip(values) {
        let normalized = (value - min) / range;
        let normalized = if clip {
            normalized.clamp(0.0, 1.0)
        } else {
            normalized
        };
        // Rust saturates NaN/Infinity to 0/255; NumPy casts NaN to 0 and for
        // normalized finite values the result stays in 0..=255.
        *pixel = (normalized * 255.0) as u8;
    }

    let labels = GrayImage::from_raw(model_size, model_size, pixels)
        .ok_or_else(|| RembgError::InvalidInput("invalid mask dimensions".into()))?;
    Ok(resize_mask_lanczos(&labels, target_w, target_h))
}

fn clip01_mask(output: &[f32], model_size: u32, target_w: u32, target_h: u32) -> Result<Mask> {
    let size = model_size as usize;
    let count = size
        .checked_mul(size)
        .ok_or_else(|| RembgError::InvalidInput("model size overflow".into()))?;
    if output.len() < count {
        return Err(RembgError::InvalidInput(format!(
            "model output has {} values, expected at least {count}",
            output.len()
        )));
    }

    let pixels: Vec<u8> = output[..count]
        .iter()
        .map(|&value| (value.clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    let mask = GrayImage::from_raw(model_size, model_size, pixels)
        .ok_or_else(|| RembgError::InvalidInput("invalid mask dimensions".into()))?;
    Ok(resize_mask_lanczos(&mask, target_w, target_h))
}

const CLOTH_UPPER: [u8; 4] = [0, 255, 0, 0];
const CLOTH_LOWER: [u8; 4] = [0, 0, 255, 0];
const CLOTH_FULL: [u8; 4] = [0, 0, 0, 255];
const CLOTH_ATTIRE: [u8; 4] = [0, 255, 255, 255];

fn cloth_seg_masks(
    output: &[f32],
    model_size: u32,
    target_w: u32,
    target_h: u32,
    predict: &PredictOptions,
) -> Result<Vec<Mask>> {
    ensure_pixel_budget(
        target_w,
        target_h,
        MAX_CLOTH_SEG_PIXELS,
        "cloth segmentation target image",
    )?;
    if output.is_empty() || !output.len().is_multiple_of(4) {
        return Err(RembgError::InvalidInput(format!(
            "cloth segmentation output has {} values, expected 4 channels",
            output.len()
        )));
    }

    let size = model_size as usize;
    let square_pixels = size
        .checked_mul(size)
        .ok_or_else(|| RembgError::InvalidInput("model size overflow".into()))?;
    let target_pixels = (target_w as usize)
        .checked_mul(target_h as usize)
        .ok_or_else(|| RembgError::InvalidInput("target size overflow".into()))?;

    let prefer_target_dims = square_pixels == target_pixels
        && square_pixels <= 16
        && model_size != target_w
        && model_size != target_h;

    let (grid_w, grid_h, pixel_count) = if size > 0
        && output.len() == 4 * square_pixels
        && !prefer_target_dims
    {
        (model_size, model_size, square_pixels)
    } else {
        let pixel_count = output.len() / 4;
        if pixel_count == target_pixels {
            (target_w, target_h, pixel_count)
        } else if size > 0 && pixel_count.is_multiple_of(size) {
            let height = pixel_count / size;
            if height == 0 {
                return Err(RembgError::InvalidInput(
                    "cloth segmentation output is empty".into(),
                ));
            }
            (model_size, height as u32, pixel_count)
        } else {
            return Err(RembgError::InvalidInput(format!(
                "cloth segmentation output has {pixel_count} pixels, which does not match model size {model_size}",
            )));
        }
    };

    let mut labels = vec![0u8; pixel_count];
    for (index, label) in labels.iter_mut().enumerate() {
        // NumPy's argmax returns the first NaN if any class value is NaN, and
        // the first maximum otherwise.
        let mut best_class = 0usize;
        let mut found_nan = false;
        for class in 0..4 {
            if output[class * pixel_count + index].is_nan() {
                best_class = class;
                found_nan = true;
                break;
            }
        }
        if !found_nan {
            let mut best_value = output[index];
            for class in 1..4 {
                let value = output[class * pixel_count + index];
                if value > best_value {
                    best_value = value;
                    best_class = class;
                }
            }
        }
        *label = best_class as u8;
    }

    let label_image = GrayImage::from_raw(grid_w, grid_h, labels)
        .ok_or_else(|| RembgError::InvalidInput("invalid cloth label dimensions".into()))?;
    let resized = resize_mask_nearest(&label_image, target_w, target_h);

    let category = predict
        .cc
        .as_deref()
        .filter(|value| !value.is_empty())
        .or(predict
            .cloth_category
            .as_deref()
            .filter(|value| !value.is_empty()));

    let palettes: Vec<[u8; 4]> = match category {
        Some("upper") => vec![CLOTH_UPPER],
        Some("lower") => vec![CLOTH_LOWER],
        Some("full") => vec![CLOTH_FULL],
        Some("attire") => vec![CLOTH_ATTIRE],
        _ => vec![CLOTH_UPPER, CLOTH_LOWER, CLOTH_FULL],
    };

    let mut masks = Vec::with_capacity(palettes.len());
    for palette in palettes {
        let mut mask = GrayImage::new(target_w, target_h);
        for (x, y, pixel) in resized.enumerate_pixels() {
            let label = (pixel.0[0] as usize).min(3);
            mask.put_pixel(x, y, Luma([palette[label]]));
        }
        masks.push(mask);
    }
    Ok(masks)
}

fn omp_num_threads() -> Option<usize> {
    std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&threads| threads > 0)
}

/// A local ONNX model session.
pub struct OnnxSession {
    name: String,
    model: OrtModel,
    spec: &'static ModelSpec,
}

impl OnnxSession {
    /// Load `path` as an ONNX model and bind it to `spec`.
    pub fn from_model_file(
        name: &str,
        spec: &'static ModelSpec,
        path: &Path,
        options: &SessionOptions,
    ) -> Result<Self> {
        let load_options = OrtLoadOptions {
            threads: options.threads.or_else(omp_num_threads),
            providers: options.providers.clone(),
        };
        let model = OrtModel::load_with_replicas(path, &load_options, options.session_replicas)?;
        Ok(Self {
            name: name.to_string(),
            model,
            spec,
        })
    }
}

impl Session for OnnxSession {
    fn model_name(&self) -> &str {
        &self.name
    }

    fn predict(&self, image: &DynamicImage, options: &PredictOptions) -> Result<Vec<Mask>> {
        let size = self.spec.input_size;
        let data = normalize_image(image, self.spec.mean, self.spec.std, size, size);
        let (_shape, output) = self
            .model
            .run(vec![1, 3, i64::from(size), i64::from(size)], data)?;
        postprocess_output(
            self.spec.output,
            &output,
            size,
            image.width(),
            image.height(),
            options,
        )
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;

    fn fp16_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx/tiny_fp16_source.onnx")
    }

    #[test]
    fn fp16_sidecar_detects_tampering_and_reconverts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let source = dir.path().join("source.onnx");
        std::fs::copy(fp16_fixture(), &source).expect("copy fixture");
        let target = dir.path().join("converted.onnx");

        ensure_fp16_converted(&source, &target, true).expect("initial conversion");
        assert!(fp16_sidecar_matches(&target).expect("verify initial target"));
        let sidecar = fp16_checksum_path(&target);
        assert_eq!(sidecar, dir.path().join("converted.onnx.sha256"));
        let expected_digest = crate::download::file_hash(&target, HashAlgorithm::Sha256)
            .expect("hash converted target");
        assert_eq!(expected_digest.len(), 64);
        assert_eq!(
            std::fs::read_to_string(&sidecar).expect("read sidecar"),
            expected_digest
        );
        let original = std::fs::read(&target).expect("read target");

        // A verified cache hit is reused without rewriting the target.
        ensure_fp16_converted(&source, &target, true).expect("reuse verified");
        assert_eq!(
            std::fs::read(&target).expect("read reused target"),
            original
        );

        // A tampered target is rejected and regenerated from the source.
        std::fs::write(&target, b"tampered target").expect("tamper target");
        assert!(!fp16_sidecar_matches(&target).expect("tampered target check"));
        ensure_fp16_converted(&source, &target, true).expect("reconvert target");
        assert_eq!(std::fs::read(&target).expect("read reconverted"), original);
        assert_eq!(
            std::fs::read_to_string(&sidecar).expect("read rewritten sidecar"),
            expected_digest
        );
        assert!(fp16_sidecar_matches(&target).expect("verify reconverted"));

        // A tampered sidecar is rejected and rewritten.
        std::fs::write(&sidecar, "0".repeat(64)).expect("tamper sidecar");
        assert!(!fp16_sidecar_matches(&target).expect("tampered sidecar check"));
        ensure_fp16_converted(&source, &target, true).expect("rewrite sidecar");
        assert_eq!(
            std::fs::read_to_string(&sidecar).expect("read rewritten sidecar"),
            expected_digest
        );

        // A missing sidecar is rejected and recreated.
        std::fs::remove_file(&sidecar).expect("remove sidecar");
        assert!(!fp16_sidecar_matches(&target).expect("missing sidecar check"));
        ensure_fp16_converted(&source, &target, true).expect("recreate sidecar");
        assert!(fp16_sidecar_matches(&target).expect("verify recreated sidecar"));

        // With verification disabled, an existing non-empty target is kept
        // as-is (legacy behavior) and no sidecar is required.
        let disabled_target = dir.path().join("disabled.onnx");
        std::fs::write(&disabled_target, b"existing").expect("write disabled target");
        ensure_fp16_converted(&source, &disabled_target, false).expect("disabled reuse");
        assert_eq!(
            std::fs::read(&disabled_target).expect("read disabled target"),
            b"existing"
        );
        assert!(!fp16_checksum_path(&disabled_target).exists());
    }

    #[test]
    fn cloth_seg_pixel_budget_boundary() {
        assert!(ensure_pixel_budget(4000, 3000, MAX_CLOTH_SEG_PIXELS, "cloth").is_ok());
        let err = ensure_pixel_budget(4000, 3001, MAX_CLOTH_SEG_PIXELS, "cloth")
            .expect_err("over cloth budget");
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("exceeding the limit"), "{err}");
    }

    #[test]
    fn fp16_sidecar_rejects_oversized_and_symlinked_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("converted.onnx");
        std::fs::copy(fp16_fixture(), &target).expect("copy fixture");
        let digest = crate::download::file_hash(&target, HashAlgorithm::Sha256)
            .expect("hash converted target");
        let sidecar = fp16_checksum_path(&target);
        std::fs::write(&sidecar, format!("{digest}\n")).expect("write sidecar");
        assert!(fp16_sidecar_matches(&target).expect("valid sidecar matches"));

        // Valid digest padded beyond the sidecar read cap is rejected.
        std::fs::write(&sidecar, format!("{digest}{}", " ".repeat(5000)))
            .expect("write oversized sidecar");
        assert!(!fp16_sidecar_matches(&target).expect("oversized sidecar rejected"));
        std::fs::write(&sidecar, format!("{digest}\n")).expect("restore sidecar");
        assert!(fp16_sidecar_matches(&target).expect("restored sidecar matches"));

        // Symlinked target is rejected even with matching sidecar contents.
        let link_target = dir.path().join("link-target.onnx");
        if symlink_file(&target, &link_target).is_ok() {
            std::fs::write(fp16_checksum_path(&link_target), format!("{digest}\n"))
                .expect("write link target sidecar");
            assert!(
                !fp16_sidecar_matches(&link_target).expect("symlink target rejected"),
                "symlinked fp16 target must not be reused"
            );
        }

        // Symlinked sidecar is rejected.
        let real_sidecar = dir.path().join("real.sha256");
        std::fs::write(&real_sidecar, format!("{digest}\n")).expect("write real sidecar");
        std::fs::remove_file(&sidecar).expect("remove original sidecar");
        if symlink_file(&real_sidecar, &sidecar).is_ok() {
            assert!(
                !fp16_sidecar_matches(&target).expect("symlink sidecar rejected"),
                "symlinked fp16 checksum sidecar must not be trusted"
            );
        }
    }

    #[cfg(unix)]
    fn symlink_file(original: &Path, link: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(original, link)
    }

    #[cfg(windows)]
    fn symlink_file(original: &Path, link: &Path) -> std::io::Result<()> {
        std::os::windows::fs::symlink_file(original, link)
    }
}
