//! `ViTMatte` learned edge refinement.
//!
//! `ViTMatte` predicts an alpha matte directly from an RGB image and a trimap.
//! The model runs at a fixed 1024x1024 resolution; the image and trimap are
//! resized in and the predicted alpha is resized back out.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use image::imageops::FilterType;
use image::{DynamicImage, GrayImage};
use parking_lot::Mutex;

use crate::error::{RembgError, Result};
use crate::image_ops::{f32_mask_to_gray, resize_mask_nearest, resize_rgb_bilinear, to_rgb8};
use crate::onnx::{OrtLoadOptions, OrtModel};
use crate::session::Mask;
use crate::{download, paths};

pub const INPUT_SIZE: u32 = 1024;
pub const BASE_URL: &str = "https://github.com/danielgatis/rembg/releases/download/v0.0.0";
pub const DEFAULT_VARIANT: &str = "small-distinctions-646";

/// Known checkpoints as `(name, file name, sha256)`.
pub const VARIANTS: &[(&str, &str, &str)] = &[
    (
        "small-distinctions-646",
        "vitmatte-small-distinctions-646.onnx",
        "d232841ac9d9657df3e62f6c92ed425ee25df18d337245cd8b903fc1ba183631",
    ),
    (
        "small-composition-1k",
        "vitmatte-small-composition-1k.onnx",
        "659b9bb2870f80cffbe20dae4c7f18417fbdf68c0195861d24e9082c28373a24",
    ),
    (
        "base-distinctions-646",
        "vitmatte-base-distinctions-646.onnx",
        "d30190833269c1bec3e37319fe67af151028d3be32f6f60f6663a51b209cc8c1",
    ),
    (
        "base-composition-1k",
        "vitmatte-base-composition-1k.onnx",
        "87bb10979f816061497ba6867b338c65a05cebd7d1507f6dde92a86382dec1f2",
    ),
];

static SESSIONS: OnceLock<Mutex<HashMap<String, Arc<OrtModel>>>> = OnceLock::new();

pub use crate::postprocess::trimap_from_mask;

/// Look up the file name and sha256 digest for a known variant.
pub fn variant_spec(variant: &str) -> Option<(&'static str, &'static str)> {
    VARIANTS
        .iter()
        .find(|entry| entry.0 == variant)
        .map(|entry| (entry.1, entry.2))
}

/// Validate a `ViTMatte` variant name, defaulting when `variant` is `None`.
pub fn resolve_variant(variant: Option<&str>) -> Result<String> {
    let Some(variant) = variant else {
        return Ok(DEFAULT_VARIANT.to_string());
    };
    if variant_spec(variant).is_some() {
        return Ok(variant.to_string());
    }
    let mut names: Vec<&str> = VARIANTS.iter().map(|entry| entry.0).collect();
    names.sort_unstable();
    Err(RembgError::InvalidInput(format!(
        "unknown vitmatte_model {variant:?}. Available: {}",
        names.join(", ")
    )))
}

/// Resolve the checkpoint path for `variant`, downloading it when missing.
pub fn download_models(variant: Option<&str>) -> Result<PathBuf> {
    let variant = resolve_variant(variant)?;
    let (fname, sha256) = variant_spec(&variant)
        .ok_or_else(|| RembgError::Other(format!("unknown vitmatte_model {variant:?}")))?;

    if let Some(existing) = paths::resolve_existing("vitmatte", fname) {
        return Ok(existing);
    }

    let url = format!("{BASE_URL}/{fname}");
    let hash = format!("sha256:{sha256}");
    let known_hash = if paths::checksum_disabled() {
        None
    } else {
        Some(hash.as_str())
    };
    let model_dir = paths::model_dir("vitmatte");
    download::retrieve(&url, known_hash, fname, &model_dir, true)?;
    Ok(model_dir.join(fname))
}

fn omp_num_threads() -> Option<usize> {
    std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&threads| threads > 0)
}

/// Load the model once per variant; each checkpoint is 110-380 MB.
pub fn get_session(variant: &str) -> Result<Arc<OrtModel>> {
    let variant = resolve_variant(Some(variant))?;
    let sessions = SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = sessions.lock();
        if let Some(model) = guard.get(&variant) {
            return Ok(Arc::clone(model));
        }
    }

    let path = download_models(Some(&variant))?;
    let mut options = OrtLoadOptions::default();
    if let Some(threads) = omp_num_threads() {
        options.threads = Some(threads);
    }
    let model = Arc::new(OrtModel::load(&path, &options)?);

    let mut guard = sessions.lock();
    let cached = guard.entry(variant).or_insert_with(|| Arc::clone(&model));
    Ok(Arc::clone(cached))
}

/// Resize the image and trimap to 1024x1024 and pack them into the NCHW
/// `pixel_values` tensor expected by `ViTMatte`.
pub fn build_vitmatte_input(
    image: &DynamicImage,
    trimap: &GrayImage,
) -> Result<(Vec<i64>, Vec<f32>)> {
    if image.width() == 0 || image.height() == 0 {
        return Err(RembgError::InvalidInput("image has zero size".into()));
    }
    if trimap.width() == 0 || trimap.height() == 0 {
        return Err(RembgError::InvalidInput("trimap has zero size".into()));
    }

    let rgb = to_rgb8(image);
    let rgb = resize_rgb_bilinear(&rgb, INPUT_SIZE, INPUT_SIZE);
    let trimap = resize_mask_nearest(trimap, INPUT_SIZE, INPUT_SIZE);

    let plane = (INPUT_SIZE * INPUT_SIZE) as usize;
    let mut data = Vec::with_capacity(4 * plane);
    for channel in 0..3 {
        data.extend(
            rgb.as_raw()
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| f32::from(pixel[channel]) / 255.0),
        );
    }
    data.extend(
        trimap
            .as_raw()
            .iter()
            .map(|&value| f32::from(value) / 255.0),
    );

    let shape = vec![1, 4, i64::from(INPUT_SIZE), i64::from(INPUT_SIZE)];
    Ok((shape, data))
}

/// Clip a predicted alpha plane to `[0, 1]`, convert it to 8-bit and resize it
/// to the target dimensions with bilinear filtering.
pub fn alpha_from_output(
    values: &[f32],
    width: u32,
    height: u32,
    target_w: u32,
    target_h: u32,
) -> Result<Mask> {
    if width == 0 || height == 0 || target_w == 0 || target_h == 0 {
        return Err(RembgError::InvalidInput(
            "alpha dimensions must be non-zero".into(),
        ));
    }
    let expected = width as usize * height as usize;
    if values.len() != expected {
        return Err(RembgError::Matting(format!(
            "expected {expected} alpha values for {width}x{height}, got {}",
            values.len()
        )));
    }

    let alpha = f32_mask_to_gray(values, width, height);
    if alpha.width() == target_w && alpha.height() == target_h {
        return Ok(alpha);
    }
    Ok(image::imageops::resize(
        &alpha,
        target_w,
        target_h,
        FilterType::Triangle,
    ))
}

/// Refine a mask into an alpha matte for `image` using `ViTMatte`.
pub fn vitmatte_alpha(
    image: &DynamicImage,
    mask: &Mask,
    variant: Option<&str>,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_size: i32,
) -> Result<Mask> {
    let variant = resolve_variant(variant)?;
    let session = get_session(&variant)?;

    let trimap = trimap_from_mask(mask, foreground_threshold, background_threshold, erode_size);
    let (shape, data) = build_vitmatte_input(image, &trimap)?;

    let input_name = if session
        .input_names()
        .iter()
        .any(|name| name == "pixel_values")
    {
        "pixel_values"
    } else {
        session
            .input_names()
            .first()
            .map_or("pixel_values", String::as_str)
    };
    let outputs = session.run_named(vec![(input_name, shape, data)])?;
    let (_, values) = outputs
        .into_iter()
        .next()
        .ok_or_else(|| RembgError::Ort("ViTMatte model returned no outputs".into()))?;

    let expected = (INPUT_SIZE * INPUT_SIZE) as usize;
    let values = values
        .as_slice()
        .get(..expected)
        .unwrap_or(values.as_slice());
    alpha_from_output(
        values,
        INPUT_SIZE,
        INPUT_SIZE,
        image.width(),
        image.height(),
    )
}
