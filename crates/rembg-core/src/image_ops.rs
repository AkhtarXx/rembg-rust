//! Image decoding, EXIF orientation, conversion and encoding helpers.

use std::io::Cursor;
use std::path::Path;

use image::imageops::FilterType;
use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageFormat, ImageReader, Luma, Rgb, RgbImage, Rgba,
    RgbaImage,
};

use crate::error::{RembgError, Result};

/// Decode an encoded image and apply its EXIF orientation, matching
/// `PIL.ImageOps.exif_transpose`.
pub fn load_image(data: &[u8]) -> Result<DynamicImage> {
    if data.is_empty() {
        return Err(RembgError::InvalidInput("empty image data".into()));
    }
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| RembgError::InvalidInput(format!("could not read image header: {e}")))?;
    // Bound decoder allocations and dimensions to resist decompression bombs.
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(32_768);
    limits.max_image_height = Some(32_768);
    limits.max_alloc = Some(512 * 1024 * 1024);
    reader.limits(limits);
    if reader.format().is_none() {
        return Err(RembgError::InvalidInput(
            "could not identify image format".into(),
        ));
    }
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| RembgError::InvalidInput(format!("could not decode image: {e}")))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

/// Read and decode an image file, applying EXIF orientation.
pub fn load_image_file(path: &Path) -> Result<DynamicImage> {
    let bytes = std::fs::read(path)?;
    load_image(&bytes)
}

/// Encode an image as PNG bytes.
pub fn encode_png(image: &DynamicImage) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    image.write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// Convert any supported image to 8-bit RGB.
pub fn to_rgb8(image: &DynamicImage) -> RgbImage {
    image.to_rgb8()
}

/// Convert any supported image to 8-bit RGBA.
pub fn to_rgba8(image: &DynamicImage) -> RgbaImage {
    image.to_rgba8()
}

/// Convert any supported image to 8-bit luminance.
pub fn to_gray8(image: &DynamicImage) -> GrayImage {
    image.to_luma8()
}

/// Extract the alpha channel of an image as an 8-bit mask.
///
/// Images without an alpha channel yield a fully opaque mask (255).
pub fn extract_alpha(image: &DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(gray) => {
            GrayImage::from_pixel(gray.width(), gray.height(), Luma([255]))
        }
        DynamicImage::ImageLumaA8(la) => GrayImage::from_fn(la.width(), la.height(), |x, y| {
            Luma([la.get_pixel(x, y)[1]])
        }),
        _ => {
            let rgba = image.to_rgba8();
            GrayImage::from_fn(rgba.width(), rgba.height(), |x, y| {
                Luma([rgba.get_pixel(x, y)[3]])
            })
        }
    }
}

/// Return the 8-bit image handed to the model and cutout stages.
///
/// Pillow converts 16-bit grayscale to 8-bit by clipping, not scaling, so the
/// original rembg code keeps the high byte for the model and cutouts and keeps
/// the original 16-bit image for the no-mask fallback. This function returns
/// that high-byte image for 16-bit grayscale input and an unchanged clone for
/// everything else.
pub fn prepare_model_image(image: &DynamicImage) -> DynamicImage {
    match image {
        DynamicImage::ImageLuma16(gray) => {
            let high = GrayImage::from_fn(gray.width(), gray.height(), |x, y| {
                Luma([(gray.get_pixel(x, y)[0] >> 8) as u8])
            });
            DynamicImage::ImageLuma8(high)
        }
        other => other.clone(),
    }
}

/// Resize an RGB image with Lanczos3 (used for model normalization).
pub fn resize_rgb(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.width() == width && image.height() == height {
        return image.clone();
    }
    image::imageops::resize(image, width, height, FilterType::Lanczos3)
}

/// Resize an RGB image with bilinear filtering (`ViTMatte` input).
pub fn resize_rgb_bilinear(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    if image.width() == width && image.height() == height {
        return image.clone();
    }
    image::imageops::resize(image, width, height, FilterType::Triangle)
}

/// Resize an 8-bit mask with Lanczos3, matching Pillow's `LANCZOS` resize.
pub fn resize_mask_lanczos(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    if mask.width() == width && mask.height() == height {
        return mask.clone();
    }
    image::imageops::resize(mask, width, height, FilterType::Lanczos3)
}

/// Resize an 8-bit mask with nearest-neighbour filtering.
///
/// Used for class-label masks, where interpolation would invent labels that do
/// not exist in the model output.
pub fn resize_mask_nearest(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    if mask.width() == width && mask.height() == height {
        return mask.clone();
    }
    image::imageops::resize(mask, width, height, FilterType::Nearest)
}

/// Convert a float mask in `[0, 1]` to an 8-bit mask using truncation, matching
/// `NumPy`'s `(pred * 255).astype(np.uint8)`.
pub fn f32_mask_to_gray(values: &[f32], width: u32, height: u32) -> GrayImage {
    let mut out = GrayImage::new(width, height);
    for (i, &v) in values.iter().take((width * height) as usize).enumerate() {
        let x = i as u32 % width;
        let y = i as u32 / width;
        out.put_pixel(x, y, Luma([(v.clamp(0.0, 1.0) * 255.0) as u8]));
    }
    out
}

/// Vertical concatenation of cutout images, matching `get_concat_v_multi`.
///
/// A single image is returned unchanged. Multiple images are pasted into one
/// RGBA canvas whose width is the first image's width and whose height is the
/// sum of all heights. Images narrower than the canvas keep transparent pixels
/// on the right, exactly like Pillow's paste without a mask.
pub fn concat_v_multi(images: Vec<DynamicImage>) -> DynamicImage {
    if images.len() == 1 {
        if let Some(single) = images.into_iter().next() {
            return single;
        }
        return DynamicImage::ImageRgba8(RgbaImage::new(0, 0));
    }
    if images.is_empty() {
        return DynamicImage::ImageRgba8(RgbaImage::new(0, 0));
    }

    let width = images[0].width();
    let total_height: u32 = images.iter().map(DynamicImage::height).sum();
    let mut canvas = RgbaImage::from_pixel(width, total_height, Rgba([0, 0, 0, 0]));
    let mut top = 0u32;
    for image in &images {
        let rgba = image.to_rgba8();
        let copy_width = width.min(rgba.width());
        for y in 0..rgba.height() {
            for x in 0..copy_width {
                canvas.put_pixel(x, top + y, *rgba.get_pixel(x, y));
            }
        }
        top += image.height();
    }
    DynamicImage::ImageRgba8(canvas)
}

/// Paste an RGB image into an RGBA canvas, preserving alpha 255.
pub fn rgb_to_rgba(image: &RgbImage) -> RgbaImage {
    let mut out = RgbaImage::new(image.width(), image.height());
    for (x, y, Rgb([r, g, b])) in image.enumerate_pixels() {
        out.put_pixel(x, y, Rgba([*r, *g, *b, 255]));
    }
    out
}
