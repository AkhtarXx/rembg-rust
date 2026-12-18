//! Image decoding, EXIF orientation, conversion and encoding helpers.

use std::io::Cursor;
use std::path::Path;

use image::{
    DynamicImage, GrayImage, ImageDecoder, ImageFormat, ImageReader, Luma, Rgb, RgbImage, Rgba,
    RgbaImage,
};

use crate::error::{RembgError, Result};

fn decode_image(data: &[u8], apply_orientation: bool) -> Result<DynamicImage> {
    if data.is_empty() {
        return Err(RembgError::InvalidInput("empty image data".into()));
    }
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|e| RembgError::InvalidInput(format!("could not read image header: {e}")))?;
    // TGA has no magic signature, so content sniffing cannot identify it. Try
    // the TGA decoder as a fallback; its header validation rejects non-TGA
    // bytes. Limits below still bound dimensions and allocations.
    if reader.format().is_none() {
        reader.set_format(ImageFormat::Tga);
    }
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
    if apply_orientation {
        image.apply_orientation(orientation);
    }
    Ok(image)
}

/// Decode an encoded image and apply its EXIF orientation, matching
/// `PIL.ImageOps.exif_transpose`.
pub fn load_image(data: &[u8]) -> Result<DynamicImage> {
    decode_image(data, true)
}

/// Decode an encoded image without applying EXIF orientation, matching
/// `PIL.Image.open` as used for remote API responses.
pub fn load_image_no_orientation(data: &[u8]) -> Result<DynamicImage> {
    decode_image(data, false)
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

#[inline]
fn rgb_to_luma8_pillow(r: u8, g: u8, b: u8) -> u8 {
    // Pillow's Convert.c L24 macro: ITU-R 601-2 fixed-point luma with rounding.
    let value = u32::from(r) * 19_595 + u32::from(g) * 38_470 + u32::from(b) * 7_471 + 0x8000;
    (value >> 16) as u8
}

fn rgb_image_to_luma8_pillow(rgb: &RgbImage) -> GrayImage {
    let mut out = GrayImage::new(rgb.width(), rgb.height());
    for (dst, src) in out.as_mut().iter_mut().zip(rgb.as_raw().as_chunks::<3>().0) {
        *dst = rgb_to_luma8_pillow(src[0], src[1], src[2]);
    }
    out
}

/// Convert an image to 8-bit luminance matching Pillow's `Image.convert("L")`.
///
/// RGB and RGBA pixels use Pillow's BT.601 fixed-point luma formula with
/// rounding (alpha is ignored). Grayscale and grayscale-alpha keep the luma
/// channel; 16-bit grayscale clips to `u8` like Pillow's `I;16` conversion,
/// while 16-bit RGB/RGBA images use their high bytes.
pub fn to_luma8_pillow(image: &DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(gray) => gray.clone(),
        DynamicImage::ImageLumaA8(la) => {
            let mut out = GrayImage::new(la.width(), la.height());
            for (dst, src) in out.as_mut().iter_mut().zip(la.as_raw().as_chunks::<2>().0) {
                *dst = src[0];
            }
            out
        }
        DynamicImage::ImageRgb8(rgb) => rgb_image_to_luma8_pillow(rgb),
        DynamicImage::ImageRgba8(rgba) => {
            let mut out = GrayImage::new(rgba.width(), rgba.height());
            for (dst, src) in out
                .as_mut()
                .iter_mut()
                .zip(rgba.as_raw().as_chunks::<4>().0)
            {
                *dst = rgb_to_luma8_pillow(src[0], src[1], src[2]);
            }
            out
        }
        DynamicImage::ImageLuma16(gray) => {
            let mut out = GrayImage::new(gray.width(), gray.height());
            for (dst, pixel) in out.as_mut().iter_mut().zip(gray.pixels()) {
                *dst = pixel.0[0].min(255) as u8;
            }
            out
        }
        DynamicImage::ImageLumaA16(la) => {
            let mut out = GrayImage::new(la.width(), la.height());
            for (dst, pixel) in out.as_mut().iter_mut().zip(la.pixels()) {
                *dst = (pixel.0[0] >> 8) as u8;
            }
            out
        }
        DynamicImage::ImageRgb16(rgb) => {
            let mut out = GrayImage::new(rgb.width(), rgb.height());
            for (dst, pixel) in out.as_mut().iter_mut().zip(rgb.pixels()) {
                let [r, g, b] = pixel.0;
                *dst = rgb_to_luma8_pillow((r >> 8) as u8, (g >> 8) as u8, (b >> 8) as u8);
            }
            out
        }
        DynamicImage::ImageRgba16(rgba) => {
            let mut out = GrayImage::new(rgba.width(), rgba.height());
            for (dst, pixel) in out.as_mut().iter_mut().zip(rgba.pixels()) {
                let [r, g, b, _] = pixel.0;
                *dst = rgb_to_luma8_pillow((r >> 8) as u8, (g >> 8) as u8, (b >> 8) as u8);
            }
            out
        }
        _ => rgb_image_to_luma8_pillow(&image.to_rgb8()),
    }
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
///
/// Matches Pillow's `Image.resize(..., Image.Resampling.LANCZOS)`.
pub fn resize_rgb(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    crate::resize::resize_rgb_lanczos(image, width, height)
}

/// Resize an RGB image with bilinear filtering (`ViTMatte` input).
///
/// Matches Pillow's `Image.resize(..., Image.Resampling.BILINEAR)`.
pub fn resize_rgb_bilinear(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    crate::resize::resize_rgb_bilinear(image, width, height)
}

/// Resize an 8-bit mask with Lanczos3, matching Pillow's `LANCZOS` resize.
pub fn resize_mask_lanczos(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    crate::resize::resize_gray_lanczos(mask, width, height)
}

/// Resize an 8-bit mask with bilinear filtering, matching Pillow's `BILINEAR`.
pub fn resize_mask_bilinear(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    crate::resize::resize_gray_bilinear(mask, width, height)
}

/// Resize an 8-bit mask with nearest-neighbour filtering.
///
/// Used for class-label masks, where interpolation would invent labels that do
/// not exist in the model output. Matches Pillow's `NEAREST` resize.
pub fn resize_mask_nearest(mask: &GrayImage, width: u32, height: u32) -> GrayImage {
    crate::resize::resize_gray_nearest(mask, width, height)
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
