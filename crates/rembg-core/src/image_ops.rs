//! Image decoding, EXIF orientation, conversion and encoding helpers.

use std::borrow::Cow;
use std::io::Cursor;
use std::path::Path;

use image::{
    DynamicImage, GrayAlphaImage, GrayImage, ImageBuffer, ImageDecoder, ImageFormat, ImageReader,
    Luma, LumaA, Rgb, RgbImage, Rgba, RgbaImage,
};

use crate::error::{RembgError, Result};

/// Maximum width or height accepted for decoded images.
const MAX_DECODED_DIMENSION: u32 = 32_768;
/// Maximum decoded pixel count (16 million pixels, e.g. 4000x4000).
///
/// Keeps full-frame downstream working buffers (f32/f64 RGB, masks, cutouts)
/// within a bounded fraction of the process memory budget while still allowing
/// 4K (3840x2160) and 4000x3000 images.
const MAX_DECODED_PIXELS: u64 = 16_000_000;
/// Maximum decoded buffer size (512 MiB).
const MAX_DECODED_BYTES: u64 = 512 * 1024 * 1024;

type Luma16Image = ImageBuffer<Luma<u16>, Vec<u16>>;
type LumaA16Image = ImageBuffer<LumaA<u16>, Vec<u16>>;
type Rgb16Image = ImageBuffer<Rgb<u16>, Vec<u16>>;
type Rgba16Image = ImageBuffer<Rgba<u16>, Vec<u16>>;

/// Compute `width * height` in pixels, rejecting overflowing dimensions.
pub(crate) fn checked_pixel_count(width: u32, height: u32, operation: &str) -> Result<u64> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| RembgError::InvalidInput(format!("{operation} dimensions overflow")))
}

/// Check that an image with the given dimensions fits within `limit` pixels.
///
/// Shared by the decoder and heavy post-decode stages so oversized requests
/// fail before allocating full-frame working buffers.
pub(crate) fn ensure_pixel_budget(
    width: u32,
    height: u32,
    limit: u64,
    operation: &str,
) -> Result<u64> {
    let pixels = checked_pixel_count(width, height, operation)?;
    if pixels > limit {
        return Err(RembgError::InvalidInput(format!(
            "{operation} has {pixels} pixels, exceeding the limit of {limit}"
        )));
    }
    Ok(pixels)
}

fn decode_image(data: &[u8], apply_orientation: bool) -> Result<DynamicImage> {
    if data.is_empty() {
        return Err(RembgError::InvalidInput("empty image data".into()));
    }
    let decoded = decode_image_inner(data, apply_orientation);
    // ICO files can embed a PNG image. If the ICO decoder rejects the embedded
    // PNG (e.g. non-RGBA PNG), retry by locating the PNG signature inside the
    // ICO container and decoding it directly. Python Pillow handles these
    // files, so this keeps parity for a format the `image` crate's ICO decoder
    // cannot process.
    if decoded.is_err()
        && data.len() >= 8
        && data[0] == 0x00
        && data[1] == 0x00
        && data[2] == 0x01
        && data[3] == 0x00
    {
        const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        if let Some(offset) = data
            .windows(PNG_SIGNATURE.len())
            .position(|w| w == PNG_SIGNATURE)
        {
            if let Ok(fallback) = decode_image_inner(&data[offset..], apply_orientation) {
                return Ok(fallback);
            }
        }
    }
    decoded
}

fn decode_image_inner(data: &[u8], apply_orientation: bool) -> Result<DynamicImage> {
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
    limits.max_image_width = Some(MAX_DECODED_DIMENSION);
    limits.max_image_height = Some(MAX_DECODED_DIMENSION);
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    reader.limits(limits);
    if reader.format().is_none() {
        return Err(RembgError::InvalidInput(
            "could not identify image format".into(),
        ));
    }
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| RembgError::InvalidInput(format!("could not decode image: {e}")))?;
    // Enforce the decoded pixel/byte budget before any decoder allocates the
    // full image buffer. Some decoders (notably RLE TGA) only validate their
    // header during `into_decoder`, so the reader limits alone are not enough.
    let (decoded_width, decoded_height) = decoder.dimensions();
    if decoded_width > MAX_DECODED_DIMENSION || decoded_height > MAX_DECODED_DIMENSION {
        return Err(RembgError::InvalidInput(format!(
            "decoded image dimensions {decoded_width}x{decoded_height} exceed the maximum of {MAX_DECODED_DIMENSION} pixels per side"
        )));
    }
    let decoded_pixels = ensure_pixel_budget(
        decoded_width,
        decoded_height,
        MAX_DECODED_PIXELS,
        "decoded image",
    )?;
    let bytes_per_pixel = u64::from(decoder.color_type().bytes_per_pixel());
    let computed_bytes = decoded_pixels
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| RembgError::InvalidInput("decoded image size overflow".into()))?;
    let decoded_bytes = computed_bytes.max(decoder.total_bytes());
    if decoded_bytes > MAX_DECODED_BYTES {
        return Err(RembgError::InvalidInput(format!(
            "decoded image requires {decoded_bytes} bytes, exceeding the limit of {MAX_DECODED_BYTES} bytes"
        )));
    }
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

#[inline]
fn high_byte(value: u16) -> u8 {
    (value >> 8) as u8
}

fn luma16_to_luma8(gray: &Luma16Image) -> GrayImage {
    let data: Vec<u8> = gray
        .as_raw()
        .iter()
        .map(|&value| high_byte(value))
        .collect();
    GrayImage::from_raw(gray.width(), gray.height(), data)
        .unwrap_or_else(|| GrayImage::new(gray.width(), gray.height()))
}

fn luma_a16_to_luma_a8(la: &LumaA16Image) -> GrayAlphaImage {
    let data: Vec<u8> = la.as_raw().iter().map(|&value| high_byte(value)).collect();
    GrayAlphaImage::from_raw(la.width(), la.height(), data)
        .unwrap_or_else(|| GrayAlphaImage::new(la.width(), la.height()))
}

fn rgb16_to_rgb8(rgb: &Rgb16Image) -> RgbImage {
    let data: Vec<u8> = rgb.as_raw().iter().map(|&value| high_byte(value)).collect();
    RgbImage::from_raw(rgb.width(), rgb.height(), data)
        .unwrap_or_else(|| RgbImage::new(rgb.width(), rgb.height()))
}

fn rgba16_to_rgb8(rgba: &Rgba16Image) -> RgbImage {
    let mut data = Vec::with_capacity((rgba.width() as usize) * (rgba.height() as usize) * 3);
    for pixel in rgba.as_raw().as_chunks::<4>().0 {
        data.push(high_byte(pixel[0]));
        data.push(high_byte(pixel[1]));
        data.push(high_byte(pixel[2]));
    }
    RgbImage::from_raw(rgba.width(), rgba.height(), data)
        .unwrap_or_else(|| RgbImage::new(rgba.width(), rgba.height()))
}

fn rgba16_to_rgba8(rgba: &Rgba16Image) -> RgbaImage {
    let data: Vec<u8> = rgba
        .as_raw()
        .iter()
        .map(|&value| high_byte(value))
        .collect();
    RgbaImage::from_raw(rgba.width(), rgba.height(), data)
        .unwrap_or_else(|| RgbaImage::new(rgba.width(), rgba.height()))
}

fn luma8_to_rgba8(gray: &GrayImage) -> RgbaImage {
    let mut data = vec![0u8; gray.as_raw().len() * 4];
    for (dst, &value) in data.as_chunks_mut::<4>().0.iter_mut().zip(gray.as_raw()) {
        *dst = [value, value, value, 255];
    }
    RgbaImage::from_raw(gray.width(), gray.height(), data)
        .unwrap_or_else(|| RgbaImage::new(gray.width(), gray.height()))
}

fn luma_a8_to_rgba8(la: &GrayAlphaImage) -> RgbaImage {
    let mut data = vec![0u8; la.as_raw().len() * 2];
    for (dst, src) in data
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(la.as_raw().as_chunks::<2>().0)
    {
        *dst = [src[0], src[0], src[0], src[1]];
    }
    RgbaImage::from_raw(la.width(), la.height(), data)
        .unwrap_or_else(|| RgbaImage::new(la.width(), la.height()))
}

fn rgb8_to_rgba8(rgb: &RgbImage) -> RgbaImage {
    let mut data = vec![0u8; rgb.as_raw().len() / 3 * 4];
    for (dst, src) in data
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(rgb.as_raw().as_chunks::<3>().0)
    {
        *dst = [src[0], src[1], src[2], 255];
    }
    RgbaImage::from_raw(rgb.width(), rgb.height(), data)
        .unwrap_or_else(|| RgbaImage::new(rgb.width(), rgb.height()))
}

/// Convert any supported image to 8-bit RGB.
///
/// 16-bit variants use Pillow's high-byte conversion (`value >> 8`), matching
/// what `rembg` feeds to models and cutout stages after Pillow loads the image.
pub fn to_rgb8(image: &DynamicImage) -> RgbImage {
    match image {
        DynamicImage::ImageLuma16(gray) => {
            DynamicImage::ImageLuma8(luma16_to_luma8(gray)).to_rgb8()
        }
        DynamicImage::ImageLumaA16(la) => {
            DynamicImage::ImageLumaA8(luma_a16_to_luma_a8(la)).to_rgb8()
        }
        DynamicImage::ImageRgb16(rgb) => rgb16_to_rgb8(rgb),
        DynamicImage::ImageRgba16(rgba) => rgba16_to_rgb8(rgba),
        _ => image.to_rgb8(),
    }
}

/// Convert any supported image to 8-bit RGBA.
///
/// 16-bit variants use Pillow's high-byte conversion (`value >> 8`) for every
/// channel, including alpha; images without alpha become fully opaque.
pub fn to_rgba8(image: &DynamicImage) -> RgbaImage {
    match image {
        DynamicImage::ImageLuma16(gray) => luma8_to_rgba8(&luma16_to_luma8(gray)),
        DynamicImage::ImageLumaA16(la) => luma_a8_to_rgba8(&luma_a16_to_luma_a8(la)),
        DynamicImage::ImageRgb16(rgb) => rgb8_to_rgba8(&rgb16_to_rgb8(rgb)),
        DynamicImage::ImageRgba16(rgba) => rgba16_to_rgba8(rgba),
        _ => image.to_rgba8(),
    }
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
        _ => rgb_image_to_luma8_pillow(&to_rgb8(image)),
    }
}

fn opaque_alpha(width: u32, height: u32) -> GrayImage {
    GrayImage::from_pixel(width, height, Luma([255]))
}

/// Extract the alpha channel of an image as an 8-bit mask.
///
/// Images without an alpha channel yield a fully opaque mask (255). 16-bit
/// alpha channels use the high byte, matching Pillow's 16-bit RGBA/LA loads.
pub fn extract_alpha(image: &DynamicImage) -> GrayImage {
    match image {
        DynamicImage::ImageLuma8(gray) => opaque_alpha(gray.width(), gray.height()),
        DynamicImage::ImageRgb8(rgb) => opaque_alpha(rgb.width(), rgb.height()),
        DynamicImage::ImageLuma16(gray) => opaque_alpha(gray.width(), gray.height()),
        DynamicImage::ImageRgb16(rgb) => opaque_alpha(rgb.width(), rgb.height()),
        DynamicImage::ImageLumaA8(la) => {
            let data: Vec<u8> = la
                .as_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|px| px[1])
                .collect();
            GrayImage::from_raw(la.width(), la.height(), data)
                .unwrap_or_else(|| GrayImage::new(la.width(), la.height()))
        }
        DynamicImage::ImageRgba8(rgba) => {
            let data: Vec<u8> = rgba
                .as_raw()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3])
                .collect();
            GrayImage::from_raw(rgba.width(), rgba.height(), data)
                .unwrap_or_else(|| GrayImage::new(rgba.width(), rgba.height()))
        }
        DynamicImage::ImageLumaA16(la) => {
            let data: Vec<u8> = la
                .as_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|px| high_byte(px[1]))
                .collect();
            GrayImage::from_raw(la.width(), la.height(), data)
                .unwrap_or_else(|| GrayImage::new(la.width(), la.height()))
        }
        DynamicImage::ImageRgba16(rgba) => {
            let data: Vec<u8> = rgba
                .as_raw()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| high_byte(px[3]))
                .collect();
            GrayImage::from_raw(rgba.width(), rgba.height(), data)
                .unwrap_or_else(|| GrayImage::new(rgba.width(), rgba.height()))
        }
        _ => {
            let rgba = to_rgba8(image);
            let data: Vec<u8> = rgba
                .as_raw()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3])
                .collect();
            GrayImage::from_raw(rgba.width(), rgba.height(), data)
                .unwrap_or_else(|| GrayImage::new(rgba.width(), rgba.height()))
        }
    }
}

/// Borrow an 8-bit model/cutout image, converting 16-bit inputs via high byte.
///
/// Pillow's 16-bit conversions keep the high byte (`value >> 8`) for model
/// input and cutouts (16-bit grayscale is clipped by Pillow's own `convert`,
/// so rembg shifts it before use) while the original 16-bit image is kept for
/// the no-mask fallback. Non-16-bit inputs are borrowed unchanged.
pub(crate) fn prepare_model_image_cow(image: &DynamicImage) -> Cow<'_, DynamicImage> {
    match image {
        DynamicImage::ImageLuma16(gray) => {
            Cow::Owned(DynamicImage::ImageLuma8(luma16_to_luma8(gray)))
        }
        DynamicImage::ImageLumaA16(la) => {
            Cow::Owned(DynamicImage::ImageLumaA8(luma_a16_to_luma_a8(la)))
        }
        DynamicImage::ImageRgb16(rgb) => Cow::Owned(DynamicImage::ImageRgb8(rgb16_to_rgb8(rgb))),
        DynamicImage::ImageRgba16(rgba) => {
            Cow::Owned(DynamicImage::ImageRgba8(rgba16_to_rgba8(rgba)))
        }
        other => Cow::Borrowed(other),
    }
}

/// Return the 8-bit image handed to the model and cutout stages.
///
/// Converts every 16-bit variant to its 8-bit high-byte equivalent and clones
/// all other inputs unchanged. Callers that only need a borrowed view should
/// use the internal copy-on-write helper instead.
pub fn prepare_model_image(image: &DynamicImage) -> DynamicImage {
    prepare_model_image_cow(image).into_owned()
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
    let dst_stride = width as usize * 4;
    let canvas_raw: &mut [u8] = canvas.as_mut();
    let mut top = 0u32;
    for image in &images {
        let src_w = image.width() as usize;
        let src_h = image.height() as usize;
        let copy_width = width.min(image.width()) as usize;
        if copy_width > 0 {
            let copy_bytes = copy_width * 4;
            let base = top as usize * dst_stride;
            match image {
                DynamicImage::ImageRgba8(rgba) => {
                    let src_raw = rgba.as_raw();
                    let src_stride = src_w * 4;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        dst_row.copy_from_slice(&src_raw[src_start..src_start + copy_bytes]);
                    }
                }
                DynamicImage::ImageRgb8(rgb) => {
                    let src_raw = rgb.as_raw();
                    let src_stride = src_w * 3;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        let src_row = &src_raw[src_start..src_start + copy_width * 3];
                        for (dst_px, src_px) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.as_chunks::<3>().0)
                        {
                            *dst_px = [src_px[0], src_px[1], src_px[2], 255];
                        }
                    }
                }
                DynamicImage::ImageLuma8(gray) => {
                    let src_raw = gray.as_raw();
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_w;
                        let src_row = &src_raw[src_start..src_start + copy_width];
                        for (dst_px, &value) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.iter())
                        {
                            *dst_px = [value, value, value, 255];
                        }
                    }
                }
                DynamicImage::ImageLumaA8(la) => {
                    let src_raw = la.as_raw();
                    let src_stride = src_w * 2;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        let src_row = &src_raw[src_start..src_start + copy_width * 2];
                        for (dst_px, src_px) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.as_chunks::<2>().0)
                        {
                            *dst_px = [src_px[0], src_px[0], src_px[0], src_px[1]];
                        }
                    }
                }
                DynamicImage::ImageLuma16(gray) => {
                    let src_raw = gray.as_raw();
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_w;
                        let src_row = &src_raw[src_start..src_start + copy_width];
                        for (dst_px, &value) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.iter())
                        {
                            let value = high_byte(value);
                            *dst_px = [value, value, value, 255];
                        }
                    }
                }
                DynamicImage::ImageLumaA16(la) => {
                    let src_raw = la.as_raw();
                    let src_stride = src_w * 2;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        let src_row = &src_raw[src_start..src_start + copy_width * 2];
                        for (dst_px, src_px) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.as_chunks::<2>().0)
                        {
                            let value = high_byte(src_px[0]);
                            *dst_px = [value, value, value, high_byte(src_px[1])];
                        }
                    }
                }
                DynamicImage::ImageRgb16(rgb) => {
                    let src_raw = rgb.as_raw();
                    let src_stride = src_w * 3;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        let src_row = &src_raw[src_start..src_start + copy_width * 3];
                        for (dst_px, src_px) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.as_chunks::<3>().0)
                        {
                            *dst_px = [
                                high_byte(src_px[0]),
                                high_byte(src_px[1]),
                                high_byte(src_px[2]),
                                255,
                            ];
                        }
                    }
                }
                DynamicImage::ImageRgba16(rgba) => {
                    let src_raw = rgba.as_raw();
                    let src_stride = src_w * 4;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        let src_row = &src_raw[src_start..src_start + copy_width * 4];
                        for (dst_px, src_px) in dst_row
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(src_row.as_chunks::<4>().0)
                        {
                            *dst_px = [
                                high_byte(src_px[0]),
                                high_byte(src_px[1]),
                                high_byte(src_px[2]),
                                high_byte(src_px[3]),
                            ];
                        }
                    }
                }
                other => {
                    let converted = to_rgba8(other);
                    let src_raw = converted.as_raw();
                    let src_stride = src_w * 4;
                    for y in 0..src_h {
                        let dst_start = base + y * dst_stride;
                        let dst_row = &mut canvas_raw[dst_start..dst_start + copy_bytes];
                        let src_start = y * src_stride;
                        dst_row.copy_from_slice(&src_raw[src_start..src_start + copy_bytes]);
                    }
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_budget_accepts_common_photo_and_4k_sizes() {
        for (width, height) in [(3840u32, 2160u32), (4000, 3000), (4000, 4000)] {
            let pixels = ensure_pixel_budget(width, height, MAX_DECODED_PIXELS, "decoded image")
                .expect("size within decode budget");
            assert_eq!(pixels, u64::from(width) * u64::from(height));
        }
    }

    #[test]
    fn pixel_budget_rejects_boundary_above_limit() {
        // Exactly 16M pixels is allowed; one more row is rejected.
        assert!(ensure_pixel_budget(4000, 4000, MAX_DECODED_PIXELS, "decoded image").is_ok());
        let err = ensure_pixel_budget(4000, 4001, MAX_DECODED_PIXELS, "decoded image")
            .expect_err("16,004,000 pixels must be rejected");
        assert!(matches!(err, RembgError::InvalidInput(_)), "{err:?}");
        let message = err.to_string();
        assert!(message.contains("16004000"), "{message}");
        assert!(message.contains("exceeding the limit"), "{message}");
        assert!(message.contains("16000000"), "{message}");

        // 8000x8000 (64M) and 10000x10000 (100M) exceed the cap.
        assert!(ensure_pixel_budget(8000, 8000, MAX_DECODED_PIXELS, "decoded image").is_err());
        assert!(ensure_pixel_budget(10_000, 10_000, MAX_DECODED_PIXELS, "decoded image").is_err());
    }

    #[test]
    fn pixel_budget_helper_honors_explicit_limit_and_overflow() {
        assert!(ensure_pixel_budget(10, 10, 100, "test").is_ok());
        let err = ensure_pixel_budget(10, 11, 100, "test").expect_err("limit exceeded");
        assert!(matches!(err, RembgError::InvalidInput(_)));
        assert!(err.to_string().contains("test has 110 pixels"), "{err}");
        assert!(ensure_pixel_budget(u32::MAX, u32::MAX, u64::MAX, "test").is_ok());
    }
}
