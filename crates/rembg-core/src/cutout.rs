//! Cutout and compositing operations applied after mask prediction.

use image::{DynamicImage, Rgb, RgbImage, RgbaImage};

use crate::error::{RembgError, Result};
use crate::image_ops::{to_rgb8, to_rgba8};
use crate::matting::{
    ensure_foreground_budget, ensure_matting_pixel_budget, estimate_alpha_cf, trimap_from_mask,
    try_estimate_foreground_ml,
};
use crate::session::Mask;

/// Read a mask pixel, treating an empty mask as fully transparent instead of
/// panicking. Callers in the removal pipeline reject empty masks first.
fn mask_value(mask: &Mask, x: u32, y: u32) -> u8 {
    if mask.width() == 0 || mask.height() == 0 {
        return 0;
    }
    mask.get_pixel(x.min(mask.width() - 1), y.min(mask.height() - 1))[0]
}

fn mask_matches_image(mask: &Mask, width: u32, height: u32) -> bool {
    mask.width() == width && mask.height() == height
}

fn rgba_from_raw(width: u32, height: u32, raw: Vec<u8>) -> RgbaImage {
    RgbaImage::from_raw(width, height, raw).unwrap_or_else(|| RgbaImage::new(width, height))
}

fn scale_by_mask_channel(channel: u8, mask: u32) -> u8 {
    ((u32::from(channel) * mask + 127) / 255) as u8
}

/// Perform a simple cutout: multiply the RGBA image by the mask.
///
/// This mirrors `Image.composite(img, Image.new("RGBA", img.size, 0), mask)`:
/// all four channels, including alpha, are scaled by `mask / 255` with Pillow's
/// integer rounding.
pub fn naive_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let (width, height) = (img.width(), img.height());
    let pixel_count = (width as usize) * (height as usize);
    let mask_matches = mask_matches_image(mask, width, height);

    if let Some(rgb) = img.as_rgb8()
        && mask_matches
    {
        let mut out = vec![0u8; pixel_count * 4];
        let mask_raw = mask.as_raw();
        for ((dst, src), &m) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(rgb.as_raw().as_chunks::<3>().0.iter())
            .zip(mask_raw.iter())
        {
            let m = u32::from(m);
            dst[0] = scale_by_mask_channel(src[0], m);
            dst[1] = scale_by_mask_channel(src[1], m);
            dst[2] = scale_by_mask_channel(src[2], m);
            // scale(255) is exactly m for every m in 0..=255.
            dst[3] = m as u8;
        }
        return rgba_from_raw(width, height, out);
    }

    let converted;
    let rgba = if let Some(rgba) = img.as_rgba8() {
        rgba
    } else {
        converted = to_rgba8(img);
        &converted
    };
    let mut out = vec![0u8; pixel_count * 4];
    let src_raw = rgba.as_raw();
    if mask_matches {
        let mask_raw = mask.as_raw();
        for ((dst, src), &m) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_raw.as_chunks::<4>().0.iter())
            .zip(mask_raw.iter())
        {
            let m = u32::from(m);
            dst[0] = scale_by_mask_channel(src[0], m);
            dst[1] = scale_by_mask_channel(src[1], m);
            dst[2] = scale_by_mask_channel(src[2], m);
            dst[3] = scale_by_mask_channel(src[3], m);
        }
    } else {
        let mask_width = mask.width();
        let mask_height = mask.height();
        let mask_empty = mask_width == 0 || mask_height == 0;
        let mask_raw = mask.as_raw();
        let row_len = width as usize;
        for y in 0..height {
            let my = if mask_empty {
                0
            } else {
                y.min(mask_height - 1)
            };
            for x in 0..width {
                let m = if mask_empty {
                    0
                } else {
                    let mx = x.min(mask_width - 1);
                    u32::from(mask_raw[(my as usize) * (mask_width as usize) + (mx as usize)])
                };
                let pixel = (y as usize) * row_len + (x as usize);
                let src = &src_raw[pixel * 4..pixel * 4 + 4];
                let dst = &mut out[pixel * 4..pixel * 4 + 4];
                dst[0] = scale_by_mask_channel(src[0], m);
                dst[1] = scale_by_mask_channel(src[1], m);
                dst[2] = scale_by_mask_channel(src[2], m);
                dst[3] = scale_by_mask_channel(src[3], m);
            }
        }
    }
    rgba_from_raw(width, height, out)
}

/// Apply the mask as the alpha channel without modifying the input image.
///
/// The input is converted to RGBA (so grayscale, palette and 1-bit inputs work)
/// and the mask replaces the alpha channel.
pub fn putalpha_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let (width, height) = (img.width(), img.height());
    let pixel_count = (width as usize) * (height as usize);
    let mask_matches = mask_matches_image(mask, width, height);

    if mask_matches {
        let mask_raw = mask.as_raw();
        if let Some(rgb) = img.as_rgb8() {
            let mut out = vec![0u8; pixel_count * 4];
            for ((dst, src), &m) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(rgb.as_raw().as_chunks::<3>().0.iter())
                .zip(mask_raw.iter())
            {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = m;
            }
            return rgba_from_raw(width, height, out);
        }
        if let Some(gray) = img.as_luma8() {
            let mut out = vec![0u8; pixel_count * 4];
            for ((dst, &g), &m) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(gray.as_raw().iter())
                .zip(mask_raw.iter())
            {
                dst[0] = g;
                dst[1] = g;
                dst[2] = g;
                dst[3] = m;
            }
            return rgba_from_raw(width, height, out);
        }
        if let Some(gray_alpha) = img.as_luma_alpha8() {
            let mut out = vec![0u8; pixel_count * 4];
            for ((dst, src), &m) in out
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(gray_alpha.as_raw().as_chunks::<2>().0.iter())
                .zip(mask_raw.iter())
            {
                let g = src[0];
                dst[0] = g;
                dst[1] = g;
                dst[2] = g;
                dst[3] = m;
            }
            return rgba_from_raw(width, height, out);
        }
    }

    let mut out = if let Some(rgba) = img.as_rgba8() {
        rgba.clone()
    } else {
        to_rgba8(img)
    };
    if mask_matches {
        let mask_raw = mask.as_raw();
        let raw: &mut [u8] = out.as_mut();
        for (dst, &m) in raw.as_chunks_mut::<4>().0.iter_mut().zip(mask_raw.iter()) {
            dst[3] = m;
        }
    } else {
        let raw: &mut [u8] = out.as_mut();
        for y in 0..height {
            for x in 0..width {
                let idx = ((y as usize) * (width as usize) + (x as usize)) * 4 + 3;
                raw[idx] = mask_value(mask, x, y);
            }
        }
    }
    out
}

/// Estimate the true foreground color and apply the mask as alpha.
///
/// The alpha channel is copied from the mask unchanged; only RGB values are
/// decontaminated using multilevel foreground estimation. Images exceeding the
/// foreground estimation pixel/memory budget return an error before any
/// full-frame working buffers are allocated.
pub fn decontaminate_cutout(img: &DynamicImage, mask: &Mask) -> Result<RgbaImage> {
    let (width, height) = (img.width(), img.height());
    let pixel_count = ensure_foreground_budget(width, height)?;

    let converted_rgb;
    let rgb = if let Some(rgb) = img.as_rgb8() {
        rgb
    } else {
        converted_rgb = to_rgb8(img);
        &converted_rgb
    };
    let mask_matches = mask_matches_image(mask, width, height);

    let mut alpha = Vec::with_capacity(pixel_count);
    if mask_matches {
        alpha.extend(mask.as_raw().iter().map(|&m| f32::from(m) / 255.0));
    } else {
        for y in 0..height {
            for x in 0..width {
                alpha.push(f32::from(mask_value(mask, x, y)) / 255.0);
            }
        }
    }
    let foreground = try_estimate_foreground_ml(rgb, &alpha)?;

    let mut out = vec![0u8; pixel_count * 4];
    if mask_matches {
        let mask_raw = mask.as_raw();
        for ((dst, fg), &a) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(foreground.iter())
            .zip(mask_raw.iter())
        {
            dst[0] = (fg[0].clamp(0.0, 1.0) * 255.0) as u8;
            dst[1] = (fg[1].clamp(0.0, 1.0) * 255.0) as u8;
            dst[2] = (fg[2].clamp(0.0, 1.0) * 255.0) as u8;
            dst[3] = a;
        }
    } else {
        for y in 0..height {
            for x in 0..width {
                let pixel = (y as usize) * (width as usize) + (x as usize);
                let fg = foreground[pixel];
                let dst = &mut out[pixel * 4..pixel * 4 + 4];
                dst[0] = (fg[0].clamp(0.0, 1.0) * 255.0) as u8;
                dst[1] = (fg[1].clamp(0.0, 1.0) * 255.0) as u8;
                dst[2] = (fg[2].clamp(0.0, 1.0) * 255.0) as u8;
                dst[3] = mask_value(mask, x, y);
            }
        }
    }
    Ok(rgba_from_raw(width, height, out))
}

/// Closed-form alpha matting cutout.
///
/// Builds a trimap from the mask, solves for alpha with the closed-form
/// matting Laplacian, then estimates the decontaminated foreground.
pub fn alpha_matting_cutout(
    img: &DynamicImage,
    mask: &Mask,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_structure_size: i32,
) -> Result<RgbaImage> {
    let (width, height) = (img.width(), img.height());
    let pixel_count = ensure_matting_pixel_budget(width, height)?;
    let _ = ensure_foreground_budget(width, height)?;

    let converted_rgb;
    let rgb = if let Some(rgb) = img.as_rgb8() {
        rgb
    } else {
        converted_rgb = to_rgb8(img);
        &converted_rgb
    };
    let (rgb_width, rgb_height) = (rgb.width(), rgb.height());
    if (rgb_width, rgb_height) != (width, height) {
        return Err(RembgError::Matting(
            "converted RGB dimensions do not match the input image".into(),
        ));
    }

    // Normalize the mask to the image size defensively; sessions normally
    // return a mask matching the image.
    let resized_mask;
    let mask = if mask.width() == width && mask.height() == height {
        mask
    } else {
        resized_mask = crate::image_ops::resize_mask_lanczos(mask, width, height);
        &resized_mask
    };

    let trimap = trimap_from_mask(
        mask,
        foreground_threshold,
        background_threshold,
        erode_structure_size,
    );
    let alpha = estimate_alpha_cf(rgb, &trimap)?;
    if alpha.len() != pixel_count {
        return Err(RembgError::Matting(
            "alpha solver returned the wrong number of pixels".into(),
        ));
    }
    let foreground = try_estimate_foreground_ml(rgb, &alpha)?;
    let mut out = vec![0u8; pixel_count * 4];
    for ((dst, fg), &a) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(foreground.iter())
        .zip(alpha.iter())
    {
        dst[0] = (fg[0].clamp(0.0, 1.0) * 255.0) as u8;
        dst[1] = (fg[1].clamp(0.0, 1.0) * 255.0) as u8;
        dst[2] = (fg[2].clamp(0.0, 1.0) * 255.0) as u8;
        dst[3] = (a.clamp(0.0, 1.0) * 255.0) as u8;
    }
    Ok(rgba_from_raw(width, height, out))
}

/// Pillow's `SHIFTFORDIV255` helper used by `ImagingAlphaComposite`.
fn shift_for_div255(value: u32) -> u32 {
    ((value >> 8) + value) >> 8
}

/// Composite an RGBA image over a solid RGBA background in place, matching
/// Pillow's `Image.alpha_composite(background, img)` bit-for-bit (integer
/// fixed-point math with 7 precision bits).
pub(crate) fn apply_background_color_in_place(img: &mut RgbaImage, color: [u8; 4]) {
    let da = u32::from(color[3]);
    let mut coef1 = [0u32; 256];
    let mut coef2 = [0u32; 256];
    let mut out_a = [0u8; 256];
    for sa in 1..=255u32 {
        let blend = da * (255 - sa);
        let outa255 = sa * 255 + blend;
        let c1 = sa * 255 * 255 * 128 / outa255;
        let index = sa as usize;
        coef1[index] = c1;
        coef2[index] = 255 * 128 - c1;
        out_a[index] = shift_for_div255(outa255 + 0x80) as u8;
    }

    let d0 = u32::from(color[0]);
    let d1 = u32::from(color[1]);
    let d2 = u32::from(color[2]);
    let raw: &mut [u8] = img.as_mut();
    for px in raw.as_chunks_mut::<4>().0.iter_mut() {
        let sa = usize::from(px[3]);
        if sa == 0 {
            px.copy_from_slice(&color);
            continue;
        }
        let c1 = coef1[sa];
        let c2 = coef2[sa];
        px[0] = (shift_for_div255(u32::from(px[0]) * c1 + d0 * c2 + (0x80 << 7)) >> 7) as u8;
        px[1] = (shift_for_div255(u32::from(px[1]) * c1 + d1 * c2 + (0x80 << 7)) >> 7) as u8;
        px[2] = (shift_for_div255(u32::from(px[2]) * c1 + d2 * c2 + (0x80 << 7)) >> 7) as u8;
        px[3] = out_a[sa];
    }
}

/// Composite an RGBA image over a solid RGBA background, matching Pillow's
/// `Image.alpha_composite(background, img)` bit-for-bit (integer fixed-point
/// math with 7 precision bits).
pub fn apply_background_color(img: &RgbaImage, color: [u8; 4]) -> RgbaImage {
    let mut out = img.clone();
    apply_background_color_in_place(&mut out, color);
    out
}

/// Convenience helper returning the RGB image normalized to `[0, 1]`.
pub fn rgb_to_normalized(rgb: &RgbImage) -> Vec<[f32; 3]> {
    rgb.pixels()
        .map(|Rgb([r, g, b])| {
            [
                f32::from(*r) / 255.0,
                f32::from(*g) / 255.0,
                f32::from(*b) / 255.0,
            ]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};

    use super::*;

    #[test]
    fn naive_cutout_matches_pillow_composite_rounding() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 1, Rgb([200, 100, 50])));
        let mut mask = GrayImage::new(4, 1);
        for (x, v) in [0u8, 64, 128, 255].into_iter().enumerate() {
            mask.put_pixel(x as u32, 0, Luma([v]));
        }
        let out = naive_cutout(&img, &mask);
        let pixels: Vec<[u8; 4]> = out.pixels().map(|p| p.0).collect();
        assert_eq!(
            pixels,
            vec![
                [0, 0, 0, 0],
                [50, 25, 13, 64],
                [100, 50, 25, 128],
                [200, 100, 50, 255]
            ]
        );
    }

    #[test]
    fn putalpha_preserves_rgb_and_does_not_mutate_input() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 1, Rgb([200, 100, 50])));
        let mut mask = GrayImage::new(2, 1);
        mask.put_pixel(0, 0, Luma([0]));
        mask.put_pixel(1, 0, Luma([128]));
        let out = putalpha_cutout(&img, &mask);
        assert_eq!(out.get_pixel(0, 0), &Rgba([200, 100, 50, 0]));
        assert_eq!(out.get_pixel(1, 0), &Rgba([200, 100, 50, 128]));
        assert_eq!(img.to_rgb8().get_pixel(0, 0), &Rgb([200, 100, 50]));
    }

    #[test]
    fn background_color_matches_pillow_alpha_composite() {
        let mut fg = RgbaImage::new(1, 1);
        fg.put_pixel(0, 0, Rgba([200, 100, 50, 64]));
        let out = apply_background_color(&fg, [255, 255, 255, 128]);
        assert_eq!(out.get_pixel(0, 0), &Rgba([233, 193, 173, 160]));

        // A transparent background leaves the foreground unchanged.
        let out = apply_background_color(&fg, [0, 0, 0, 0]);
        assert_eq!(out.get_pixel(0, 0), &Rgba([200, 100, 50, 64]));

        // Both fully transparent -> transparent black.
        let empty = RgbaImage::from_pixel(1, 1, Rgba([0, 0, 0, 0]));
        let out = apply_background_color(&empty, [0, 0, 0, 0]);
        assert_eq!(out.get_pixel(0, 0), &Rgba([0, 0, 0, 0]));

        // Opaque background hides the foreground.
        let out = apply_background_color(&empty, [10, 20, 30, 255]);
        assert_eq!(out.get_pixel(0, 0), &Rgba([10, 20, 30, 255]));

        // Pillow fixed-point edge cases with translucent backgrounds.
        let mut a = RgbaImage::new(1, 1);
        a.put_pixel(0, 0, Rgba([81, 77, 15, 7]));
        assert_eq!(
            apply_background_color(&a, [198, 74, 29, 194]).get_pixel(0, 0),
            &Rgba([194, 74, 29, 196])
        );
        let mut b = RgbaImage::new(1, 1);
        b.put_pixel(0, 0, Rgba([3, 154, 91, 187]));
        assert_eq!(
            apply_background_color(&b, [82, 37, 136, 3]).get_pixel(0, 0),
            &Rgba([3, 153, 91, 188])
        );
    }

    #[test]
    fn concat_v_multi_copies_pixels_without_blending() {
        let mut a = RgbaImage::new(2, 1);
        a.put_pixel(0, 0, Rgba([200, 100, 50, 128]));
        a.put_pixel(1, 0, Rgba([1, 2, 3, 0]));
        let mut b = RgbaImage::new(1, 2);
        b.put_pixel(0, 0, Rgba([9, 8, 7, 255]));
        b.put_pixel(0, 1, Rgba([4, 5, 6, 64]));
        let out = crate::image_ops::concat_v_multi(vec![
            DynamicImage::ImageRgba8(a),
            DynamicImage::ImageRgba8(b),
        ]);
        let rgba = out.to_rgba8();
        assert_eq!(rgba.dimensions(), (2, 3));
        assert_eq!(rgba.get_pixel(0, 0), &Rgba([200, 100, 50, 128]));
        assert_eq!(rgba.get_pixel(1, 0), &Rgba([1, 2, 3, 0]));
        assert_eq!(rgba.get_pixel(0, 1), &Rgba([9, 8, 7, 255]));
        assert_eq!(rgba.get_pixel(0, 2), &Rgba([4, 5, 6, 64]));
        // The narrower second image leaves the remaining column transparent.
        assert_eq!(rgba.get_pixel(1, 1), &Rgba([0, 0, 0, 0]));
    }
}
