//! Cutout and compositing operations applied after mask prediction.

use image::{DynamicImage, Rgb, RgbImage, Rgba, RgbaImage};

use crate::error::{RembgError, Result};
use crate::image_ops::to_rgb8;
use crate::matting::{estimate_alpha_cf, estimate_foreground_ml, trimap_from_mask};
use crate::session::Mask;

/// Read a mask pixel, treating an empty mask as fully transparent instead of
/// panicking. Callers in the removal pipeline reject empty masks first.
fn mask_value(mask: &Mask, x: u32, y: u32) -> u8 {
    if mask.width() == 0 || mask.height() == 0 {
        return 0;
    }
    mask.get_pixel(x.min(mask.width() - 1), y.min(mask.height() - 1))[0]
}

/// Perform a simple cutout: multiply the RGBA image by the mask.
///
/// This mirrors `Image.composite(img, Image.new("RGBA", img.size, 0), mask)`:
/// all four channels, including alpha, are scaled by `mask / 255` with Pillow's
/// integer rounding.
pub fn naive_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let src = img.to_rgba8();
    let (w, h) = (src.width(), src.height());
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = src.get_pixel(x, y);
            let m = u32::from(mask_value(mask, x, y));
            let scale = |c: u8| -> u8 { ((u32::from(c) * m + 127) / 255) as u8 };
            out.put_pixel(
                x,
                y,
                Rgba([scale(p[0]), scale(p[1]), scale(p[2]), scale(p[3])]),
            );
        }
    }
    out
}

/// Apply the mask as the alpha channel without modifying the input image.
///
/// The input is converted to RGBA (so grayscale, palette and 1-bit inputs work)
/// and the mask replaces the alpha channel.
pub fn putalpha_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let mut out = img.to_rgba8();
    let (w, h) = (out.width(), out.height());
    for y in 0..h {
        for x in 0..w {
            out.get_pixel_mut(x, y)[3] = mask_value(mask, x, y);
        }
    }
    out
}

/// Estimate the true foreground color and apply the mask as alpha.
///
/// The alpha channel is copied from the mask unchanged; only RGB values are
/// decontaminated using multilevel foreground estimation.
pub fn decontaminate_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let rgb = to_rgb8(img);
    let (w, h) = (rgb.width(), rgb.height());
    let mut alpha = vec![0.0f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let m = mask_value(mask, x, y);
            alpha[(y * w + x) as usize] = f32::from(m) / 255.0;
        }
    }
    let foreground = estimate_foreground_ml(&rgb, &alpha);
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let fg = foreground[i];
            let a = mask_value(mask, x, y);
            out.put_pixel(
                x,
                y,
                Rgba([
                    (fg[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (fg[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (fg[2].clamp(0.0, 1.0) * 255.0) as u8,
                    a,
                ]),
            );
        }
    }
    out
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
    let rgb: RgbImage = to_rgb8(img);
    let (w, h) = (rgb.width(), rgb.height());

    // Normalize the mask to the image size defensively; sessions normally
    // return a mask matching the image.
    let mask = if mask.width() == w && mask.height() == h {
        mask.clone()
    } else {
        crate::image_ops::resize_mask_lanczos(mask, w, h)
    };

    let trimap = trimap_from_mask(
        &mask,
        foreground_threshold,
        background_threshold,
        erode_structure_size,
    );
    let alpha = estimate_alpha_cf(&rgb, &trimap)?;
    if alpha.len() != (w * h) as usize {
        return Err(RembgError::Matting(
            "alpha solver returned the wrong number of pixels".into(),
        ));
    }
    let foreground = estimate_foreground_ml(&rgb, &alpha);
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let fg = foreground[i];
            let a = alpha[i];
            out.put_pixel(
                x,
                y,
                Rgba([
                    (fg[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (fg[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (fg[2].clamp(0.0, 1.0) * 255.0) as u8,
                    (a.clamp(0.0, 1.0) * 255.0) as u8,
                ]),
            );
        }
    }
    Ok(out)
}

/// Pillow's `SHIFTFORDIV255` helper used by `ImagingAlphaComposite`.
fn shift_for_div255(value: u32) -> u32 {
    ((value >> 8) + value) >> 8
}

/// Composite an RGBA image over a solid RGBA background, matching Pillow's
/// `Image.alpha_composite(background, img)` bit-for-bit (integer fixed-point
/// math with 7 precision bits).
pub fn apply_background_color(img: &RgbaImage, color: [u8; 4]) -> RgbaImage {
    let (w, h) = (img.width(), img.height());
    let mut out = RgbaImage::new(w, h);
    let da = u32::from(color[3]);
    for y in 0..h {
        for x in 0..w {
            let src = img.get_pixel(x, y);
            let sa = u32::from(src[3]);
            if sa == 0 {
                out.put_pixel(x, y, Rgba(color));
                continue;
            }
            let blend = da * (255 - sa);
            let outa255 = sa * 255 + blend;
            if outa255 == 0 {
                out.put_pixel(x, y, Rgba([0, 0, 0, 0]));
                continue;
            }
            let coef1 = sa * 255 * 255 * 128 / outa255;
            let coef2 = 255 * 128 - coef1;
            let channel = |s: u8, d: u8| -> u8 {
                (shift_for_div255(u32::from(s) * coef1 + u32::from(d) * coef2 + (0x80 << 7)) >> 7)
                    as u8
            };
            let out_a = shift_for_div255(outa255 + 0x80) as u8;
            out.put_pixel(
                x,
                y,
                Rgba([
                    channel(src[0], color[0]),
                    channel(src[1], color[1]),
                    channel(src[2], color[2]),
                    out_a,
                ]),
            );
        }
    }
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
