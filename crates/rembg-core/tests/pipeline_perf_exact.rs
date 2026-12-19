//! Differential tests proving the optimized cutout/compositing paths are
//! bit-exact with the original per-pixel formulas.

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, RgbImage, Rgba, RgbaImage};
use rembg_core::cutout::{
    alpha_matting_cutout, apply_background_color, decontaminate_cutout, naive_cutout,
    putalpha_cutout,
};
use rembg_core::matting::{estimate_alpha_cf, estimate_foreground_ml, trimap_from_mask};
use rembg_core::remove::remove_image;
use rembg_core::session::{Mask, PredictOptions, RemoveOptions, Session};

const SAMPLES: [u16; 6] = [0, 255, 256, 32768, 40000, 65535];

struct FixedMaskSession {
    mask: Mask,
}

impl Session for FixedMaskSession {
    fn model_name(&self) -> &str {
        "fixed"
    }

    fn predict(
        &self,
        _image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        Ok(vec![self.mask.clone()])
    }
}

struct MultiMaskSession {
    masks: Vec<Mask>,
}

impl Session for MultiMaskSession {
    fn model_name(&self) -> &str {
        "multi-mask"
    }

    fn predict(
        &self,
        _image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        Ok(self.masks.clone())
    }
}

struct NoMaskSession;

impl Session for NoMaskSession {
    fn model_name(&self) -> &str {
        "no-mask"
    }

    fn predict(
        &self,
        _image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        Ok(Vec::new())
    }
}

fn ref_mask_value(mask: &Mask, x: u32, y: u32) -> u8 {
    if mask.width() == 0 || mask.height() == 0 {
        return 0;
    }
    mask.get_pixel(x.min(mask.width() - 1), y.min(mask.height() - 1))[0]
}

fn ref_naive_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let src = rembg_core::image_ops::to_rgba8(img);
    let (w, h) = (src.width(), src.height());
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = src.get_pixel(x, y);
            let m = u32::from(ref_mask_value(mask, x, y));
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

fn ref_putalpha_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let mut out = rembg_core::image_ops::to_rgba8(img);
    let (w, h) = (out.width(), out.height());
    for y in 0..h {
        for x in 0..w {
            out.get_pixel_mut(x, y)[3] = ref_mask_value(mask, x, y);
        }
    }
    out
}

fn ref_shift_for_div255(value: u32) -> u32 {
    ((value >> 8) + value) >> 8
}

fn ref_apply_background_color(img: &RgbaImage, color: [u8; 4]) -> RgbaImage {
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
                (ref_shift_for_div255(u32::from(s) * coef1 + u32::from(d) * coef2 + (0x80 << 7))
                    >> 7) as u8
            };
            let out_a = ref_shift_for_div255(outa255 + 0x80) as u8;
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

fn ref_decontaminate_cutout(img: &DynamicImage, mask: &Mask) -> RgbaImage {
    let rgb = rembg_core::image_ops::to_rgb8(img);
    let (w, h) = (rgb.width(), rgb.height());
    let mut alpha = vec![0.0f32; (w as usize) * (h as usize)];
    for y in 0..h {
        for x in 0..w {
            let m = ref_mask_value(mask, x, y);
            alpha[(y as usize) * (w as usize) + (x as usize)] = f32::from(m) / 255.0;
        }
    }
    let foreground = estimate_foreground_ml(&rgb, &alpha);
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y as usize) * (w as usize) + (x as usize);
            let fg = foreground[i];
            let a = ref_mask_value(mask, x, y);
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

fn ref_alpha_matting_cutout(
    img: &DynamicImage,
    mask: &Mask,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_structure_size: i32,
) -> RgbaImage {
    let rgb = rembg_core::image_ops::to_rgb8(img);
    let (w, h) = (rgb.width(), rgb.height());
    let mask = if mask.width() == w && mask.height() == h {
        mask.clone()
    } else {
        rembg_core::image_ops::resize_mask_lanczos(mask, w, h)
    };
    let trimap = trimap_from_mask(
        &mask,
        foreground_threshold,
        background_threshold,
        erode_structure_size,
    );
    let alpha = estimate_alpha_cf(&rgb, &trimap).expect("alpha solver");
    let foreground = estimate_foreground_ml(&rgb, &alpha);
    let mut out = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let i = (y as usize) * (w as usize) + (x as usize);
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
    out
}

fn gray16_samples() -> DynamicImage {
    let buffer: ImageBuffer<Luma<u16>, Vec<u16>> =
        ImageBuffer::from_fn(6, 1, |x, _| Luma([SAMPLES[x as usize]]));
    DynamicImage::ImageLuma16(buffer)
}

#[test]
fn naive_cutout_bit_exact_for_all_mask_values_and_variants() {
    let rgb = RgbImage::from_fn(256, 256, |x, _| {
        let c = x as u8;
        Rgb([c, 255 - c, c.wrapping_mul(73)])
    });
    let mask = GrayImage::from_fn(256, 256, |_x, y| Luma([y as u8]));
    let rgb_image = DynamicImage::ImageRgb8(rgb.clone());
    let got = naive_cutout(&rgb_image, &mask);
    assert_eq!(got, ref_naive_cutout(&rgb_image, &mask));
    for (y, row) in got.as_raw().as_chunks::<1024>().0.iter().enumerate() {
        assert!(
            row.as_chunks::<4>()
                .0
                .iter()
                .all(|pixel| pixel[3] == y as u8),
            "alpha row {y}"
        );
    }

    // Exhaustive over every mask value and every channel value, including
    // alpha scaling for RGBA input.
    let rgba = RgbaImage::from_fn(256, 256, |x, y| {
        let c = x as u8;
        Rgba([c, 255 - c, c.wrapping_mul(73), c.wrapping_add(y as u8)])
    });
    let mask_rgba = GrayImage::from_fn(256, 256, |_x, y| Luma([255 - y as u8]));
    let rgba_image = DynamicImage::ImageRgba8(rgba);
    assert_eq!(
        naive_cutout(&rgba_image, &mask_rgba),
        ref_naive_cutout(&rgba_image, &mask_rgba)
    );

    let small_rgb = DynamicImage::ImageRgb8(RgbImage::from_fn(3, 2, |x, y| {
        Rgb([(x * 80) as u8, (y * 90) as u8, 17])
    }));
    let small_rgba = DynamicImage::ImageRgba8(RgbaImage::from_fn(3, 2, |x, y| {
        Rgba([(x * 70) as u8, (y * 60) as u8, 33, (x * 90 + y * 40) as u8])
    }));
    let mismatched_mask = GrayImage::from_fn(2, 1, |x, _| Luma([if x == 0 { 20 } else { 210 }]));
    let empty_mask = GrayImage::new(0, 0);
    for image in [&small_rgb, &small_rgba] {
        for test_mask in [&mismatched_mask, &empty_mask] {
            assert_eq!(
                naive_cutout(image, test_mask),
                ref_naive_cutout(image, test_mask)
            );
        }
    }
    let empty_out = naive_cutout(&small_rgb, &empty_mask);
    assert!(empty_out.pixels().all(|pixel| pixel.0 == [0, 0, 0, 0]));

    let luma16 = gray16_samples();
    let mask16 = GrayImage::from_fn(6, 1, |x, _| Luma([(x * 51) as u8]));
    assert_eq!(
        naive_cutout(&luma16, &mask16),
        ref_naive_cutout(&luma16, &mask16)
    );
}

#[test]
fn putalpha_cutout_bit_exact_for_all_variants_and_masks() {
    let (width, height) = (16, 4);
    let mask = GrayImage::from_fn(width, height, |x, y| {
        Luma([((x * 13 + y * 29) % 256) as u8])
    });
    let mismatched_mask = GrayImage::from_fn(3, 2, |x, y| Luma([((x * 70 + y * 90) % 256) as u8]));
    let empty_mask = GrayImage::new(0, 0);

    let images = [
        DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
            Rgb([(x * 17) as u8, (y * 31) as u8, 200])
        })),
        DynamicImage::ImageRgba8(RgbaImage::from_fn(width, height, |x, y| {
            Rgba([(x * 11) as u8, (y * 23) as u8, 99, ((x + y) * 7) as u8])
        })),
        DynamicImage::ImageLuma8(GrayImage::from_fn(width, height, |x, y| {
            Luma([((x * 19 + y * 5) % 256) as u8])
        })),
        DynamicImage::ImageLumaA8(ImageBuffer::from_fn(width, height, |x, y| {
            LumaA([
                ((x * 7 + y * 13) % 256) as u8,
                ((x * 3 + y * 17) % 256) as u8,
            ])
        })),
        DynamicImage::ImageLuma16(ImageBuffer::from_fn(width, height, |x, y| {
            Luma([((x * 4000 + y * 7000) % 65536) as u16])
        })),
        DynamicImage::ImageRgb16(ImageBuffer::from_fn(width, height, |x, y| {
            Rgb([
                ((x * 3000) % 65536) as u16,
                ((y * 9000) % 65536) as u16,
                40000,
            ])
        })),
        DynamicImage::ImageRgba16(ImageBuffer::from_fn(width, height, |x, y| {
            Rgba([
                ((x * 3000) % 65536) as u16,
                12345,
                ((y * 9000) % 65536) as u16,
                50000,
            ])
        })),
    ];

    for image in &images {
        for test_mask in [&mask, &mismatched_mask, &empty_mask] {
            assert_eq!(
                putalpha_cutout(image, test_mask),
                ref_putalpha_cutout(image, test_mask)
            );
        }
    }

    let wide_mask = GrayImage::from_fn(256, 1, |x, _| Luma([x as u8]));
    let wide_image = DynamicImage::ImageRgb8(RgbImage::from_fn(256, 1, |x, _| {
        Rgb([x as u8, 255 - x as u8, 42])
    }));
    assert_eq!(
        putalpha_cutout(&wide_image, &wide_mask),
        ref_putalpha_cutout(&wide_image, &wide_mask)
    );
}

#[test]
fn apply_background_color_matches_reference_exhaustively() {
    let image = RgbaImage::from_fn(256, 256, |x, y| {
        let c = x as u8;
        Rgba([c, 255 - c, c.wrapping_mul(73), y as u8])
    });
    let colors = [
        [0, 0, 0, 0],
        [255, 255, 255, 128],
        [198, 74, 29, 194],
        [82, 37, 136, 3],
        [1, 2, 3, 4],
        [255, 0, 0, 255],
        [17, 200, 99, 1],
        [250, 240, 230, 250],
    ];
    for color in colors {
        assert_eq!(
            apply_background_color(&image, color),
            ref_apply_background_color(&image, color),
            "color={color:?}"
        );
    }
    let empty = RgbaImage::new(0, 0);
    assert_eq!(apply_background_color(&empty, [1, 2, 3, 4]), empty);
}

#[test]
fn remove_image_bgcolor_in_place_matches_reference_for_all_alphas() {
    let source = RgbaImage::from_fn(256, 1, |x, _| {
        let c = x as u8;
        Rgba([c, 255 - c, c.wrapping_mul(37), c])
    });
    let image = DynamicImage::ImageRgba8(source.clone());
    let session = FixedMaskSession {
        mask: GrayImage::from_pixel(256, 1, Luma([255])),
    };
    let colors = [
        [0, 0, 0, 0],
        [255, 255, 255, 128],
        [198, 74, 29, 194],
        [82, 37, 136, 3],
        [1, 2, 3, 4],
    ];
    for color in colors {
        let mut options = RemoveOptions::default();
        options.bgcolor = Some(color);
        let out = remove_image(&image, &session, &options).expect("remove_image");
        match out {
            DynamicImage::ImageRgba8(rgba) => {
                assert_eq!(
                    rgba,
                    ref_apply_background_color(&source, color),
                    "color={color:?}"
                );
            }
            _ => panic!("expected RGBA8 output"),
        }
    }
}

#[test]
fn remove_image_no_mask_fallback_is_bit_exact_for_sixteen_bit_and_bgcolor() {
    let input = gray16_samples();
    let out =
        remove_image(&input, &NoMaskSession, &RemoveOptions::default()).expect("remove_image");
    match out {
        DynamicImage::ImageLuma16(buffer) => {
            let values: Vec<u16> = buffer.pixels().map(|pixel| pixel[0]).collect();
            assert_eq!(values, SAMPLES.to_vec());
        }
        _ => panic!("expected original Luma16 image"),
    }

    let color = [198, 74, 29, 194];
    let mut options = RemoveOptions::default();
    options.bgcolor = Some(color);
    let out = remove_image(&input, &NoMaskSession, &options).expect("remove_image");
    let expected = ref_apply_background_color(&rembg_core::image_ops::to_rgba8(&input), color);
    match out {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(rgba, expected),
        _ => panic!("expected RGBA8 output with bgcolor"),
    }
}

#[test]
fn remove_image_multi_mask_concat_with_bgcolor_matches_reference() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 1, Rgb([200, 100, 50])));
    let mask1 = GrayImage::from_fn(2, 1, |x, _| Luma([if x == 0 { 255 } else { 128 }]));
    let mask2 = GrayImage::from_fn(2, 1, |x, _| Luma([if x == 0 { 64 } else { 0 }]));
    let session = MultiMaskSession {
        masks: vec![mask1.clone(), mask2.clone()],
    };
    let mut options = RemoveOptions::default();
    options.putalpha = true;
    options.bgcolor = Some([10, 20, 30, 128]);
    let out = remove_image(&image, &session, &options).expect("remove_image");

    let mut stacked = RgbaImage::new(2, 2);
    for (row, mask) in [&mask1, &mask2].into_iter().enumerate() {
        for x in 0..2 {
            stacked.put_pixel(x, row as u32, Rgba([200, 100, 50, mask.get_pixel(x, 0)[0]]));
        }
    }
    let expected = ref_apply_background_color(&stacked, [10, 20, 30, 128]);
    match out {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(rgba, expected),
        _ => panic!("expected RGBA8 output"),
    }
}

#[test]
fn decontaminate_cutout_matches_reference_formula() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(5, 3, |x, y| {
        Rgb([
            (x * 37 + y * 11) as u8,
            (x * 13 + y * 71) as u8,
            (x * 53 + y * 17) as u8,
        ])
    }));
    let mask = GrayImage::from_fn(5, 3, |x, y| {
        Luma([match (x + y) % 4 {
            0 => 0,
            1 => 64,
            2 => 128,
            _ => 255,
        }])
    });
    assert_eq!(
        decontaminate_cutout(&image, &mask).expect("decontaminate"),
        ref_decontaminate_cutout(&image, &mask)
    );

    let rgba_image = DynamicImage::ImageRgba8(RgbaImage::from_fn(5, 3, |x, y| {
        Rgba([
            (x * 37 + y * 11) as u8,
            (x * 13 + y * 71) as u8,
            (x * 53 + y * 17) as u8,
            90,
        ])
    }));
    assert_eq!(
        decontaminate_cutout(&rgba_image, &mask).expect("decontaminate"),
        ref_decontaminate_cutout(&rgba_image, &mask)
    );

    let small_mask = GrayImage::from_fn(2, 2, |x, y| Luma([((x * 80 + y * 60) % 256) as u8]));
    assert_eq!(
        decontaminate_cutout(&image, &small_mask).expect("decontaminate"),
        ref_decontaminate_cutout(&image, &small_mask)
    );
    let empty_mask = GrayImage::new(0, 0);
    assert_eq!(
        decontaminate_cutout(&image, &empty_mask).expect("decontaminate"),
        ref_decontaminate_cutout(&image, &empty_mask)
    );
}

fn ref_concat_v_multi(images: &[DynamicImage]) -> RgbaImage {
    if images.is_empty() {
        return RgbaImage::new(0, 0);
    }
    let width = images[0].width();
    let total_height: u32 = images.iter().map(DynamicImage::height).sum();
    let mut canvas = RgbaImage::from_pixel(width, total_height, Rgba([0, 0, 0, 0]));
    let mut top = 0u32;
    for image in images {
        let rgba = rembg_core::image_ops::to_rgba8(image);
        let copy_width = width.min(rgba.width());
        for y in 0..rgba.height() {
            for x in 0..copy_width {
                canvas.put_pixel(x, top + y, *rgba.get_pixel(x, y));
            }
        }
        top += image.height();
    }
    canvas
}

#[test]
fn concat_v_multi_matches_reference_for_all_variants_and_widths() {
    let wide = 5u32;
    let images = vec![
        DynamicImage::ImageRgba8(RgbaImage::from_fn(wide, 2, |x, y| {
            Rgba([(x * 40) as u8, (y * 90) as u8, 17, (x * 30 + y * 20) as u8])
        })),
        // Narrower image: right side of the canvas must stay transparent.
        DynamicImage::ImageRgb8(RgbImage::from_fn(3, 1, |x, y| {
            Rgb([(x * 70) as u8, (y * 60) as u8, 200])
        })),
        DynamicImage::ImageLuma8(GrayImage::from_fn(2, 2, |x, y| {
            Luma([((x * 19 + y * 5) % 256) as u8])
        })),
        DynamicImage::ImageLumaA8(ImageBuffer::from_fn(4, 1, |x, y| {
            LumaA([(x * 7 + y * 13) as u8, (x * 3 + y * 17) as u8])
        })),
        // Wider than the canvas: extra right columns are cropped like Pillow.
        DynamicImage::ImageLuma16(ImageBuffer::from_fn(7, 1, |x, y| {
            Luma([((x * 4000 + y * 7000) % 65536) as u16])
        })),
        DynamicImage::ImageLumaA16(ImageBuffer::from_fn(3, 1, |x, y| {
            LumaA([
                ((x * 5000 + y * 3000) % 65536) as u16,
                ((x * 9000 + y * 1000) % 65536) as u16,
            ])
        })),
        DynamicImage::ImageRgb16(ImageBuffer::from_fn(4, 2, |x, y| {
            Rgb([
                ((x * 3000) % 65536) as u16,
                ((y * 9000) % 65536) as u16,
                40000,
            ])
        })),
        DynamicImage::ImageRgba16(ImageBuffer::from_fn(6, 1, |x, y| {
            Rgba([
                ((x * 3000) % 65536) as u16,
                12345,
                ((y * 9000) % 65536) as u16,
                50000,
            ])
        })),
    ];
    let expected = ref_concat_v_multi(&images);
    let actual = rembg_core::image_ops::concat_v_multi(images.clone());
    match actual {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(rgba, expected),
        other => panic!("expected RGBA8 concat, got {other:?}"),
    }

    // Single image is returned unchanged.
    let single = images[0].clone();
    let actual = rembg_core::image_ops::concat_v_multi(vec![single.clone()]);
    assert_eq!(actual.to_rgba8(), single.to_rgba8());
    assert_eq!(actual.color(), single.color());

    // Empty input produces an empty RGBA image.
    let empty = rembg_core::image_ops::concat_v_multi(Vec::new());
    match empty {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(rgba.dimensions(), (0, 0)),
        other => panic!("expected empty RGBA8, got {other:?}"),
    }
}

#[test]
fn alpha_matting_cutout_matches_reference_formula() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(8, 6, |x, y| {
        let v = if x < 4 { 215 } else { 60 };
        Rgb([
            v,
            v.wrapping_add((y * 3) as u8),
            v.wrapping_sub((x * 2) as u8),
        ])
    }));
    let mask = GrayImage::from_fn(8, 6, |x, _| Luma([if x < 4 { 255 } else { 0 }]));
    let got = alpha_matting_cutout(&image, &mask, 240, 10, 2).expect("alpha matting");
    let expected = ref_alpha_matting_cutout(&image, &mask, 240, 10, 2);
    assert_eq!(got, expected);

    let mismatched_mask = GrayImage::from_fn(4, 3, |x, _| Luma([if x < 2 { 255 } else { 0 }]));
    let got = alpha_matting_cutout(&image, &mismatched_mask, 240, 10, 2).expect("alpha matting");
    let expected = ref_alpha_matting_cutout(&image, &mismatched_mask, 240, 10, 2);
    assert_eq!(got, expected);
}
