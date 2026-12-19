use image::{GrayImage, Luma, Rgb, RgbImage};
use rembg_core::RembgError;
use rembg_core::matting::{estimate_alpha_cf, estimate_foreground_ml};

/// Binary square erosion matching `scipy.ndimage.binary_erosion` with an
/// `n x n` all-ones structuring element and the default origin.
fn erode_square(mask: &GrayImage, size: usize, border_value: bool) -> GrayImage {
    let (width, height) = mask.dimensions();
    let lo = -(size as isize / 2);
    let hi = size as isize - size as isize / 2 - 1;
    GrayImage::from_fn(width, height, |x, y| {
        let mut all = true;
        'outer: for oy in lo..=hi {
            for ox in lo..=hi {
                let sx = x as isize + ox;
                let sy = y as isize + oy;
                let value = if sx >= 0 && sy >= 0 && (sx as u32) < width && (sy as u32) < height {
                    mask.get_pixel(sx as u32, sy as u32)[0] != 0
                } else {
                    border_value
                };
                if !value {
                    all = false;
                    break 'outer;
                }
            }
        }
        Luma([if all { 255 } else { 0 }])
    })
}

/// Local equivalent of `bg.py`'s trimap construction (postprocess is a
/// separate workstream).
fn trimap_from_mask_manual(
    mask: &GrayImage,
    foreground_threshold: u8,
    background_threshold: u8,
    erode_size: usize,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    let is_fg = GrayImage::from_fn(width, height, |x, y| {
        Luma([u8::from(mask.get_pixel(x, y)[0] > foreground_threshold) * 255])
    });
    let is_bg = GrayImage::from_fn(width, height, |x, y| {
        Luma([u8::from(mask.get_pixel(x, y)[0] < background_threshold) * 255])
    });
    let fg = erode_square(&is_fg, erode_size, false);
    let bg = erode_square(&is_bg, erode_size, true);
    GrayImage::from_fn(width, height, |x, y| {
        if fg.get_pixel(x, y)[0] != 0 {
            Luma([255])
        } else if bg.get_pixel(x, y)[0] != 0 {
            Luma([0])
        } else {
            Luma([128])
        }
    })
}

#[test]
fn closed_form_matting_refines_half_mask_edge() {
    // Port of tests/test_alpha_matting.py: background 60, left 14 columns
    // foreground 215, mask covers the left half. With erode_size=6 the edge
    // columns 14..18 are unknown, so matting recovers the true edge at 13.5.
    let image = RgbImage::from_fn(32, 32, |x, _y| {
        let value = if x < 14 { 215 } else { 60 };
        Rgb([value, value, value])
    });
    let mask = GrayImage::from_fn(32, 32, |x, _y| Luma([if x < 16 { 255 } else { 0 }]));

    let trimap = trimap_from_mask_manual(&mask, 240, 10, 6);
    assert_eq!(trimap.get_pixel(13, 16)[0], 255);
    assert_eq!(trimap.get_pixel(14, 16)[0], 128);
    assert_eq!(trimap.get_pixel(15, 16)[0], 128);
    assert_eq!(trimap.get_pixel(5, 16)[0], 255);
    assert_eq!(trimap.get_pixel(25, 16)[0], 0);

    let alpha = estimate_alpha_cf(&image, &trimap).unwrap();
    assert_eq!(alpha.len(), 32 * 32);

    let alpha_13 = alpha[16 * 32 + 13];
    let alpha_15 = alpha[16 * 32 + 15];
    assert!(
        alpha_13 > 200.0 / 255.0,
        "alpha at row 16, col 13 = {alpha_13}"
    );
    assert!(
        alpha_15 < 50.0 / 255.0,
        "alpha at row 16, col 15 = {alpha_15}"
    );
}

#[test]
fn trivial_all_known_trimap_returns_exact_zero_or_one() {
    let image = RgbImage::from_fn(4, 2, |x, y| {
        Rgb([
            ((x * 50 + y * 20) % 256) as u8,
            ((x * 30 + 100) % 256) as u8,
            ((y * 80 + 10) % 256) as u8,
        ])
    });
    // Includes the exact threshold values 230 (fg) and 25 (bg).
    let trimap = GrayImage::from_fn(4, 2, |x, _y| {
        Luma([match x {
            0 => 255,
            1 => 230,
            2 => 25,
            _ => 0,
        }])
    });
    let alpha = estimate_alpha_cf(&image, &trimap).unwrap();
    for y in 0..2 {
        for x in 0..4 {
            let expected = if x < 2 { 1.0 } else { 0.0 };
            assert_eq!(alpha[y * 4 + x], expected, "pixel ({x}, {y})");
        }
    }
}

#[test]
fn closed_form_matting_rejects_mismatched_dimensions() {
    let image = RgbImage::new(4, 4);
    let trimap = GrayImage::new(3, 4);
    let result = estimate_alpha_cf(&image, &trimap);
    assert!(matches!(result, Err(RembgError::Matting(_))));
}

#[test]
fn one_by_one_images_are_handled() {
    let image = RgbImage::from_fn(1, 1, |_, _| Rgb([200, 90, 60]));

    // A 1x1 trimap can never contain both certain foreground and certain
    // background, so pymatting rejects it and rembg falls back to a cutout.
    for value in [255u8, 0, 128] {
        let mut trimap = GrayImage::new(1, 1);
        trimap.put_pixel(0, 0, Luma([value]));
        assert!(matches!(
            estimate_alpha_cf(&image, &trimap),
            Err(RembgError::Matting(_))
        ));
    }

    let foreground = estimate_foreground_ml(&image, &[1.0]);
    assert_eq!(foreground.len(), 1);
    assert!((foreground[0][0] * 255.0 - 200.0).abs() < 1.0);
    assert!((foreground[0][1] * 255.0 - 90.0).abs() < 1.0);
    assert!((foreground[0][2] * 255.0 - 60.0).abs() < 1.0);

    let half = estimate_foreground_ml(&image, &[0.5]);
    assert_eq!(half.len(), 1);
    assert!(
        half[0]
            .iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
    );

    assert_eq!(estimate_foreground_ml(&image, &[]), vec![[0.0; 3]]);
}

#[test]
fn empty_images_return_empty_results() {
    let image = RgbImage::new(0, 0);
    let trimap = GrayImage::new(0, 0);
    assert!(estimate_alpha_cf(&image, &trimap).unwrap().is_empty());
    assert!(estimate_foreground_ml(&image, &[]).is_empty());
}

#[test]
fn all_unknown_trimap_is_rejected_like_pymatting() {
    let image = RgbImage::from_fn(16, 16, |x, y| Rgb([(x * 16) as u8, (y * 16) as u8, 128]));
    let trimap = GrayImage::from_pixel(16, 16, Luma([128]));
    assert!(matches!(
        estimate_alpha_cf(&image, &trimap),
        Err(RembgError::Matting(_))
    ));
}

#[test]
fn oversized_unknown_region_is_rejected_with_clear_error() {
    // 1000x1000 with almost every pixel unknown exceeds the sparse solver
    // budget and must fail before building the sparse system instead of
    // attempting a multi-gigabyte allocation.
    let image = RgbImage::from_pixel(1000, 1000, Rgb([120, 130, 140]));
    let trimap = GrayImage::from_fn(1000, 1000, |x, y| {
        Luma([match (x, y) {
            (0, 0) => 255,
            (999, 999) => 0,
            _ => 128,
        }])
    });
    let err = estimate_alpha_cf(&image, &trimap).unwrap_err();
    assert!(matches!(err, RembgError::Matting(_)), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("too large"), "{message}");
    assert!(message.contains("unknown pixels"), "{message}");
}

#[test]
fn foreground_ml_handles_alpha_length_mismatch() {
    let image = RgbImage::from_fn(4, 3, |x, y| Rgb([(x * 20) as u8, (y * 20) as u8, 40]));
    let foreground = estimate_foreground_ml(&image, &[0.5, 0.5]);
    assert_eq!(foreground.len(), 12);
    assert!(foreground.iter().all(|&pixel| pixel == [0.0; 3]));
}

#[derive(Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }
}

const FG_COLOR: [f64; 3] = [200.0, 90.0, 60.0];
const BG_COLOR: [f64; 3] = [0.0, 220.0, 40.0];

/// Deterministic counterpart of tests/test_decontaminate.py's
/// `make_fringed_image`: an opaque ellipse body plus 40 sub-pixel strands
/// composited over a saturated background.
fn make_fringed_image() -> (RgbImage, GrayImage, Vec<bool>) {
    let size = 256_usize;
    let mut alpha = vec![0.0_f64; size * size];

    let half = size as f64 / 2.0;
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f64 - half) / (size as f64 * 0.3);
            let ny = (y as f64 - size as f64 * 0.78) / (size as f64 * 0.25);
            if nx * nx + ny * ny <= 1.0 {
                alpha[y * size + x] = 1.0;
            }
        }
    }

    let mut rng = SplitMix64::new(0x5EED);
    for strand in 0..40 {
        let x0 = half + rng.normal() * (size as f64 * 0.11);
        let length = rng.uniform(size as f64 * 0.35, size as f64 * 0.6);
        let width = rng.uniform(0.7, 1.8);
        let samples = (length * 2.0) as usize;
        for sample in 0..samples {
            let t = if samples <= 1 {
                0.0
            } else {
                sample as f64 / (samples - 1) as f64
            };
            let y = size as f64 * 0.72 - t * length;
            let x = x0 + (t * 5.0 + strand as f64).sin() * 6.0;
            if !(0.0..size as f64).contains(&y) || !(0.0..size as f64).contains(&x) {
                continue;
            }
            let yi = y as usize;
            let xi = x as usize;
            let lo_y = yi.saturating_sub(3);
            let hi_y = (yi + 4).min(size);
            let lo_x = xi.saturating_sub(3);
            let hi_x = (xi + 4).min(size);
            for yy in lo_y..hi_y {
                for xx in lo_x..hi_x {
                    let dy = yy as f64 - y;
                    let dx = xx as f64 - x;
                    let d2 = dy * dy + dx * dx;
                    let contrib = (-d2 / (2.0 * width * width)).exp() * (1.0 - t * 0.5);
                    let index = yy * size + xx;
                    if contrib > alpha[index] {
                        alpha[index] = contrib;
                    }
                }
            }
        }
    }

    let mut image = RgbImage::new(size as u32, size as u32);
    let mut mask = GrayImage::new(size as u32, size as u32);
    let mut soft = vec![false; size * size];
    for y in 0..size {
        for x in 0..size {
            let index = y * size + x;
            let a = alpha[index].clamp(0.0, 1.0);
            mask.put_pixel(x as u32, y as u32, Luma([(a * 255.0) as u8]));
            let mut rgb = [0_u8; 3];
            for c in 0..3 {
                let value = a * FG_COLOR[c] + (1.0 - a) * BG_COLOR[c];
                rgb[c] = value.clamp(0.0, 255.0) as u8;
            }
            image.put_pixel(x as u32, y as u32, Rgb(rgb));
            soft[index] = a > 0.05 && a < 0.95;
        }
    }
    (image, mask, soft)
}

#[test]
fn foreground_ml_removes_background_color_fringing() {
    let (image, mask, soft) = make_fringed_image();
    let size = 256_usize;
    let alpha_in: Vec<f32> = mask
        .pixels()
        .map(|pixel| f32::from(pixel[0]) / 255.0)
        .collect();
    let foreground = estimate_foreground_ml(&image, &alpha_in);
    assert_eq!(foreground.len(), size * size);

    let mut naive_sum = 0.0_f64;
    let mut decontaminated_sum = 0.0_f64;
    let mut soft_count = 0_usize;
    let mut opaque_max_error = 0.0_f64;

    for y in 0..size {
        for x in 0..size {
            let index = y * size + x;
            let source = image.get_pixel(x as u32, y as u32);
            let mask_value = mask.get_pixel(x as u32, y as u32)[0];

            if soft[index] {
                soft_count += 1;
                let mut naive_sq = 0.0_f64;
                let mut decontaminated_sq = 0.0_f64;
                for c in 0..3 {
                    let naive = f64::from(source[c]);
                    let naive_diff = naive - FG_COLOR[c];
                    naive_sq += naive_diff * naive_diff;

                    let estimated = (foreground[index][c] * 255.0).clamp(0.0, 255.0) as u8;
                    let decontaminated_diff = f64::from(estimated) - FG_COLOR[c];
                    decontaminated_sq += decontaminated_diff * decontaminated_diff;
                }
                naive_sum += naive_sq.sqrt();
                decontaminated_sum += decontaminated_sq.sqrt();
            }

            if mask_value == 255 {
                for c in 0..3 {
                    let estimated = (foreground[index][c] * 255.0).clamp(0.0, 255.0) as u8;
                    let diff = (f64::from(estimated) - FG_COLOR[c]).abs();
                    if diff > opaque_max_error {
                        opaque_max_error = diff;
                    }
                }
            }
        }
    }

    assert!(
        soft_count > 100,
        "expected many soft pixels, got {soft_count}"
    );
    let naive_error = naive_sum / soft_count as f64;
    let decontaminated_error = decontaminated_sum / soft_count as f64;
    assert!(
        decontaminated_error < 10.0,
        "decontaminated error = {decontaminated_error}, naive = {naive_error}"
    );
    assert!(
        decontaminated_error < naive_error / 10.0,
        "decontaminated error = {decontaminated_error}, naive = {naive_error}"
    );
    assert!(
        opaque_max_error <= 2.0,
        "opaque max error = {opaque_max_error}"
    );
}
