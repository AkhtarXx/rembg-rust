//! Tests for morphological operations, trimaps and mask post-processing.

use image::{GrayImage, Luma, Rgb, RgbImage};
use rembg_core::postprocess::{
    ErodeStructure, binary_erosion, post_process_mask, trimap_from_mask,
};

fn gray(width: u32, height: u32, pixels: &[u8]) -> GrayImage {
    GrayImage::from_raw(width, height, pixels.to_vec())
        .unwrap_or_else(|| GrayImage::new(width, height))
}

fn gray_from_rows(rows: &[&[u8]]) -> GrayImage {
    let height = rows.len() as u32;
    let width = rows.first().map_or(0, |row| row.len()) as u32;
    let pixels: Vec<u8> = rows.iter().flat_map(|row| row.iter().copied()).collect();
    gray(width, height, &pixels)
}

fn assert_gray_eq(actual: &GrayImage, expected: &GrayImage) {
    assert_eq!(actual.dimensions(), expected.dimensions());
    assert_eq!(actual.as_raw(), expected.as_raw());
}

fn mask_with_soft_edge() -> GrayImage {
    let mut mask = GrayImage::new(64, 64);
    for y in 16..48 {
        for x in 16..48 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }
    for y in 12..16 {
        for x in 16..48 {
            mask.put_pixel(x, y, Luma([128]));
        }
    }
    mask
}

fn count_level(image: &GrayImage, level: u8) -> usize {
    image
        .as_raw()
        .iter()
        .filter(|&&value| value == level)
        .count()
}

#[test]
fn trimap_has_only_the_three_expected_levels() {
    let trimap = trimap_from_mask(&mask_with_soft_edge(), 240, 10, 10);
    assert!(
        trimap
            .as_raw()
            .iter()
            .all(|&value| matches!(value, 0 | 128 | 255))
    );
}

#[test]
fn trimap_marks_an_unknown_band_and_keeps_size() {
    let mask = mask_with_soft_edge();
    let trimap = trimap_from_mask(&mask, 240, 10, 10);
    assert_eq!(trimap.dimensions(), mask.dimensions());
    assert!(count_level(&trimap, 128) > 0);
}

#[test]
fn larger_erode_size_widens_the_unknown_band() {
    let mask = mask_with_soft_edge();
    let narrow = trimap_from_mask(&mask, 240, 10, 2);
    let wide = trimap_from_mask(&mask, 240, 10, 10);
    assert!(count_level(&wide, 128) > count_level(&narrow, 128));
}

#[test]
fn trimap_works_on_rgb_converted_mask_equivalent() {
    let mask = mask_with_soft_edge();
    let mut rgb = RgbImage::new(mask.width(), mask.height());
    for (x, y, pixel) in mask.enumerate_pixels() {
        rgb.put_pixel(x, y, Rgb([pixel[0]; 3]));
    }
    let converted = image::DynamicImage::ImageRgb8(rgb).to_luma8();

    let from_gray = trimap_from_mask(&mask, 240, 10, 10);
    let from_rgb = trimap_from_mask(&converted, 240, 10, 10);
    assert_gray_eq(&from_rgb, &from_gray);
    assert!(
        from_rgb
            .as_raw()
            .iter()
            .all(|&value| matches!(value, 0 | 128 | 255))
    );
}

#[test]
fn trimap_exact_matches_scipy_for_square_and_cross() {
    // Expected values generated with scipy 1.17.1:
    //   is_fg = mask > 240; is_bg = mask < 10
    //   structure = np.ones((erode_size, erode_size)) if erode_size > 0 else None
    //   is_fg = binary_erosion(is_fg, structure=structure)
    //   is_bg = binary_erosion(is_bg, structure=structure, border_value=1)
    //   trimap = full(128); trimap[is_fg] = 255; trimap[is_bg] = 0
    let mut mask = GrayImage::new(10, 10);
    for y in 2..8 {
        for x in 2..8 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }
    for x in 2..8 {
        mask.put_pixel(x, 1, Luma([128]));
        mask.put_pixel(x, 8, Luma([30]));
    }

    let expected_square3 = gray_from_rows(&[
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
    ]);
    assert_gray_eq(&trimap_from_mask(&mask, 240, 10, 3), &expected_square3);

    let expected_cross = gray_from_rows(&[
        &[0, 0, 128, 128, 128, 128, 128, 128, 0, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 255, 255, 255, 255, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 128, 128, 128, 128, 128, 128, 128, 128, 0],
        &[0, 0, 128, 128, 128, 128, 128, 128, 0, 0],
    ]);
    let cross_zero = trimap_from_mask(&mask, 240, 10, 0);
    assert_gray_eq(&cross_zero, &expected_cross);
    // Negative erode sizes also select the default cross structure.
    assert_gray_eq(&trimap_from_mask(&mask, 240, 10, -3), &expected_cross);
}

#[test]
fn trimap_erode_size_one_is_a_noop_square() {
    let mask = gray_from_rows(&[&[0, 9, 10, 127, 128, 240, 241, 255]]);
    // Square(1) only checks the pixel itself, so no erosion occurs. Strict
    // comparisons: 240 is not > 240 and 10 is not < 10, so both are unknown.
    let expected = gray_from_rows(&[&[0, 0, 128, 128, 128, 128, 255, 255]]);
    assert_gray_eq(&trimap_from_mask(&mask, 240, 10, 1), &expected);
}

#[test]
fn trimap_background_wins_when_thresholds_overlap() {
    // The Python reference writes foreground first and background second, so
    // background overwrites pixels that satisfy both eroded masks.
    let mask = gray_from_rows(&[&[128, 255, 0, 128]]);
    let expected = gray_from_rows(&[&[0, 255, 0, 0]]);
    assert_gray_eq(&trimap_from_mask(&mask, 100, 200, 1), &expected);
}

#[test]
fn trimap_thresholds_can_make_all_known() {
    let white = gray(4, 4, &[255; 16]);
    let trimap = trimap_from_mask(&white, 240, 10, 1);
    assert!(trimap.as_raw().iter().all(|&value| value == 255));

    let black = gray(4, 4, &[0; 16]);
    let trimap = trimap_from_mask(&black, 240, 10, 1);
    assert!(trimap.as_raw().iter().all(|&value| value == 0));

    // With border_value=true the all-background mask also erodes to all
    // background under the default cross structure.
    let trimap = trimap_from_mask(&black, 240, 10, 0);
    assert!(trimap.as_raw().iter().all(|&value| value == 0));
}

#[test]
fn trimap_edge_cases_one_by_one_and_zero_size() {
    let white = gray(1, 1, &[255]);
    // Cross erosion with border_value=false erodes the single pixel.
    assert_gray_eq(&trimap_from_mask(&white, 240, 10, 0), &gray(1, 1, &[128]));
    // Square(1) is a no-op, so the pixel stays definite foreground.
    assert_gray_eq(&trimap_from_mask(&white, 240, 10, 1), &gray(1, 1, &[255]));

    let black = gray(1, 1, &[0]);
    // Background erosion uses border_value=true and keeps the pixel.
    assert_gray_eq(&trimap_from_mask(&black, 240, 10, 0), &gray(1, 1, &[0]));

    for (width, height) in [(0, 0), (0, 4), (4, 0)] {
        let empty = GrayImage::new(width, height);
        let trimap = trimap_from_mask(&empty, 240, 10, 10);
        assert_eq!(trimap.dimensions(), (width, height));
        assert!(trimap.as_raw().is_empty());

        let eroded = binary_erosion(&empty, ErodeStructure::Cross, false);
        assert_eq!(eroded.dimensions(), (width, height));
        assert!(eroded.as_raw().is_empty());

        let processed = post_process_mask(&empty);
        assert_eq!(processed.dimensions(), (width, height));
        assert!(processed.as_raw().is_empty());
    }
}

#[test]
fn binary_erosion_cross_vs_square_matches_scipy() {
    let mut pixels = vec![0u8; 25];
    for y in 1..4 {
        for x in 1..4 {
            pixels[y * 5 + x] = 255;
        }
    }
    let mask = gray(5, 5, &pixels);

    let cross_expected = gray_from_rows(&[
        &[0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0],
        &[0, 0, 255, 0, 0],
        &[0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0],
    ]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Cross, false),
        &cross_expected,
    );

    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(1), false),
        &mask,
    );

    // Even-sized structures place their origin at n // 2, so Square(2) spans
    // offsets -1..=0 and shifts the eroded block down/right.
    let square2_expected = gray_from_rows(&[
        &[0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0],
        &[0, 0, 255, 255, 0],
        &[0, 0, 255, 255, 0],
        &[0, 0, 0, 0, 0],
    ]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(2), false),
        &square2_expected,
    );

    let square3_expected = cross_expected;
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(3), false),
        &square3_expected,
    );

    let square4_expected = gray(5, 5, &[0; 25]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(4), false),
        &square4_expected,
    );
}

#[test]
fn binary_erosion_border_value_matches_scipy() {
    let mask = gray_from_rows(&[
        &[255, 255, 0, 0],
        &[255, 255, 0, 0],
        &[0, 0, 0, 0],
        &[0, 0, 0, 0],
    ]);

    let zeros = gray(4, 4, &[0; 16]);
    assert_gray_eq(&binary_erosion(&mask, ErodeStructure::Cross, false), &zeros);

    let cross_border_true =
        gray_from_rows(&[&[255, 0, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 0]]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Cross, true),
        &cross_border_true,
    );

    let square2_border_false =
        gray_from_rows(&[&[0, 0, 0, 0], &[0, 255, 0, 0], &[0, 0, 0, 0], &[0, 0, 0, 0]]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(2), false),
        &square2_border_false,
    );

    // With border_value=true the out-of-bounds half of the 2x2 footprint is
    // foreground, so the border-touching 2x2 block survives unchanged.
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(2), true),
        &mask,
    );
}

#[test]
fn binary_erosion_treats_any_nonzero_pixel_as_foreground() {
    let mask = gray_from_rows(&[&[1, 2, 3], &[4, 5, 6], &[7, 8, 9]]);
    let cross_expected = gray_from_rows(&[&[0, 0, 0], &[0, 255, 0], &[0, 0, 0]]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Cross, false),
        &cross_expected,
    );

    let all_foreground = gray(3, 3, &[255; 9]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Square(1), true),
        &all_foreground,
    );
}

#[test]
fn post_process_mask_matches_scipy_on_handcrafted_mask() {
    // 12x12 mask with a block, an edge-touching block (to exercise reflect
    // boundaries) and an isolated speck. Expected values generated with
    // scipy 1.17.1:
    //   kernel = np.array([[0,1,0],[1,1,1],[0,1,0]], dtype=np.uint8)
    //   opened = grey_opening(mask, footprint=kernel)
    //   blurred = gaussian_filter(opened.astype(np.float64), sigma=2)
    //   result = np.where(blurred < 127, 0, 255).astype(np.uint8)
    let mut mask = GrayImage::new(12, 12);
    for y in 2..9 {
        for x in 2..7 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }
    mask.put_pixel(10, 10, Luma([255]));
    for y in 0..3 {
        for x in 9..12 {
            mask.put_pixel(x, y, Luma([255]));
        }
    }

    let expected = gray_from_rows(&[
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 0],
        &[0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0],
        &[0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]);

    let processed = post_process_mask(&mask);
    assert_gray_eq(&processed, &expected);
    assert!(
        processed
            .as_raw()
            .iter()
            .all(|&value| value == 0 || value == 255)
    );
    assert_eq!(processed.get_pixel(10, 10)[0], 0);
}

#[test]
fn post_process_mask_removes_isolated_specks_and_handles_edges() {
    let mut speck = GrayImage::new(9, 9);
    speck.put_pixel(4, 4, Luma([255]));
    let processed = post_process_mask(&speck);
    assert!(processed.as_raw().iter().all(|&value| value == 0));

    let white = gray(5, 5, &[255; 25]);
    let processed = post_process_mask(&white);
    assert!(processed.as_raw().iter().all(|&value| value == 255));

    let black = gray(5, 5, &[0; 25]);
    let processed = post_process_mask(&black);
    assert!(processed.as_raw().iter().all(|&value| value == 0));

    assert_gray_eq(&post_process_mask(&gray(1, 1, &[255])), &gray(1, 1, &[255]));
    assert_gray_eq(&post_process_mask(&gray(1, 1, &[0])), &gray(1, 1, &[0]));
}

/// Straightforward per-pixel reference matching the original implementation.
fn binary_erosion_reference(
    mask: &GrayImage,
    structure: ErodeStructure,
    border_value: bool,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    let offsets: Vec<(isize, isize)> = match structure {
        ErodeStructure::Cross => vec![(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)],
        ErodeStructure::Square(size) => {
            let origin = (size / 2) as isize;
            let mut offsets = Vec::with_capacity(size * size);
            for sy in 0..size {
                for sx in 0..size {
                    offsets.push((sy as isize - origin, sx as isize - origin));
                }
            }
            offsets
        }
    };
    let width_i = width as isize;
    let height_i = height as isize;
    GrayImage::from_fn(width, height, |x, y| {
        let mut keep = true;
        for &(dy, dx) in &offsets {
            let ny = y as isize + dy;
            let nx = x as isize + dx;
            let foreground = if ny >= 0 && ny < height_i && nx >= 0 && nx < width_i {
                mask.get_pixel(nx as u32, ny as u32)[0] != 0
            } else {
                border_value
            };
            if !foreground {
                keep = false;
                break;
            }
        }
        Luma([if keep { 255 } else { 0 }])
    })
}

fn trimap_from_mask_reference(
    mask: &GrayImage,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_size: i32,
) -> GrayImage {
    let (width, height) = mask.dimensions();
    if width == 0 || height == 0 {
        return GrayImage::new(width, height);
    }
    let foreground_mask = GrayImage::from_fn(width, height, |x, y| {
        Luma([u8::from(i32::from(mask.get_pixel(x, y)[0]) > foreground_threshold) * 255])
    });
    let background_mask = GrayImage::from_fn(width, height, |x, y| {
        Luma([u8::from(i32::from(mask.get_pixel(x, y)[0]) < background_threshold) * 255])
    });
    let structure = if erode_size > 0 {
        ErodeStructure::Square(erode_size as usize)
    } else {
        ErodeStructure::Cross
    };
    let fg = binary_erosion_reference(&foreground_mask, structure, false);
    let bg = binary_erosion_reference(&background_mask, structure, true);
    GrayImage::from_fn(width, height, |x, y| {
        let fg_value = fg.get_pixel(x, y)[0];
        let bg_value = bg.get_pixel(x, y)[0];
        if bg_value != 0 {
            Luma([0])
        } else if fg_value != 0 {
            Luma([255])
        } else {
            Luma([128])
        }
    })
}

struct TestRng {
    state: u64,
}

impl TestRng {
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

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
}

#[test]
fn binary_erosion_matches_reference_for_random_masks_and_structures() {
    let mut rng = TestRng::new(0xE20510);
    let dimensions = [
        (0, 0),
        (0, 4),
        (4, 0),
        (1, 1),
        (1, 9),
        (9, 1),
        (3, 5),
        (5, 7),
        (8, 6),
    ];
    let structures = [
        ErodeStructure::Cross,
        ErodeStructure::Square(0),
        ErodeStructure::Square(1),
        ErodeStructure::Square(2),
        ErodeStructure::Square(3),
        ErodeStructure::Square(4),
        ErodeStructure::Square(5),
        ErodeStructure::Square(7),
        ErodeStructure::Square(8),
        ErodeStructure::Square(12),
    ];
    for &(width, height) in &dimensions {
        let mut pixels = Vec::with_capacity(width as usize * height as usize);
        for _ in 0..width as usize * height as usize {
            // Mix sparse and dense binary patterns with arbitrary nonzero values.
            let value = rng.next_u8();
            pixels.push(if value & 1 != 0 { value.max(1) } else { 0 });
        }
        let mask = gray(width, height, &pixels);
        for structure in structures {
            for border_value in [false, true] {
                let actual = binary_erosion(&mask, structure, border_value);
                let expected = binary_erosion_reference(&mask, structure, border_value);
                assert_gray_eq(&actual, &expected);
            }
        }
    }
}

#[test]
fn binary_erosion_huge_square_is_safe_and_matches_semantics() {
    let mut rng = TestRng::new(0xB16B00B5);
    let width = 9u32;
    let height = 7u32;
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for _ in 0..width * height {
        pixels.push(if rng.next_u8() & 1 != 0 { 255 } else { 0 });
    }
    let mask = gray(width, height, &pixels);

    // A footprint larger than the image always reaches out of bounds.
    let eroded_false = binary_erosion(&mask, ErodeStructure::Square(usize::MAX), false);
    assert!(eroded_false.as_raw().iter().all(|&value| value == 0));

    // With border_value=true the out-of-bounds area is foreground, so the
    // result is the AND of the whole image.
    let eroded_true = binary_erosion(&mask, ErodeStructure::Square(usize::MAX), true);
    let expected = if pixels.iter().all(|&value| value != 0) {
        255
    } else {
        0
    };
    assert!(eroded_true.as_raw().iter().all(|&value| value == expected));

    // A huge size must not allocate size*size offsets or panic.
    let white = gray(4, 4, &[255; 16]);
    let huge = binary_erosion(&white, ErodeStructure::Square(usize::MAX), true);
    assert!(huge.as_raw().iter().all(|&value| value == 255));
    let huge_black = binary_erosion(
        &gray(4, 4, &[0; 16]),
        ErodeStructure::Square(usize::MAX),
        true,
    );
    assert!(huge_black.as_raw().iter().all(|&value| value == 0));
}

#[test]
fn trimap_matches_reference_for_random_masks_and_erode_sizes() {
    let mut rng = TestRng::new(0x712A9);
    let dimensions = [(0, 0), (1, 1), (3, 5), (6, 4), (10, 10)];
    let erode_sizes = [-5, 0, 1, 2, 3, 4, 5, 9];
    let thresholds = [(240, 10), (100, 200), (-1, 256), (255, 0), (128, 128)];
    for &(width, height) in &dimensions {
        let mut pixels = Vec::with_capacity(width as usize * height as usize);
        for _ in 0..width as usize * height as usize {
            pixels.push(rng.next_u8());
        }
        let mask = gray(width, height, &pixels);
        for &(foreground_threshold, background_threshold) in &thresholds {
            for erode_size in erode_sizes {
                let actual = trimap_from_mask(
                    &mask,
                    foreground_threshold,
                    background_threshold,
                    erode_size,
                );
                let expected = trimap_from_mask_reference(
                    &mask,
                    foreground_threshold,
                    background_threshold,
                    erode_size,
                );
                assert_gray_eq(&actual, &expected);
            }
        }
    }
}

#[test]
fn large_erode_size_on_64x64_is_fast() {
    use std::time::{Duration, Instant};

    let mut mask = GrayImage::new(64, 64);
    for y in 0..64 {
        for x in 0..64 {
            mask.put_pixel(x, y, Luma([if x < 32 { 255 } else { 0 }]));
        }
    }
    let started = Instant::now();
    let eroded = binary_erosion(&mask, ErodeStructure::Square(255), false);
    let trimap = trimap_from_mask(&mask, 240, 10, 255);
    let elapsed = started.elapsed();
    assert!(eroded.as_raw().iter().all(|&value| value == 0));
    assert!(trimap.as_raw().iter().all(|&value| value == 128));
    assert!(
        elapsed < Duration::from_secs(2),
        "large erosion took {elapsed:?}"
    );
}

const CROSS_OFFSETS: [(isize, isize); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];

fn reflect_index_ref(index: isize, len: usize) -> usize {
    let len_i = len as isize;
    let period = 2 * len_i;
    let mut reflected = index.rem_euclid(period);
    if reflected >= len_i {
        reflected = period - 1 - reflected;
    }
    reflected as usize
}

fn reference_grey_morph(
    source: &[u8],
    width: usize,
    height: usize,
    offsets: &[(isize, isize)],
    erode: bool,
) -> Vec<u8> {
    let mut output = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = if erode { u8::MAX } else { 0 };
            for &(dy, dx) in offsets {
                let ny = reflect_index_ref(y as isize + dy, height);
                let nx = reflect_index_ref(x as isize + dx, width);
                let sample = source[ny * width + nx];
                value = if erode {
                    value.min(sample)
                } else {
                    value.max(sample)
                };
            }
            output[y * width + x] = value;
        }
    }
    output
}

fn reference_gaussian_blur(source: &[u8], width: usize, height: usize) -> Vec<f64> {
    let sigma_squared = 2.0_f64 * 2.0;
    let mut kernel = Vec::with_capacity(17);
    for offset in -8isize..=8 {
        let x = offset as f64;
        kernel.push((-0.5 / sigma_squared * x * x).exp());
    }
    let sum: f64 = kernel.iter().sum();
    for weight in &mut kernel {
        *weight /= sum;
    }
    let radius = 8usize;
    let mut vertical = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (k, &weight) in kernel.iter().enumerate() {
                let sy = reflect_index_ref(y as isize + k as isize - radius as isize, height);
                acc += weight * f64::from(source[sy * width + x]);
            }
            vertical[y * width + x] = acc;
        }
    }
    let mut horizontal = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (k, &weight) in kernel.iter().enumerate() {
                let sx = reflect_index_ref(x as isize + k as isize - radius as isize, width);
                acc += weight * vertical[y * width + sx];
            }
            horizontal[y * width + x] = acc;
        }
    }
    horizontal
}

fn reference_post_process_mask(mask: &GrayImage) -> GrayImage {
    let (width, height) = mask.dimensions();
    let width = width as usize;
    let height = height as usize;
    let eroded = reference_grey_morph(mask.as_raw(), width, height, &CROSS_OFFSETS, true);
    let opened = reference_grey_morph(&eroded, width, height, &CROSS_OFFSETS, false);
    let blurred = reference_gaussian_blur(&opened, width, height);
    let output: Vec<u8> = blurred
        .into_iter()
        .map(|value| if value < 127.0 { 0 } else { 255 })
        .collect();
    GrayImage::from_raw(width as u32, height as u32, output)
        .unwrap_or_else(|| GrayImage::new(width as u32, height as u32))
}

#[test]
fn post_process_mask_parallel_path_matches_sequential_reference_512x512() {
    let (width, height) = (512u32, 512u32);
    let mut rng = TestRng::new(0x512C0DE);
    let pixels: Vec<u8> = (0..width as usize * height as usize)
        .map(|_| {
            let value = rng.next_u8();
            // Mix soft values, binary values and background so opening,
            // blur and threshold all see interesting boundaries.
            match value % 4 {
                0 => 0,
                1 => 255,
                other => value.wrapping_mul(other as u8 + 17),
            }
        })
        .collect();
    let mask = gray(width, height, &pixels);
    let actual = post_process_mask(&mask);
    let expected = reference_post_process_mask(&mask);
    assert_gray_eq(&actual, &expected);
    assert!(
        actual
            .as_raw()
            .iter()
            .all(|&value| value == 0 || value == 255)
    );
}
