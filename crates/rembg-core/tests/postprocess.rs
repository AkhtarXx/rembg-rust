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
    assert_gray_eq(
        &trimap_from_mask(&white, 240, 10, 0),
        &gray(1, 1, &[128]),
    );
    // Square(1) is a no-op, so the pixel stays definite foreground.
    assert_gray_eq(
        &trimap_from_mask(&white, 240, 10, 1),
        &gray(1, 1, &[255]),
    );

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
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Cross, false),
        &zeros,
    );

    let cross_border_true = gray_from_rows(&[
        &[255, 0, 0, 0],
        &[0, 0, 0, 0],
        &[0, 0, 0, 0],
        &[0, 0, 0, 0],
    ]);
    assert_gray_eq(
        &binary_erosion(&mask, ErodeStructure::Cross, true),
        &cross_border_true,
    );

    let square2_border_false = gray_from_rows(&[
        &[0, 0, 0, 0],
        &[0, 255, 0, 0],
        &[0, 0, 0, 0],
        &[0, 0, 0, 0],
    ]);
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
