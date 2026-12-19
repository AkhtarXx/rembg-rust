#![allow(clippy::unwrap_used, clippy::expect_used)]

use image::{GrayImage, Luma, Rgb, RgbImage};
use rembg_core::matting::estimate_alpha_cf;
use sha2::{Digest, Sha256};

fn alpha_u8_sha256(alpha: &[f32]) -> String {
    let bytes: Vec<u8> = alpha
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    hex::encode(Sha256::digest(&bytes))
}

fn synthetic_16x16_case() -> (RgbImage, GrayImage) {
    let mut image = RgbImage::new(16, 16);
    let mut trimap = GrayImage::new(16, 16);
    for y in 0..16u32 {
        for x in 0..16u32 {
            let r = ((30 + x * 10 + y * 3) % 256) as u8;
            let g = ((200 + y * 5).wrapping_sub(x * 7) % 256) as u8;
            let b = ((60 + x * 5 + y * 9) % 256) as u8;
            image.put_pixel(x, y, Rgb([r, g, b]));

            let value = if x < 4 && (2..14).contains(&y) {
                255
            } else if x >= 12 || y < 1 || y >= 15 {
                0
            } else {
                128
            };
            trimap.put_pixel(x, y, Luma([value]));
        }
    }
    (image, trimap)
}

fn synthetic_128x128_case() -> (RgbImage, GrayImage) {
    let mut image = RgbImage::new(128, 128);
    let mut trimap = GrayImage::new(128, 128);
    for y in 0..128u32 {
        for x in 0..128u32 {
            let r = ((30 + x * 2 + y * 3) % 256) as u8;
            let g = ((200 + y * 5 + x * 11) % 256) as u8;
            let b = ((60 + x * 5 + y * 9) % 256) as u8;
            image.put_pixel(x, y, Rgb([r, g, b]));

            let dx = x as i32 - 64;
            let dy = y as i32 - 64;
            let dist2 = dx * dx + dy * dy;
            let value = if dist2 <= 32 * 32 {
                255
            } else if dist2 >= 52 * 52 {
                0
            } else {
                128
            };
            trimap.put_pixel(x, y, Luma([value]));
        }
    }
    (image, trimap)
}

fn tiny_fixture_case() -> (RgbImage, GrayImage) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/tiny.png");
    let image = image::open(path).expect("tiny fixture").to_rgb8();
    let (width, height) = image.dimensions();
    let trimap = GrayImage::from_fn(width, height, |x, _| {
        Luma([if x < 2 {
            255
        } else if x >= 6 {
            0
        } else {
            128
        }])
    });
    (image, trimap)
}

#[test]
fn estimate_alpha_cf_matches_pymatting_synthetic_golden() {
    let (image, trimap) = synthetic_16x16_case();
    let alpha = estimate_alpha_cf(&image, &trimap).expect("alpha solve");
    assert_eq!(alpha.len(), 16 * 16);

    // Generated offline with pymatting 1.1.16:
    // estimate_alpha_cf(image / 255.0, trimap / 255.0).
    assert_eq!(
        alpha_u8_sha256(&alpha),
        "57cf58950efd9149505d1ed484e80cae2316130f4b1d62d5dcd3c7ae5d0b7bca"
    );
    assert_eq!((alpha[16] * 255.0) as u8, 153);
    assert_eq!((alpha[100] * 255.0) as u8, 239);
    assert_eq!((alpha[150] * 255.0) as u8, 178);
    assert_eq!((alpha[200] * 255.0) as u8, 91);
    assert!((alpha[16] - 0.600_456_64).abs() < 1e-6);
    assert!((alpha[200] - 0.360_328_43).abs() < 1e-6);
}

#[test]
fn estimate_alpha_cf_matches_pymatting_synthetic_128x128_golden() {
    let (image, trimap) = synthetic_128x128_case();
    let alpha = estimate_alpha_cf(&image, &trimap).expect("alpha solve");
    assert_eq!(alpha.len(), 128 * 128);

    // Generated offline with pymatting 1.1.16:
    // estimate_alpha_cf(image / 255.0, trimap / 255.0).
    assert_eq!(
        alpha_u8_sha256(&alpha),
        "d9ada54d0144e51a067ae05c202f2f1ae71ab0b44ec40a3b09e81fb26a9713bf"
    );
    assert_eq!((alpha[0] * 255.0) as u8, 0);
    assert_eq!((alpha[8256] * 255.0) as u8, 255);
    assert_eq!((alpha[2112] * 255.0) as u8, 24);
    assert_eq!((alpha[8208] * 255.0) as u8, 34);
    assert_eq!((alpha[8292] * 255.0) as u8, 215);
    assert_eq!((alpha[12864] * 255.0) as u8, 192);
    assert_eq!((alpha[16383] * 255.0) as u8, 0);
    assert!((alpha[2112] - 0.097_670_96).abs() < 1e-6);
    assert!((alpha[8208] - 0.135_094_73).abs() < 1e-6);
    assert!((alpha[8292] - 0.846_296_75).abs() < 1e-6);
    assert!((alpha[12864] - 0.753_105_55).abs() < 1e-6);
}

fn parallel_threshold_case() -> (RgbImage, GrayImage) {
    let mut image = RgbImage::new(80, 80);
    let mut trimap = GrayImage::new(80, 80);
    for y in 0..80u32 {
        for x in 0..80u32 {
            let r = ((30 + x * 10 + y * 3) % 256) as u8;
            let g = ((200 + y * 5).wrapping_sub(x * 7) % 256) as u8;
            let b = ((60 + x * 5 + y * 9) % 256) as u8;
            image.put_pixel(x, y, Rgb([r, g, b]));
            let value = if x < 10 && (2..78).contains(&y) {
                255
            } else if x >= 70 || y < 1 || y >= 79 {
                0
            } else {
                128
            };
            trimap.put_pixel(x, y, Luma([value]));
        }
    }
    (image, trimap)
}

#[test]
fn estimate_alpha_cf_parallel_path_matches_pymatting_golden() {
    // 4,700 unknown pixels (> the 4,096 Rayon threshold) exercise the
    // parallel CSR matvec/CG path.
    let (image, trimap) = parallel_threshold_case();
    let alpha = estimate_alpha_cf(&image, &trimap).expect("alpha solve");
    assert_eq!(alpha.len(), 80 * 80);

    // Generated offline with pymatting 1.1.16 (shift 0 fails NPD, shift 1e-4
    // succeeds): estimate_alpha_cf(image / 255.0, trimap / 255.0).
    assert_eq!(
        alpha_u8_sha256(&alpha),
        "ff948dc3b1edfccc19441fbdd63e363f5711b04e7539b0f7f2c3358d4f0cbb55"
    );
    assert_eq!((alpha[100] * 255.0) as u8, 29);
    assert_eq!((alpha[120] * 255.0) as u8, 2);
    assert_eq!((alpha[3240] * 255.0) as u8, 92);
    assert_eq!((alpha[4860] * 255.0) as u8, 13);
    assert_eq!((alpha[810] * 255.0) as u8, 252);
}

#[test]
fn estimate_alpha_cf_matches_pymatting_tiny_fixture_golden() {
    let (image, trimap) = tiny_fixture_case();
    let alpha = estimate_alpha_cf(&image, &trimap).expect("alpha solve");
    assert_eq!(alpha.len(), 8 * 8);

    // Generated offline with pymatting 1.1.16 on the lossless fixture.
    assert_eq!(
        alpha_u8_sha256(&alpha),
        "94fa5cb7b9a5b4fe8fd537a4792d69194962173802c45084003e0a5df262250a"
    );
    assert_eq!((alpha[2] * 255.0) as u8, 218);
    assert_eq!((alpha[3] * 255.0) as u8, 160);
    assert_eq!((alpha[20] * 255.0) as u8, 94);
    assert!((alpha[2] - 0.857_408_4).abs() < 1e-6);
    assert!((alpha[20] - 0.372_475_57).abs() < 1e-6);
}
