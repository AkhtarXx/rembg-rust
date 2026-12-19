//! Reproducible Pillow 13.0.0 resize golden hashes.
//!
//! `tests/fixtures/pillow-resize-golden.txt` stores SHA-256 hashes of raw
//! output bytes for 168 resize cases, including the parallel-path sizes where
//! both source and destination have at least 65,536 pixels.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use image::{GrayImage, Luma, Rgb, RgbImage};
use rembg_core::image_ops::{
    resize_mask_bilinear, resize_mask_lanczos, resize_mask_nearest, resize_rgb, resize_rgb_bilinear,
};
use sha2::{Digest, Sha256};

const PARALLEL_PIXEL_THRESHOLD: usize = 65_536;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("pillow-resize-golden.txt")
}

fn rgb_input(width: u32, height: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            ((x * 37 + y * 17) % 256) as u8,
            ((x * 11 + y * 53) % 256) as u8,
            ((x * 97 + y * 29) % 256) as u8,
        ])
    })
}

fn gray_input(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x * 73 + y * 41) % 256) as u8])
    })
}

#[test]
fn pillow_resize_golden_hashes_match_all_168_cases() {
    let text = std::fs::read_to_string(fixture_path()).expect("read resize golden fixture");
    let mut total = 0usize;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut parallel_cases = 0usize;

    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(parts.len(), 6, "malformed line {}", line_number + 1);
        let kind = parts[0];
        let src_w: u32 = parts[1].parse().expect("src_w");
        let src_h: u32 = parts[2].parse().expect("src_h");
        let dst_w: u32 = parts[3].parse().expect("dst_w");
        let dst_h: u32 = parts[4].parse().expect("dst_h");
        let expected = parts[5];

        let raw: Vec<u8> = match kind {
            "rgb_lanczos" => resize_rgb(&rgb_input(src_w, src_h), dst_w, dst_h).into_raw(),
            "rgb_bilinear" => {
                resize_rgb_bilinear(&rgb_input(src_w, src_h), dst_w, dst_h).into_raw()
            }
            "gray_lanczos" => {
                resize_mask_lanczos(&gray_input(src_w, src_h), dst_w, dst_h).into_raw()
            }
            "gray_bilinear" => {
                resize_mask_bilinear(&gray_input(src_w, src_h), dst_w, dst_h).into_raw()
            }
            "gray_nearest" => {
                resize_mask_nearest(&gray_input(src_w, src_h), dst_w, dst_h).into_raw()
            }
            other => panic!("unknown resize kind {other} on line {}", line_number + 1),
        };
        let actual = hex::encode(Sha256::digest(&raw));
        assert_eq!(
            actual,
            expected,
            "line {}: {kind} {src_w}x{src_h} -> {dst_w}x{dst_h}",
            line_number + 1
        );

        let src_pixels = (src_w as usize) * (src_h as usize);
        let dst_pixels = (dst_w as usize) * (dst_h as usize);
        if src_pixels >= PARALLEL_PIXEL_THRESHOLD && dst_pixels >= PARALLEL_PIXEL_THRESHOLD {
            parallel_cases += 1;
        }
        *counts.entry(kind.to_string()).or_default() += 1;
        total += 1;
    }

    assert_eq!(total, 168, "expected 168 resize golden cases");
    assert_eq!(counts.get("rgb_lanczos"), Some(&34));
    assert_eq!(counts.get("rgb_bilinear"), Some(&34));
    assert_eq!(counts.get("gray_lanczos"), Some(&34));
    assert_eq!(counts.get("gray_bilinear"), Some(&33));
    assert_eq!(counts.get("gray_nearest"), Some(&33));
    assert_eq!(parallel_cases, 50, "expected 50 parallel-path golden cases");
}
