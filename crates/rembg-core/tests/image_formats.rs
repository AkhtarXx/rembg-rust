//! Format-specific decoding checks for the shared image loader.

use std::time::{Duration, Instant};

use rembg_core::RembgError;
use rembg_core::image_ops::load_image;

/// Build an uncompressed 24-bit BGR TGA image (2x2) with no image ID or color map.
fn tiny_tga() -> Vec<u8> {
    let mut bytes = Vec::new();
    // id length, color map type, image type (uncompressed true-color)
    bytes.extend_from_slice(&[0, 0, 2]);
    // color map specification (unused)
    bytes.extend_from_slice(&[0, 0, 0, 0, 0]);
    // x/y origin, width, height, pixel depth, image descriptor
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    // 24-bit pixels, top-left origin (bit 5 of the descriptor).
    bytes.extend_from_slice(&[24, 0x20]);
    // Top-left red (BGR), top-right green, bottom-left blue, bottom-right white
    bytes.extend_from_slice(&[0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255]);
    bytes
}

#[test]
fn tga_is_decoded_without_magic_signature() {
    let image = load_image(&tiny_tga()).expect("decode TGA");
    assert_eq!((image.width(), image.height()), (2, 2));
    let rgb = image.to_rgb8();
    assert_eq!(rgb.get_pixel(0, 0).0, [255, 0, 0]);
    assert_eq!(rgb.get_pixel(1, 0).0, [0, 255, 0]);
    assert_eq!(rgb.get_pixel(0, 1).0, [0, 0, 255]);
    assert_eq!(rgb.get_pixel(1, 1).0, [255, 255, 255]);
}

#[test]
fn non_image_bytes_are_rejected_even_with_tga_fallback() {
    assert!(load_image(b"not an image at all").is_err());
}

#[test]
fn ico_with_embedded_png_falls_back_to_png_decode() {
    // Build a minimal ICO container with an embedded non-RGBA PNG (the ICO
    // decoder's known weakness) and verify the PNG fallback path decodes it.
    let png_bytes: Vec<u8> = include_bytes!("../../../tests/fixtures/tiny.png").to_vec();
    // ICO header: reserved=0, type=1 (icon), count=1
    let mut ico = vec![0x00, 0x00, 0x01, 0x00, 0x01, 0x00];
    // ICONDIRENTRY: 16 bytes
    ico.extend_from_slice(&[0x02, 0x02, 0x00, 0x00]); // width, height, colors, reserved
    ico.extend_from_slice(&[0x01, 0x00, 0x20, 0x00]); // planes, bpp
    ico.extend_from_slice(&(png_bytes.len() as u32).to_le_bytes());
    ico.extend_from_slice(&22u32.to_le_bytes()); // offset after header+entry
    ico.extend_from_slice(&png_bytes);
    let image = load_image(&ico).expect("decode ICO with embedded PNG");
    assert!(image.width() > 0 && image.height() > 0);
}

/// Build an RLE true-color TGA header claiming `width x height` 32-bit pixels
/// with only a single tiny RLE packet of payload.
fn tiny_rle_tga(width: u16, height: u16) -> Vec<u8> {
    let mut bytes = Vec::new();
    // id length, color map type, image type (RLE true-color)
    bytes.extend_from_slice(&[0, 0, 10]);
    // color map specification (unused)
    bytes.extend_from_slice(&[0, 0, 0, 0, 0]);
    // x/y origin, width, height, pixel depth (32-bit BGRA), descriptor
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.extend_from_slice(&[32, 0x28]);
    // One RLE packet: run length 1 followed by a single BGRA pixel.
    bytes.extend_from_slice(&[0, 1, 2, 3, 4]);
    bytes
}

#[test]
fn huge_rle_tga_is_rejected_before_allocation() {
    // 32768 x 32768 RGBA would need 4 GiB if decoded.
    let started = Instant::now();
    let error = load_image(&tiny_rle_tga(32_768, 32_768)).expect_err("huge TGA must fail");
    let elapsed = started.elapsed();
    match error {
        RembgError::InvalidInput(message) => {
            assert!(
                message.contains("exceeding the limit")
                    || message.contains("exceeding the limit of")
                    || message.contains("decoded image"),
                "unexpected error: {message}"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
    assert!(
        elapsed < Duration::from_secs(2),
        "huge TGA rejection took {elapsed:?}"
    );

    // 10000 x 10000 RGBA is under 512 MiB (400 MB) but exceeds 16M pixels.
    let error = load_image(&tiny_rle_tga(10_000, 10_000)).expect_err("pixel cap TGA must fail");
    match error {
        RembgError::InvalidInput(message) => {
            assert!(
                message.contains("pixels") && message.contains("exceeding"),
                "unexpected error: {message}"
            );
            assert!(message.contains("16000000"), "unexpected error: {message}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }

    // 8000 x 8000 (64M pixels) is rejected by the lowered 16M pixel cap.
    let error = load_image(&tiny_rle_tga(8_000, 8_000)).expect_err("8000x8000 TGA must fail");
    match error {
        RembgError::InvalidInput(message) => {
            assert!(
                message.contains("64000000") && message.contains("16000000"),
                "unexpected error: {message}"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }

    // 4000 x 4001 (16,004,000 pixels) is one row past the exact 16M boundary.
    let error = load_image(&tiny_rle_tga(4_000, 4_001)).expect_err("boundary TGA must fail");
    match error {
        RembgError::InvalidInput(message) => {
            assert!(
                message.contains("16004000") && message.contains("16000000"),
                "unexpected error: {message}"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }

    // Dimension cap (each side <= 32768) is still enforced.
    let error = load_image(&tiny_rle_tga(32_769, 1)).expect_err("dimension cap TGA must fail");
    assert!(matches!(error, RembgError::InvalidInput(_)));
}
