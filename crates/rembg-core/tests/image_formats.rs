//! Format-specific decoding checks for the shared image loader.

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
