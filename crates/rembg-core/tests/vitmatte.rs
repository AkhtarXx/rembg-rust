use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgb, RgbImage};

use rembg_core::error::RembgError;
use rembg_core::vitmatte::{
    BASE_URL, DEFAULT_VARIANT, INPUT_SIZE, VARIANTS, alpha_from_output, build_vitmatte_input,
    resolve_variant, variant_spec,
};

#[test]
fn default_variant_is_a_known_one() {
    assert!(VARIANTS.iter().any(|entry| entry.0 == DEFAULT_VARIANT));
}

#[test]
fn every_variant_declares_a_file_and_checksum() {
    assert_eq!(VARIANTS.len(), 4);
    for &(name, fname, sha256) in VARIANTS {
        assert!(fname.ends_with(".onnx"), "{name}");
        assert_eq!(sha256.len(), 64, "{name}");
        assert!(
            sha256.chars().all(|c| c.is_ascii_hexdigit()),
            "{name}: {sha256}"
        );
    }
}

#[test]
fn variant_spec_returns_file_and_checksum() {
    for &(name, fname, sha256) in VARIANTS {
        assert_eq!(variant_spec(name), Some((fname, sha256)));
    }
    assert_eq!(variant_spec("no-such-model"), None);
}

#[test]
fn base_url_points_at_the_release_assets() {
    assert_eq!(
        BASE_URL,
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0"
    );
}

#[test]
fn resolve_variant_defaults_when_unset() {
    assert_eq!(resolve_variant(None).unwrap(), DEFAULT_VARIANT);
}

#[test]
fn resolve_variant_accepts_known_names() {
    for &(name, _, _) in VARIANTS {
        assert_eq!(resolve_variant(Some(name)).unwrap(), name);
    }
}

#[test]
fn resolve_variant_rejects_unknown_names() {
    let error = resolve_variant(Some("no-such-model")).unwrap_err();
    assert!(matches!(error, RembgError::InvalidInput(_)));
    assert!(error.to_string().contains("unknown vitmatte_model"));
}

#[test]
fn resolve_variant_error_lists_the_options() {
    let error = resolve_variant(Some("nope")).unwrap_err();
    let message = error.to_string();
    for &(name, _, _) in VARIANTS {
        assert!(message.contains(name), "{message}");
    }
    assert!(
        message.contains(
            "Available: base-composition-1k, base-distinctions-646, \
             small-composition-1k, small-distinctions-646"
        ),
        "{message}"
    );
}

#[test]
fn build_input_has_expected_shape_and_channels() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(5, 3, Rgb([255, 0, 0])));
    let trimap = GrayImage::from_pixel(5, 3, Luma([128]));

    let (shape, values) = build_vitmatte_input(&image, &trimap).unwrap();

    assert_eq!(
        shape,
        vec![1, 4, i64::from(INPUT_SIZE), i64::from(INPUT_SIZE)]
    );
    let plane = (INPUT_SIZE * INPUT_SIZE) as usize;
    assert_eq!(values.len(), 4 * plane);

    assert_eq!(values[0], 1.0);
    assert_eq!(values[plane], 0.0);
    assert_eq!(values[2 * plane], 0.0);
    assert_eq!(values[3 * plane], 128.0_f32 / 255.0);
    assert_eq!(values[plane - 1], 1.0);
    assert_eq!(values[2 * plane - 1], 0.0);
    assert_eq!(values[3 * plane - 1], 0.0);
    assert_eq!(values[4 * plane - 1], 128.0_f32 / 255.0);
}

#[test]
fn build_input_converts_rgba_and_resizes_trimap_with_nearest() {
    let mut rgba = image::RgbaImage::from_pixel(2, 2, image::Rgba([0, 255, 128, 7]));
    rgba.put_pixel(0, 0, image::Rgba([255, 255, 255, 0]));
    let image = DynamicImage::ImageRgba8(rgba);

    let mut trimap = GrayImage::new(2, 1);
    trimap.put_pixel(0, 0, Luma([0]));
    trimap.put_pixel(1, 0, Luma([255]));

    let (_, values) = build_vitmatte_input(&image, &trimap).unwrap();
    let plane = (INPUT_SIZE * INPUT_SIZE) as usize;
    let width = INPUT_SIZE as usize;

    // Nearest-neighbour upscaling of a 2x1 trimap keeps each half constant.
    assert_eq!(values[3 * plane], 0.0);
    assert_eq!(values[3 * plane + width / 2 - 1], 0.0);
    assert_eq!(values[3 * plane + width / 2], 1.0);
    assert_eq!(values[4 * plane - 1], 1.0);

    // RGBA is converted to RGB and alpha is ignored; (0, 255, 128) fills the
    // lower-right region while the top-left pixel is white.
    let last = plane - 1;
    assert_eq!(values[0], 1.0);
    assert_eq!(values[2 * plane], 1.0);
    assert_eq!(values[plane + last], 1.0);
    assert_eq!(values[2 * plane + last], 128.0_f32 / 255.0);
}

#[test]
fn build_input_rejects_empty_inputs() {
    let empty_image = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
    let trimap = GrayImage::new(1, 1);
    assert!(build_vitmatte_input(&empty_image, &trimap).is_err());

    let image = DynamicImage::ImageRgb8(RgbImage::new(1, 1));
    let empty_trimap = GrayImage::new(0, 0);
    assert!(build_vitmatte_input(&image, &empty_trimap).is_err());
}

#[test]
fn alpha_from_output_upsamples_with_bilinear_and_truncation() {
    // A 2x2 plane from a [1, 1, 2, 2] output: 0, 0.5, 1.0 and 0.25 become
    // [0, 127, 255, 63] after truncating (value * 255) as u8.
    let values = [0.0, 0.5, 1.0, 0.25];
    let alpha = alpha_from_output(&values, 2, 2, 4, 4).unwrap();

    assert_eq!(alpha.dimensions(), (4, 4));
    let expected: [[u8; 4]; 4] = [
        [0, 32, 95, 127],
        [64, 76, 99, 111],
        [191, 163, 107, 79],
        [255, 207, 111, 63],
    ];
    for (y, row) in expected.iter().enumerate() {
        for (x, &value) in row.iter().enumerate() {
            assert_eq!(
                alpha.get_pixel(x as u32, y as u32)[0],
                value,
                "pixel ({x}, {y})"
            );
        }
    }
}

#[test]
fn alpha_from_output_clips_and_truncates_values() {
    let values = [-1.0, 0.5, 1.0, 2.0];
    let alpha = alpha_from_output(&values, 2, 2, 2, 2).unwrap();
    let raw = alpha.as_raw();
    assert_eq!(raw, &[0, 127, 255, 255]);
}

#[test]
fn alpha_from_output_preserves_same_size() {
    let values = [0.0, 0.25, 0.75, 1.0];
    let alpha = alpha_from_output(&values, 2, 2, 2, 2).unwrap();
    assert_eq!(alpha.as_raw(), &[0, 63, 191, 255]);
}

#[test]
fn alpha_from_output_rejects_wrong_lengths() {
    assert!(alpha_from_output(&[0.0, 0.5, 1.0], 2, 2, 4, 4).is_err());
    assert!(alpha_from_output(&[0.0, 0.5, 1.0, 0.25, 0.1], 2, 2, 4, 4).is_err());
    assert!(alpha_from_output(&[], 2, 2, 4, 4).is_err());
}

#[test]
fn alpha_from_output_rejects_zero_dimensions() {
    assert!(alpha_from_output(&[], 0, 2, 4, 4).is_err());
    assert!(alpha_from_output(&[], 2, 0, 4, 4).is_err());
    assert!(alpha_from_output(&[0.0], 1, 1, 0, 4).is_err());
    assert!(alpha_from_output(&[0.0], 1, 1, 4, 0).is_err());
}

#[test]
fn alpha_from_output_accepts_grayscale_constant_plane() {
    let values = [1.0; 4];
    let alpha = alpha_from_output(&values, 2, 2, 3, 5).unwrap();
    assert_eq!(alpha.dimensions(), (3, 5));
    assert!(alpha.as_raw().iter().all(|&value| value == 255));

    let gray: GrayImage = ImageBuffer::from_pixel(3, 5, Luma([255]));
    assert_eq!(alpha, gray);
}
