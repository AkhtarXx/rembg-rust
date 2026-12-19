use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use rembg_core::RembgError;
use rembg_core::cutout::{naive_cutout, putalpha_cutout};
use rembg_core::extras::{parse_bgcolor, parse_extras};
use rembg_core::image_ops::{encode_png, load_image};
use rembg_core::remove::{remove_bytes, remove_image, remove_to_png};
use rembg_core::session::{Mask, PredictOptions, RemoveOptions, Session};
use serde_json::json;

const SAMPLES: [u16; 6] = [0, 255, 256, 32768, 40000, 65535];
const HIGH_BYTES: [u8; 6] = [0, 0, 1, 128, 156, 255];

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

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

struct RecordingSession {
    seen: Mutex<Option<DynamicImage>>,
    masks: Vec<Mask>,
}

impl RecordingSession {
    fn new(masks: Vec<Mask>) -> Self {
        Self {
            seen: Mutex::new(None),
            masks,
        }
    }

    fn seen(&self) -> DynamicImage {
        lock(&self.seen)
            .clone()
            .unwrap_or_else(|| DynamicImage::new_luma8(0, 0))
    }
}

impl Session for RecordingSession {
    fn model_name(&self) -> &str {
        "recording"
    }

    fn predict(
        &self,
        image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        *lock(&self.seen) = Some(image.clone());
        Ok(self.masks.clone())
    }
}

struct HalfMaskSession {
    keep_left: bool,
}

impl Session for HalfMaskSession {
    fn model_name(&self) -> &str {
        "half-mask"
    }

    fn predict(
        &self,
        image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        let (width, height) = (image.width(), image.height());
        let split = width / 2;
        let mask = GrayImage::from_fn(width, height, |x, _| {
            let inside = if self.keep_left {
                x < split
            } else {
                x >= split
            };
            Luma([if inside { 255 } else { 0 }])
        });
        Ok(vec![mask])
    }
}

struct ThreeMaskSession;

impl Session for ThreeMaskSession {
    fn model_name(&self) -> &str {
        "three-mask"
    }

    fn predict(
        &self,
        image: &DynamicImage,
        _options: &PredictOptions,
    ) -> rembg_core::Result<Vec<Mask>> {
        let (width, height) = (image.width(), image.height());
        let mut masks = Vec::with_capacity(3);
        for i in 0..3u32 {
            let start = i * width / 3;
            let end = (i + 1) * width / 3;
            let mut mask = GrayImage::new(width, height);
            for y in 0..height {
                for x in start..end {
                    mask.put_pixel(x, y, Luma([255]));
                }
            }
            masks.push(mask);
        }
        Ok(masks)
    }
}

fn gray16_samples() -> DynamicImage {
    let buffer: ImageBuffer<Luma<u16>, Vec<u16>> =
        ImageBuffer::from_fn(6, 1, |x, _| Luma([SAMPLES[x as usize]]));
    DynamicImage::ImageLuma16(buffer)
}

fn rgba_pixels(image: &DynamicImage) -> Vec<[u8; 4]> {
    image.to_rgba8().pixels().map(|pixel| pixel.0).collect()
}

fn gray_pixels(image: &DynamicImage) -> Vec<u8> {
    image.to_luma8().pixels().map(|pixel| pixel[0]).collect()
}

fn expect_extras_error(raw: Option<&str>) -> String {
    match parse_extras(raw) {
        Err(RembgError::Extras(message)) => message,
        Err(other) => panic!("expected Extras error, got {other:?}"),
        Ok(_) => panic!("expected extras error"),
    }
}

#[test]
fn parse_extras_empty_inputs_yield_defaults() {
    for raw in [None, Some("")] {
        let parsed = parse_extras(raw).expect("empty extras should parse");
        assert!(parsed.session.model_path.is_none());
        assert!(parsed.session.providers.is_empty());
        assert!(parsed.session.sam_model.is_none());
        assert!(!parsed.session.sam_quant);
        assert!(parsed.session.api_key.is_none());
        assert!(parsed.session.model.is_none());
        assert!(parsed.session.timeout.is_none());
        assert!(parsed.session.poll_timeout.is_none());
        assert!(parsed.session.threads.is_none());
        assert!(parsed.predict.sam_prompt.is_none());
        assert!(parsed.predict.cc.is_none());
        assert!(parsed.predict.cloth_category.is_none());
        assert!(parsed.predict.vitmatte_model.is_none());
        assert!(!parsed.putalpha);
        assert!(parsed.raw.is_empty());
    }
}

#[test]
fn parse_extras_accepts_every_supported_key() {
    let raw = r#"{
        "model_path": "/tmp/custom.onnx",
        "sam_model": "vit_b",
        "sam_quant": true,
        "api_key": "secret",
        "model": "atlas-model",
        "timeout": 12.5,
        "poll_timeout": 30,
        "sam_prompt": [{"type": "point", "data": [10, 20], "label": 1}],
        "cc": "upper",
        "cloth_category": "lower",
        "vitmatte_model": "base-composition-1k",
        "putalpha": true
    }"#;
    let parsed = parse_extras(Some(raw)).expect("all supported keys should parse");
    assert_eq!(
        parsed.session.model_path,
        Some(PathBuf::from("/tmp/custom.onnx"))
    );
    assert_eq!(parsed.session.sam_model.as_deref(), Some("vit_b"));
    assert!(parsed.session.sam_quant);
    assert_eq!(parsed.session.api_key.as_deref(), Some("secret"));
    assert_eq!(parsed.session.model.as_deref(), Some("atlas-model"));
    assert_eq!(parsed.session.timeout, Some(12.5));
    assert_eq!(parsed.session.poll_timeout, Some(30.0));
    assert_eq!(
        parsed.predict.sam_prompt,
        Some(json!([{"type": "point", "data": [10, 20], "label": 1}]))
    );
    assert_eq!(parsed.predict.cc.as_deref(), Some("upper"));
    assert_eq!(parsed.predict.cloth_category.as_deref(), Some("lower"));
    assert_eq!(
        parsed.predict.vitmatte_model.as_deref(),
        Some("base-composition-1k")
    );
    assert!(parsed.putalpha);
    assert_eq!(parsed.raw.len(), 12);
    assert!(parsed.session.providers.is_empty());
    assert!(parsed.session.threads.is_none());
}

#[test]
fn parse_extras_rejects_malformed_and_non_object_json() {
    assert_eq!(
        expect_extras_error(Some("not json")),
        "extras must be valid JSON."
    );
    assert_eq!(
        expect_extras_error(Some("[1, 2]")),
        "extras must be a JSON object."
    );
    assert_eq!(
        expect_extras_error(Some("null")),
        "extras must be a JSON object."
    );
    assert_eq!(
        expect_extras_error(Some("   ")),
        "extras must be valid JSON."
    );
}

#[test]
fn parse_extras_rejects_unsupported_keys() {
    let cases = [
        r#"{"providers": ["CPUExecutionProvider"]}"#,
        r#"{"sess_opts": 1}"#,
        r#"{"session": 1}"#,
        r#"{"x": 1}"#,
    ];
    for raw in cases {
        assert!(
            matches!(parse_extras(Some(raw)), Err(RembgError::Extras(_))),
            "raw={raw}"
        );
    }

    assert_eq!(
        expect_extras_error(Some(r#"{"x": 1, "providers": []}"#)),
        "Unsupported extras: providers, x. Allowed: api_key, cc, cloth_category, model, model_path, poll_timeout, putalpha, sam_model, sam_prompt, sam_quant, timeout, vitmatte_model."
    );
}

#[test]
fn parse_extras_rejects_wrong_value_types() {
    let cases = [
        (
            r#"{"model_path": 1}"#,
            "extras.model_path must be a string.",
        ),
        (r#"{"model": 1}"#, "extras.model must be a string."),
        (r#"{"api_key": 5}"#, "extras.api_key must be a string."),
        (
            r#"{"sam_model": null}"#,
            "extras.sam_model must be a string.",
        ),
        (r#"{"timeout": "5"}"#, "extras.timeout must be a number."),
        (
            r#"{"poll_timeout": true}"#,
            "extras.poll_timeout must be a number.",
        ),
        (
            r#"{"sam_quant": "yes"}"#,
            "extras.sam_quant must be a boolean.",
        ),
        (r#"{"putalpha": 1}"#, "extras.putalpha must be a boolean."),
        (
            r#"{"sam_prompt": {}}"#,
            "extras.sam_prompt must be an array.",
        ),
        (r#"{"cc": []}"#, "extras.cc must be a string."),
        (
            r#"{"cloth_category": 3}"#,
            "extras.cloth_category must be a string.",
        ),
        (
            r#"{"vitmatte_model": false}"#,
            "extras.vitmatte_model must be a string.",
        ),
    ];
    for (raw, expected) in cases {
        assert_eq!(expect_extras_error(Some(raw)), expected, "raw={raw}");
    }
}

#[test]
fn parse_bgcolor_handles_empty_and_valid_values() {
    assert_eq!(parse_bgcolor(None).expect("none"), None);
    assert_eq!(parse_bgcolor(Some("")).expect("empty"), None);
    assert_eq!(
        parse_bgcolor(Some("255,255,255")).expect("rgb"),
        Some([255, 255, 255, 255])
    );
    assert_eq!(
        parse_bgcolor(Some("0,0,0,255")).expect("rgba"),
        Some([0, 0, 0, 255])
    );
    assert_eq!(
        parse_bgcolor(Some("1,2,3,4")).expect("translucent"),
        Some([1, 2, 3, 4])
    );
    assert_eq!(
        parse_bgcolor(Some(" 1, 2, 3 ")).expect("spaces"),
        Some([1, 2, 3, 255])
    );
}

#[test]
fn parse_bgcolor_rejects_invalid_values() {
    let parse_err = |raw: &str| -> String {
        match parse_bgcolor(Some(raw)) {
            Err(RembgError::InvalidInput(message)) => message,
            other => panic!("expected InvalidInput for {raw:?}, got {other:?}"),
        }
    };

    assert!(parse_err("abc").contains("bgc must be comma separated integers"));
    assert!(parse_err("1,2,abc").contains("bgc must be comma separated integers"));
    for raw in ["1,2", "1,2,3,4,5", "0,0,0,256", "-1,0,0"] {
        assert_eq!(
            parse_err(raw),
            "bgc must have 3 or 4 values between 0 and 255.",
            "raw={raw}"
        );
    }
}

#[test]
fn sixteen_bit_image_uses_high_bytes_for_model_and_cutouts() {
    let input = gray16_samples();
    let session = RecordingSession::new(vec![GrayImage::from_pixel(6, 1, Luma([255]))]);
    let expected: Vec<[u8; 4]> = HIGH_BYTES.iter().map(|&h| [h, h, h, 255]).collect();

    for putalpha in [false, true] {
        let mut options = RemoveOptions::default();
        options.putalpha = putalpha;
        let out = remove_image(&input, &session, &options).expect("remove_image");
        assert!(matches!(out, DynamicImage::ImageRgba8(_)));
        assert_eq!(rgba_pixels(&out), expected, "putalpha={putalpha}");

        let seen = session.seen();
        match &seen {
            DynamicImage::ImageLuma8(gray) => {
                assert_eq!(
                    gray.pixels().map(|pixel| pixel[0]).collect::<Vec<_>>(),
                    HIGH_BYTES.to_vec()
                );
            }
            _ => panic!("expected model input to be Luma8"),
        }
    }
}

#[test]
fn sixteen_bit_png_remove_bytes_preserves_tones() {
    let input = gray16_samples();
    let png = encode_png(&input).expect("encode png");
    let decoded_input = load_image(&png).expect("decode input png");
    assert!(matches!(decoded_input, DynamicImage::ImageLuma16(_)));

    let session = RecordingSession::new(vec![GrayImage::from_pixel(6, 1, Luma([255]))]);
    let expected: Vec<[u8; 4]> = HIGH_BYTES.iter().map(|&h| [h, h, h, 255]).collect();

    for putalpha in [false, true] {
        let mut options = RemoveOptions::default();
        options.putalpha = putalpha;
        let out_bytes = remove_bytes(&png, &session, &options).expect("remove_bytes");
        let decoded = load_image(&out_bytes).expect("decode output png");
        assert_eq!(rgba_pixels(&decoded), expected, "putalpha={putalpha}");
        assert_eq!(gray_pixels(&session.seen()), HIGH_BYTES.to_vec());
    }
}

#[test]
fn sixteen_bit_rgb_rgba_and_la_cutouts_use_high_bytes() {
    let rgb16 = DynamicImage::ImageRgb16(
        ImageBuffer::from_raw(2, 1, vec![0, 255, 257, 40_000, 65_280, 65_535])
            .expect("RGB16 image"),
    );
    let rgba16 = DynamicImage::ImageRgba16(
        ImageBuffer::from_raw(2, 1, vec![0, 255, 257, 65_280, 40_000, 65_280, 65_535, 255])
            .expect("RGBA16 image"),
    );
    let la16 = DynamicImage::ImageLumaA16(
        ImageBuffer::from_raw(2, 1, vec![0, 65_280, 40_000, 255]).expect("LA16 image"),
    );

    let full_mask = GrayImage::from_pixel(2, 1, Luma([255]));
    let session = RecordingSession::new(vec![full_mask]);

    // Default naive cutout with mask 255 is the identity on RGBA, so the
    // high-byte alpha of RGBA16/LA16 must survive.
    let cases: [(&DynamicImage, Vec<[u8; 4]>, Vec<[u8; 4]>); 3] = [
        (
            &rgb16,
            vec![[0, 0, 1, 255], [156, 255, 255, 255]],
            vec![[0, 0, 1, 255], [156, 255, 255, 255]],
        ),
        (
            &rgba16,
            vec![[0, 0, 1, 255], [156, 255, 255, 0]],
            vec![[0, 0, 1, 255], [156, 255, 255, 255]],
        ),
        (
            &la16,
            vec![[0, 0, 0, 255], [156, 156, 156, 0]],
            vec![[0, 0, 0, 255], [156, 156, 156, 255]],
        ),
    ];
    for (input, naive_expected, putalpha_expected) in cases {
        let out =
            remove_image(input, &session, &RemoveOptions::default()).expect("naive remove_image");
        assert_eq!(rgba_pixels(&out), naive_expected);

        let mut options = RemoveOptions::default();
        options.putalpha = true;
        let out = remove_image(input, &session, &options).expect("putalpha remove_image");
        assert_eq!(rgba_pixels(&out), putalpha_expected);
    }

    // The model input is converted to the corresponding 8-bit high-byte form.
    let out = remove_image(&rgb16, &session, &RemoveOptions::default()).expect("rgb16 remove");
    assert!(matches!(out, DynamicImage::ImageRgba8(_)));
    match session.seen() {
        DynamicImage::ImageRgb8(rgb) => assert_eq!(
            rgb.pixels().map(|pixel| pixel.0).collect::<Vec<_>>(),
            vec![[0, 0, 1], [156, 255, 255]]
        ),
        other => panic!("expected Rgb8 model input, got {other:?}"),
    }
    remove_image(&rgba16, &session, &RemoveOptions::default()).expect("rgba16 remove");
    match session.seen() {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(
            rgba.pixels().map(|pixel| pixel.0).collect::<Vec<_>>(),
            vec![[0, 0, 1, 255], [156, 255, 255, 0]]
        ),
        other => panic!("expected Rgba8 model input, got {other:?}"),
    }
    remove_image(&la16, &session, &RemoveOptions::default()).expect("la16 remove");
    match session.seen() {
        DynamicImage::ImageLumaA8(la) => assert_eq!(
            la.pixels().map(|pixel| pixel.0).collect::<Vec<_>>(),
            vec![[0, 255], [156, 0]]
        ),
        other => panic!("expected LumaA8 model input, got {other:?}"),
    }

    // End-to-end 16-bit RGB PNG round trip uses the same high-byte conversion.
    let png = encode_png(&rgb16).expect("encode RGB16 PNG");
    let mut options = RemoveOptions::default();
    options.putalpha = true;
    let out_bytes = remove_bytes(&png, &session, &options).expect("remove RGB16 PNG");
    let decoded = load_image(&out_bytes).expect("decode output PNG");
    assert_eq!(
        rgba_pixels(&decoded),
        vec![[0, 0, 1, 255], [156, 255, 255, 255]]
    );

    // Without masks the original 16-bit image is returned unchanged.
    for input in [&rgb16, &rgba16, &la16] {
        let out = remove_image(input, &NoMaskSession, &RemoveOptions::default())
            .expect("no-mask fallback");
        assert_eq!(out.color(), input.color());
        assert_eq!(out.as_bytes(), input.as_bytes());
    }
}

#[test]
fn no_mask_returns_original_sixteen_bit_image() {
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
}

#[test]
fn no_mask_remove_bytes_round_trips_sixteen_bit_png() {
    let input = gray16_samples();
    let png = encode_png(&input).expect("encode png");
    let out_bytes =
        remove_bytes(&png, &NoMaskSession, &RemoveOptions::default()).expect("remove_bytes");
    let decoded = load_image(&out_bytes).expect("decode output png");
    match decoded {
        DynamicImage::ImageLuma16(buffer) => {
            let values: Vec<u16> = buffer.pixels().map(|pixel| pixel[0]).collect();
            assert_eq!(values, SAMPLES.to_vec());
        }
        _ => panic!("expected Luma16 PNG output"),
    }
}

#[test]
fn putalpha_handles_sixteen_bit_grayscale_png() {
    let buffer: ImageBuffer<Luma<u16>, Vec<u16>> = ImageBuffer::from_pixel(8, 4, Luma([40_000]));
    let input = DynamicImage::ImageLuma16(buffer);
    let png = encode_png(&input).expect("encode png");

    let mut options = RemoveOptions::default();
    options.putalpha = true;
    let out_bytes =
        remove_bytes(&png, &HalfMaskSession { keep_left: true }, &options).expect("remove_bytes");
    let decoded = load_image(&out_bytes).expect("decode output png");
    let rgba = decoded.to_rgba8();

    assert_eq!((rgba.width(), rgba.height()), (8, 4));
    for y in 0..4 {
        for x in 0..8 {
            let pixel = rgba.get_pixel(x, y);
            assert_eq!([pixel[0], pixel[1], pixel[2]], [156, 156, 156]);
            assert_eq!(pixel[3], if x < 4 { 255 } else { 0 });
        }
    }
}

#[test]
fn putalpha_handles_luma8_input() {
    let image = DynamicImage::ImageLuma8(GrayImage::from_pixel(8, 4, Luma([156])));
    let mut options = RemoveOptions::default();
    options.putalpha = true;

    let out =
        remove_image(&image, &HalfMaskSession { keep_left: true }, &options).expect("remove_image");
    let rgba = match out {
        DynamicImage::ImageRgba8(buffer) => buffer,
        _ => panic!("expected RGBA output"),
    };

    assert_eq!((rgba.width(), rgba.height()), (8, 4));
    for y in 0..4 {
        for x in 0..8 {
            let pixel = rgba.get_pixel(x, y);
            assert_eq!([pixel[0], pixel[1], pixel[2]], [156, 156, 156]);
            assert_eq!(pixel[3], if x < 4 { 255 } else { 0 });
        }
    }
}

#[test]
fn putalpha_cutout_does_not_modify_input() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 4, Rgb([200, 100, 50])));
    let mask = GrayImage::from_pixel(4, 4, Luma([128]));

    let cutout = putalpha_cutout(&image, &mask);

    assert!(matches!(image, DynamicImage::ImageRgb8(_)));
    assert!(
        image
            .to_rgb8()
            .pixels()
            .all(|pixel| pixel.0 == [200, 100, 50])
    );
    assert!(cutout.pixels().all(|pixel| pixel.0 == [200, 100, 50, 128]));
}

#[test]
fn putalpha_cutout_replaces_alpha_and_preserves_rgb() {
    let mut input = RgbaImage::new(3, 1);
    input.put_pixel(0, 0, Rgba([200, 100, 50, 7]));
    input.put_pixel(1, 0, Rgba([0, 255, 128, 200]));
    input.put_pixel(2, 0, Rgba([10, 20, 30, 255]));
    let image = DynamicImage::ImageRgba8(input);
    let mask = GrayImage::from_fn(3, 1, |x, _| {
        Luma([match x {
            0 => 0,
            1 => 128,
            _ => 255,
        }])
    });

    let out = putalpha_cutout(&image, &mask);
    let pixels: Vec<[u8; 4]> = out.pixels().map(|pixel| pixel.0).collect();
    assert_eq!(
        pixels,
        vec![[200, 100, 50, 0], [0, 255, 128, 128], [10, 20, 30, 255]]
    );
}

#[test]
fn naive_cutout_rounds_like_pillow() {
    let rgb = RgbImage::from_fn(3, 1, |x, _| match x {
        0 => Rgb([200, 100, 50]),
        1 => Rgb([255, 128, 1]),
        _ => Rgb([10, 20, 30]),
    });
    let mask = GrayImage::from_fn(3, 1, |x, _| {
        Luma([match x {
            0 => 128,
            1 => 255,
            _ => 64,
        }])
    });

    let out = naive_cutout(&DynamicImage::ImageRgb8(rgb), &mask);
    let pixels: Vec<[u8; 4]> = out.pixels().map(|pixel| pixel.0).collect();
    assert_eq!(
        pixels,
        vec![[100, 50, 25, 128], [255, 128, 1, 255], [3, 5, 8, 64]]
    );

    let rgba = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 40])));
    let out = naive_cutout(&rgba, &GrayImage::from_pixel(1, 1, Luma([64])));
    assert_eq!(out.get_pixel(0, 0).0, [3, 5, 8, 10]);
}

#[test]
fn three_masks_are_stacked_vertically() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(9, 4, Rgb([200, 100, 50])));
    let mut options = RemoveOptions::default();
    options.putalpha = true;

    let out = remove_image(&image, &ThreeMaskSession, &options).expect("remove_image");
    assert!(matches!(out, DynamicImage::ImageRgba8(_)));
    let rgba = out.to_rgba8();
    assert_eq!((rgba.width(), rgba.height()), (9, 12));

    for y in 0..12 {
        for x in 0..9 {
            let pixel = rgba.get_pixel(x, y);
            assert_eq!([pixel[0], pixel[1], pixel[2]], [200, 100, 50]);
            let expected_alpha = if x / 3 == y / 4 { 255 } else { 0 };
            assert_eq!(pixel[3], expected_alpha, "x={x}, y={y}");
        }
    }

    for i in 0..3u32 {
        let block_top = i * 4;
        let nonzero: Vec<u32> = (0..9)
            .filter(|&x| rgba.get_pixel(x, block_top)[3] != 0)
            .collect();
        assert_eq!(nonzero, vec![3 * i, 3 * i + 1, 3 * i + 2]);
    }
}

#[test]
fn bgcolor_composites_translucent_foreground_over_translucent_background() {
    let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([200, 100, 50, 64])));
    let session = FixedMaskSession {
        mask: GrayImage::from_pixel(1, 1, Luma([255])),
    };
    let mut options = RemoveOptions::default();
    options.bgcolor = Some([255, 255, 255, 128]);

    let out = remove_image(&image, &session, &options).expect("remove_image");
    assert!(matches!(out, DynamicImage::ImageRgba8(_)));
    assert_eq!(out.to_rgba8().get_pixel(0, 0).0, [233, 193, 173, 160]);
}

#[test]
fn bgcolor_opaque_background_replaces_transparent_pixels() {
    let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([10, 20, 30, 0])));
    let session = FixedMaskSession {
        mask: GrayImage::from_pixel(1, 1, Luma([255])),
    };
    let mut options = RemoveOptions::default();
    options.bgcolor = Some([255, 0, 0, 255]);

    let out = remove_image(&image, &session, &options).expect("remove_image");
    assert_eq!(out.to_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
}

#[test]
fn only_mask_returns_luma8_mask_and_ignores_bgcolor() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(3, 1, Rgb([10, 20, 30])));
    let mask = GrayImage::from_fn(3, 1, |x, _| {
        Luma([match x {
            0 => 0,
            1 => 128,
            _ => 255,
        }])
    });
    let session = FixedMaskSession { mask: mask.clone() };

    let mut options = RemoveOptions::default();
    options.only_mask = true;
    let out = remove_image(&image, &session, &options).expect("remove_image");
    match &out {
        DynamicImage::ImageLuma8(gray) => assert_eq!(gray, &mask),
        _ => panic!("expected Luma8 mask output"),
    }

    options.bgcolor = Some([1, 2, 3, 255]);
    let out = remove_image(&image, &session, &options).expect("remove_image");
    match &out {
        DynamicImage::ImageLuma8(gray) => assert_eq!(gray, &mask),
        _ => panic!("expected Luma8 mask output even with bgcolor"),
    }
}

#[test]
fn no_masks_with_bgcolor_composites_original_over_background() {
    let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(1, 1, Rgba([200, 100, 50, 64])));
    let mut options = RemoveOptions::default();
    options.bgcolor = Some([255, 255, 255, 128]);

    let out = remove_image(&image, &NoMaskSession, &options).expect("remove_image");
    assert!(matches!(out, DynamicImage::ImageRgba8(_)));
    assert_eq!(out.to_rgba8().get_pixel(0, 0).0, [233, 193, 173, 160]);
}

#[test]
fn post_process_mask_false_leaves_mask_unchanged() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(3, 1, Rgb([10, 20, 30])));
    let mask = GrayImage::from_fn(3, 1, |x, _| {
        Luma([match x {
            0 => 0,
            1 => 128,
            _ => 255,
        }])
    });
    let session = FixedMaskSession { mask: mask.clone() };
    let mut options = RemoveOptions::default();
    options.only_mask = true;
    options.post_process_mask = false;

    let out = remove_image(&image, &session, &options).expect("remove_image");
    match out {
        DynamicImage::ImageLuma8(gray) => assert_eq!(gray, mask),
        _ => panic!("expected Luma8 mask output"),
    }
}

#[test]
fn remove_bytes_returns_png_with_mask_applied() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 3, Rgb([40, 130, 220])));
    let png = encode_png(&image).expect("encode png");

    let out = remove_bytes(
        &png,
        &HalfMaskSession { keep_left: false },
        &RemoveOptions::default(),
    )
    .expect("remove_bytes");
    let decoded = load_image(&out).expect("decode output png");
    let rgba = decoded.to_rgba8();

    assert_eq!((rgba.width(), rgba.height()), (4, 3));
    assert_eq!(rgba.get_pixel(0, 0).0, [0, 0, 0, 0]);
    assert_eq!(rgba.get_pixel(3, 0).0, [40, 130, 220, 255]);
}

#[test]
fn remove_to_png_matches_remove_image() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([40, 130, 220])));
    let session = FixedMaskSession {
        mask: GrayImage::from_pixel(2, 2, Luma([128])),
    };

    let expected = remove_image(&image, &session, &RemoveOptions::default()).expect("remove_image");
    let bytes = remove_to_png(&image, &session, &RemoveOptions::default()).expect("remove_to_png");
    let decoded = load_image(&bytes).expect("decode output png");

    assert_eq!(decoded.to_rgba8(), expected.to_rgba8());
}

#[test]
fn oversized_foreground_and_matting_requests_fall_back_to_naive_cutout() {
    // 4000x3001 = 12,004,000 pixels is just over the 12M matting/foreground
    // budget. Both the direct decontaminate path and the alpha-matting
    // fallback path must produce a naive-cutout output instead of allocating
    // full-frame f32/f64 working buffers. Python rembg also produces output
    // for these sizes (its pymatting has no such budget).
    let (width, height) = (4000u32, 3001u32);
    let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
    let session = FixedMaskSession {
        mask: GrayImage::new(width, height),
    };

    for (alpha_matting, decontaminate) in [(true, false), (false, true)] {
        let mut options = RemoveOptions::default();
        options.alpha_matting = alpha_matting;
        options.decontaminate = decontaminate;
        let cutout = remove_image(&image, &session, &options)
            .expect("oversized request falls back to naive cutout");
        let rgba = cutout.to_rgba8();
        // The fixed session produces an all-zero mask, so the naive cutout
        // output must be fully transparent and match the image dimensions.
        assert_eq!(rgba.width(), width);
        assert_eq!(rgba.height(), height);
        assert!(
            rgba.pixels().all(|p| p[3] == 0),
            "naive fallback should be fully transparent for a zero mask"
        );
    }
}
