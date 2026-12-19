#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::OsStr;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use image::{
    DynamicImage, GrayAlphaImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, RgbImage, Rgba,
    RgbaImage,
};
use rembg_core::error::RembgError;
use rembg_core::image_ops::{
    encode_png, extract_alpha, load_image, load_image_no_orientation, prepare_model_image,
    resize_mask_bilinear, resize_mask_lanczos, resize_mask_nearest, resize_rgb,
    resize_rgb_bilinear, to_luma8_pillow, to_rgb8, to_rgba8,
};
use rembg_core::models::{
    OutputMode, file_matches_checksum, normalize_image, postprocess_output,
    resolve_existing_verified,
};
use rembg_core::remote::withoutbg::WithoutBgSession;
use rembg_core::session::{PredictOptions, Session, SessionOptions};
use sha2::{Digest, Sha256};

const RGB_INPUT: &[u8] = &[
    3, 7, 11, 44, 20, 40, 85, 33, 69, 126, 46, 98, 167, 59, 127, 208, 72, 156, 20, 60, 42, 61, 73,
    71, 102, 86, 100, 143, 99, 129, 184, 112, 158, 225, 125, 187, 37, 113, 73, 78, 126, 102, 119,
    139, 131, 160, 152, 160, 201, 165, 189, 242, 178, 218, 54, 166, 104, 95, 179, 133, 136, 192,
    162, 177, 205, 191, 218, 218, 220, 3, 231, 249, 71, 219, 135, 112, 232, 164, 153, 245, 193,
    194, 2, 222, 235, 15, 251, 20, 28, 24,
];

const RGB_LANCZOS_4X3: &[u8] = &[
    19, 27, 28, 79, 46, 71, 143, 63, 116, 212, 82, 156, 48, 116, 80, 106, 136, 123, 176, 173, 167,
    196, 193, 223, 77, 207, 132, 131, 219, 173, 218, 100, 231, 81, 111, 163,
];

const RGB_LANCZOS_9X4: &[u8] = &[
    2, 13, 13, 20, 19, 26, 54, 30, 50, 81, 38, 69, 107, 47, 88, 134, 55, 106, 161, 63, 125, 191,
    74, 149, 206, 80, 162, 23, 78, 51, 41, 84, 64, 75, 95, 88, 102, 104, 107, 129, 110, 125, 154,
    115, 144, 179, 124, 164, 229, 135, 185, 255, 141, 195, 45, 146, 91, 63, 152, 104, 97, 162, 128,
    124, 170, 147, 147, 187, 166, 183, 204, 183, 221, 212, 202, 151, 222, 235, 83, 228, 255, 66,
    211, 129, 84, 212, 142, 118, 236, 166, 145, 253, 185, 165, 141, 198, 209, 29, 231, 254, 46,
    255, 108, 70, 151, 0, 71, 52,
];

const RGB_LANCZOS_3X7: &[u8] = &[
    22, 10, 23, 105, 37, 82, 187, 63, 140, 31, 37, 39, 114, 64, 98, 193, 90, 156, 46, 84, 66, 128,
    110, 126, 219, 134, 182, 57, 119, 87, 140, 146, 146, 222, 172, 204, 65, 151, 108, 163, 200,
    164, 143, 247, 242, 79, 212, 133, 184, 168, 201, 114, 124, 195, 88, 254, 146, 191, 117, 227,
    139, 0, 137,
];

const RGB_BILINEAR_4X3: &[u8] = &[
    25, 35, 35, 83, 53, 76, 142, 72, 117, 200, 90, 158, 52, 118, 84, 110, 136, 125, 169, 155, 166,
    191, 173, 207, 79, 201, 133, 137, 203, 174, 196, 108, 215, 94, 110, 164,
];

const RGB_BILINEAR_9X4: &[u8] = &[
    7, 20, 19, 28, 27, 34, 55, 35, 53, 82, 44, 72, 110, 53, 92, 137, 61, 111, 164, 70, 130, 192,
    79, 150, 212, 85, 164, 27, 82, 55, 48, 89, 70, 75, 97, 89, 102, 106, 108, 130, 115, 128, 157,
    123, 147, 184, 132, 166, 212, 141, 186, 232, 147, 200, 47, 144, 91, 68, 151, 106, 95, 159, 125,
    122, 168, 144, 150, 177, 164, 177, 185, 183, 204, 194, 202, 157, 203, 222, 103, 209, 236, 67,
    206, 127, 88, 213, 142, 115, 221, 161, 142, 230, 180, 170, 143, 200, 197, 55, 219, 224, 64,
    238, 124, 73, 162, 16, 79, 80,
];

const RGB_BILINEAR_3X7: &[u8] = &[
    32, 16, 32, 106, 40, 84, 179, 63, 135, 42, 46, 50, 116, 70, 102, 189, 93, 153, 54, 84, 72, 128,
    108, 124, 201, 131, 175, 66, 122, 94, 140, 146, 146, 213, 169, 197, 78, 160, 116, 152, 184,
    168, 147, 207, 219, 90, 198, 138, 164, 167, 190, 127, 135, 195, 100, 228, 156, 174, 124, 208,
    137, 19, 150,
];

const GRAY_INPUT: &[u8] = &[
    5, 42, 79, 116, 153, 190, 227, 66, 110, 154, 198, 242, 30, 74, 127, 178, 229, 24, 75, 126, 177,
    188, 246, 48, 106, 164, 222, 24, 249, 58, 123, 188, 253, 62, 127, 54, 126, 198, 14, 86, 158,
    230,
];

const GRAY_LANCZOS_4X3: &[u8] = &[51, 133, 153, 140, 188, 134, 135, 113, 138, 118, 144, 151];

const GRAY_LANCZOS_9X4: &[u8] = &[
    20, 40, 75, 113, 159, 202, 153, 131, 174, 102, 147, 211, 174, 82, 119, 119, 102, 122, 224, 207,
    125, 76, 128, 179, 197, 128, 61, 129, 88, 132, 165, 84, 143, 126, 136, 207,
];

const GRAY_LANCZOS_3X8: &[u8] = &[
    26, 108, 212, 59, 176, 131, 134, 174, 83, 183, 91, 133, 185, 111, 142, 153, 171, 130, 124, 144,
    144, 118, 82, 169,
];

const GRAY_BILINEAR_4X3: &[u8] = &[70, 126, 155, 138, 166, 135, 134, 121, 138, 126, 141, 144];

const GRAY_BILINEAR_9X4: &[u8] = &[
    28, 55, 85, 116, 147, 177, 155, 143, 170, 113, 146, 172, 163, 91, 130, 121, 112, 126, 202, 185,
    139, 100, 124, 171, 170, 130, 75, 127, 110, 132, 150, 79, 133, 134, 145, 191,
];

const GRAY_BILINEAR_3X8: &[u8] = &[
    37, 116, 195, 79, 158, 130, 129, 152, 107, 173, 102, 134, 182, 118, 138, 156, 154, 131, 131,
    142, 142, 116, 89, 168,
];

const GRAY_NEAREST_4X3: &[u8] = &[66, 154, 242, 74, 188, 48, 164, 24, 54, 198, 86, 230];

const GRAY_NEAREST_9X4: &[u8] = &[
    5, 42, 42, 79, 116, 153, 190, 190, 227, 127, 178, 178, 229, 24, 75, 126, 126, 177, 188, 246,
    246, 48, 106, 164, 222, 222, 24, 54, 126, 126, 198, 14, 86, 158, 158, 230,
];

const GRAY_NEAREST_3X8: &[u8] = &[
    42, 116, 190, 110, 198, 30, 110, 198, 30, 178, 24, 126, 246, 106, 222, 58, 188, 62, 58, 188,
    62, 126, 14, 158,
];

const GRAY_NEAREST_13X2: &[u8] = &[
    66, 66, 110, 110, 154, 154, 198, 242, 242, 30, 30, 74, 74, 249, 249, 58, 58, 123, 123, 188,
    253, 253, 62, 62, 127, 127,
];

const LUMA_RGB_INPUT: &[u8] = &[
    255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 1, 2, 3, 10, 20, 30, 123, 45, 67, 200,
    100, 50, 17, 200, 99, 250, 250, 250, 128, 128, 128,
];

const LUMA_RGB_EXPECTED: &[u8] = &[76, 150, 29, 255, 0, 2, 18, 71, 124, 134, 250, 128];

const LUMA_RGBA_INPUT: &[u8] = &[
    255, 0, 0, 0, 0, 255, 0, 64, 0, 0, 255, 128, 10, 20, 30, 200, 200, 100, 50, 255, 17, 200, 99,
    17,
];

const LUMA_RGBA_EXPECTED: &[u8] = &[76, 150, 29, 18, 124, 134];

const LUMA_LA_INPUT: &[u8] = &[10, 0, 100, 50, 250, 255, 0, 1, 128, 128, 77, 200];

const LUMA_LA_EXPECTED: &[u8] = &[10, 100, 250, 0, 128, 77];

const LUMA_GRAY16_EXPECTED: &[u8] = &[0, 1, 254, 255, 255, 255, 255, 255];

const LUMA_RGB16_EXPECTED: &[u8] = &[76, 150, 29, 255];

const EXIF_ORIENTED_JPEG: &[u8] = &[
    255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 225, 0, 34, 69,
    120, 105, 102, 0, 0, 77, 77, 0, 42, 0, 0, 0, 8, 0, 1, 1, 18, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0,
    0, 0, 0, 255, 219, 0, 67, 0, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2, 2, 2, 4, 3, 2, 2, 2, 2, 5,
    4, 4, 3, 4, 6, 5, 6, 6, 6, 5, 6, 6, 6, 7, 9, 8, 6, 7, 9, 7, 6, 6, 8, 11, 8, 9, 10, 10, 10, 10,
    10, 6, 8, 11, 12, 11, 10, 12, 9, 10, 10, 10, 255, 219, 0, 67, 1, 2, 2, 2, 2, 2, 2, 5, 3, 3, 5,
    10, 7, 6, 7, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 255, 192, 0, 17, 8, 0, 2, 0, 4, 3, 1, 17,
    0, 2, 17, 1, 3, 17, 1, 255, 196, 0, 31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0,
    0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145,
    161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26,
    37, 38, 39, 40, 41, 42, 52, 53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85,
    86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121,
    122, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162,
    163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195,
    196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227,
    228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 196,
    0, 31, 1, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    255, 196, 0, 181, 17, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5,
    33, 49, 6, 18, 65, 81, 7, 97, 113, 19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51,
    82, 240, 21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42,
    53, 54, 55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99,
    100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133,
    134, 135, 136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166,
    167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199,
    200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232,
    233, 234, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17,
    0, 63, 0, 252, 162, 248, 243, 255, 0, 37, 95, 85, 255, 0, 182, 31, 250, 34, 58, 255, 0, 84,
    190, 132, 191, 242, 140, 89, 7, 253, 205, 127, 234, 110, 36, 253, 3, 233, 125, 255, 0, 41, 19,
    157, 255, 0, 220, 183, 254, 162, 97, 207, 255, 217,
];

fn rgb_input() -> RgbImage {
    RgbImage::from_raw(6, 5, RGB_INPUT.to_vec()).expect("RGB input dimensions")
}

fn gray_input() -> GrayImage {
    GrayImage::from_raw(7, 6, GRAY_INPUT.to_vec()).expect("gray input dimensions")
}

#[test]
fn rgb_lanczos_matches_pillow_golden() {
    let image = rgb_input();
    assert_eq!(
        resize_rgb(&image, 4, 3).as_raw().as_slice(),
        RGB_LANCZOS_4X3
    );
    // 6x5 -> 9x4 triggers Pillow's vertical-first pass order.
    assert_eq!(
        resize_rgb(&image, 9, 4).as_raw().as_slice(),
        RGB_LANCZOS_9X4
    );
    // 6x5 -> 3x7 is horizontal-first.
    assert_eq!(
        resize_rgb(&image, 3, 7).as_raw().as_slice(),
        RGB_LANCZOS_3X7
    );
    assert_eq!(resize_rgb(&image, 6, 5), image);
}

#[test]
fn rgb_bilinear_matches_pillow_golden() {
    let image = rgb_input();
    assert_eq!(
        resize_rgb_bilinear(&image, 4, 3).as_raw().as_slice(),
        RGB_BILINEAR_4X3
    );
    assert_eq!(
        resize_rgb_bilinear(&image, 9, 4).as_raw().as_slice(),
        RGB_BILINEAR_9X4
    );
    assert_eq!(
        resize_rgb_bilinear(&image, 3, 7).as_raw().as_slice(),
        RGB_BILINEAR_3X7
    );
}

#[test]
fn gray_lanczos_matches_pillow_golden() {
    let image = gray_input();
    assert_eq!(
        resize_mask_lanczos(&image, 4, 3).as_raw().as_slice(),
        GRAY_LANCZOS_4X3
    );
    assert_eq!(
        resize_mask_lanczos(&image, 9, 4).as_raw().as_slice(),
        GRAY_LANCZOS_9X4
    );
    assert_eq!(
        resize_mask_lanczos(&image, 3, 8).as_raw().as_slice(),
        GRAY_LANCZOS_3X8
    );
    assert_eq!(resize_mask_lanczos(&image, 7, 6), image);
}

#[test]
fn gray_bilinear_matches_pillow_golden() {
    let image = gray_input();
    assert_eq!(
        resize_mask_bilinear(&image, 4, 3).as_raw().as_slice(),
        GRAY_BILINEAR_4X3
    );
    assert_eq!(
        resize_mask_bilinear(&image, 9, 4).as_raw().as_slice(),
        GRAY_BILINEAR_9X4
    );
    assert_eq!(
        resize_mask_bilinear(&image, 3, 8).as_raw().as_slice(),
        GRAY_BILINEAR_3X8
    );
}

#[test]
fn gray_nearest_matches_pillow_golden() {
    let image = gray_input();
    assert_eq!(
        resize_mask_nearest(&image, 4, 3).as_raw().as_slice(),
        GRAY_NEAREST_4X3
    );
    assert_eq!(
        resize_mask_nearest(&image, 9, 4).as_raw().as_slice(),
        GRAY_NEAREST_9X4
    );
    assert_eq!(
        resize_mask_nearest(&image, 3, 8).as_raw().as_slice(),
        GRAY_NEAREST_3X8
    );
    assert_eq!(
        resize_mask_nearest(&image, 13, 2).as_raw().as_slice(),
        GRAY_NEAREST_13X2
    );
}

#[test]
fn to_luma8_pillow_matches_pillow_conversions() {
    let rgb = DynamicImage::ImageRgb8(
        RgbImage::from_raw(4, 3, LUMA_RGB_INPUT.to_vec()).expect("RGB luma input"),
    );
    assert_eq!(to_luma8_pillow(&rgb).as_raw().as_slice(), LUMA_RGB_EXPECTED);

    let rgba = DynamicImage::ImageRgba8(
        RgbaImage::from_raw(3, 2, LUMA_RGBA_INPUT.to_vec()).expect("RGBA luma input"),
    );
    assert_eq!(
        to_luma8_pillow(&rgba).as_raw().as_slice(),
        LUMA_RGBA_EXPECTED
    );

    let la = DynamicImage::ImageLumaA8(
        GrayAlphaImage::from_raw(3, 2, LUMA_LA_INPUT.to_vec()).expect("LA luma input"),
    );
    assert_eq!(to_luma8_pillow(&la).as_raw().as_slice(), LUMA_LA_EXPECTED);

    let luma = DynamicImage::ImageLuma8(
        GrayImage::from_raw(3, 2, LUMA_LA_EXPECTED.to_vec()).expect("L input"),
    );
    assert_eq!(to_luma8_pillow(&luma).as_raw().as_slice(), LUMA_LA_EXPECTED);

    let gray16 = ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(
        8,
        1,
        vec![0, 1, 254, 255, 256, 300, 65535, 1000],
    )
    .expect("16-bit gray input");
    assert_eq!(
        to_luma8_pillow(&DynamicImage::ImageLuma16(gray16))
            .as_raw()
            .as_slice(),
        LUMA_GRAY16_EXPECTED
    );

    let rgb16 = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(
        4,
        1,
        vec![65535, 0, 0, 0, 65535, 0, 0, 0, 65535, 65535, 65535, 65535],
    )
    .expect("16-bit RGB input");
    assert_eq!(
        to_luma8_pillow(&DynamicImage::ImageRgb16(rgb16))
            .as_raw()
            .as_slice(),
        LUMA_RGB16_EXPECTED
    );
}

fn tensor_sha256(tensor: &[f32]) -> String {
    let bytes: Vec<u8> = tensor
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    hex::encode(Sha256::digest(&bytes))
}

#[test]
fn normalize_image_matches_numpy_f64_lookup_golden() {
    // Generated offline with NumPy using Python rembg's f64 constants:
    //   levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
    //   lookup = ((levels - mean[c]) / std[c]).astype(np.float32)
    // Input pixels: R=x, G=255-x, B=(x*73+11)%256 for x in 0..256.
    let mean = [0.485_f64, 0.456, 0.406];
    let std = [0.229_f64, 0.224, 0.225];
    let mut image = RgbImage::new(256, 1);
    for x in 0..256u32 {
        let b = ((x * 73 + 11) % 256) as u8;
        image.put_pixel(x, 0, Rgb([x as u8, (255 - x) as u8, b]));
    }
    let tensor = normalize_image(&DynamicImage::ImageRgb8(image.clone()), mean, std, 256, 1);
    assert_eq!(tensor.len(), 3 * 256);
    assert_eq!(
        tensor_sha256(&tensor),
        "6ce196ef3995f86c25cbf3c56cf695cca4fe688a9848c8058490caa16c765bb8"
    );
    // These entries differ by 1 ULP from the old f32-promoted constants.
    assert_eq!(tensor[6].to_bits(), 0xc000_f84e);
    assert_eq!(tensor[256 + 255].to_bits(), 0xc002_4925);

    // Peak 127: levels are still value / 127.0 as in BaseSession.normalize.
    let mut image = RgbImage::new(256, 1);
    for x in 0..256u32 {
        let r = (x % 128) as u8;
        let g = ((255 - x) % 128) as u8;
        let b = (((x * 73 + 11) % 256) % 128) as u8;
        image.put_pixel(x, 0, Rgb([r, g, b]));
    }
    let tensor = normalize_image(&DynamicImage::ImageRgb8(image), mean, std, 256, 1);
    assert_eq!(
        tensor_sha256(&tensor),
        "9eaf7b97a510afd7a3d6435033e97189cd3cc118ac17251046c21c4f0e6ad2fd"
    );
}

#[test]
fn sixteen_bit_conversions_use_high_bytes_like_pillow() {
    const VALUES: [u16; 8] = [0, 255, 256, 257, 32_768, 40_000, 65_280, 65_535];
    const HIGH: [u8; 8] = [0, 0, 1, 1, 128, 156, 255, 255];

    let luma16 =
        ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(8, 1, VALUES.to_vec()).expect("Luma16 input");
    let luma16 = DynamicImage::ImageLuma16(luma16);
    let expected_rgb: Vec<[u8; 3]> = HIGH.iter().map(|&v| [v, v, v]).collect();
    assert_eq!(
        to_rgb8(&luma16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_rgb
    );
    assert_eq!(
        to_rgba8(&luma16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        HIGH.iter().map(|&v| [v, v, v, 255]).collect::<Vec<_>>()
    );
    assert!(extract_alpha(&luma16).as_raw().iter().all(|&v| v == 255));
    match prepare_model_image(&luma16) {
        DynamicImage::ImageLuma8(gray) => assert_eq!(gray.as_raw().as_slice(), HIGH),
        other => panic!("expected Luma8, got {other:?}"),
    }

    let la16 = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_fn(8, 1, |x, _| {
        LumaA([VALUES[x as usize], VALUES[7 - x as usize]])
    });
    let la16 = DynamicImage::ImageLumaA16(la16);
    let expected_la_rgb: Vec<[u8; 3]> = HIGH.iter().map(|&v| [v, v, v]).collect();
    assert_eq!(
        to_rgb8(&la16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_la_rgb
    );
    let expected_la_rgba: Vec<[u8; 4]> = (0..8)
        .map(|x| {
            let g = HIGH[x];
            let a = HIGH[7 - x];
            [g, g, g, a]
        })
        .collect();
    assert_eq!(
        to_rgba8(&la16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_la_rgba
    );
    let expected_alpha: Vec<u8> = (0..8).map(|x| HIGH[7 - x]).collect();
    assert_eq!(extract_alpha(&la16).as_raw().as_slice(), expected_alpha);
    match prepare_model_image(&la16) {
        DynamicImage::ImageLumaA8(la) => {
            let raw: Vec<u8> = (0..8).flat_map(|x| [HIGH[x], HIGH[7 - x]]).collect();
            assert_eq!(la.as_raw().as_slice(), raw.as_slice());
        }
        other => panic!("expected LumaA8, got {other:?}"),
    }

    let rgb16 = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_fn(8, 1, |x, _| {
        let i = x as usize;
        Rgb([VALUES[i], VALUES[(i + 1) % 8], VALUES[(i + 2) % 8]])
    });
    let rgb16 = DynamicImage::ImageRgb16(rgb16);
    let expected_rgb16_rgb: Vec<[u8; 3]> = (0..8)
        .map(|i| {
            let i = i as usize;
            [HIGH[i], HIGH[(i + 1) % 8], HIGH[(i + 2) % 8]]
        })
        .collect();
    assert_eq!(
        to_rgb8(&rgb16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_rgb16_rgb
    );
    let expected_rgb16_rgba: Vec<[u8; 4]> = expected_rgb16_rgb
        .iter()
        .map(|&[r, g, b]| [r, g, b, 255])
        .collect();
    assert_eq!(
        to_rgba8(&rgb16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_rgb16_rgba
    );
    assert!(extract_alpha(&rgb16).as_raw().iter().all(|&v| v == 255));
    match prepare_model_image(&rgb16) {
        DynamicImage::ImageRgb8(rgb) => assert_eq!(
            rgb.pixels().map(|p| p.0).collect::<Vec<_>>(),
            expected_rgb16_rgb
        ),
        other => panic!("expected Rgb8, got {other:?}"),
    }

    let rgba16 = ImageBuffer::<Rgba<u16>, Vec<u16>>::from_fn(8, 1, |x, _| {
        let i = x as usize;
        Rgba([
            VALUES[i],
            VALUES[(i + 1) % 8],
            VALUES[(i + 2) % 8],
            VALUES[(i + 3) % 8],
        ])
    });
    let rgba16 = DynamicImage::ImageRgba16(rgba16);
    let expected_rgba16: Vec<[u8; 4]> = (0..8)
        .map(|i| {
            let i = i as usize;
            [
                HIGH[i],
                HIGH[(i + 1) % 8],
                HIGH[(i + 2) % 8],
                HIGH[(i + 3) % 8],
            ]
        })
        .collect();
    assert_eq!(
        to_rgba8(&rgba16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_rgba16
    );
    assert_eq!(
        to_rgb8(&rgba16).pixels().map(|p| p.0).collect::<Vec<_>>(),
        expected_rgba16
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<_>>()
    );
    let expected_rgba16_alpha: Vec<u8> = (0..8).map(|i| HIGH[(i + 3) % 8]).collect();
    assert_eq!(
        extract_alpha(&rgba16).as_raw().as_slice(),
        expected_rgba16_alpha
    );
    match prepare_model_image(&rgba16) {
        DynamicImage::ImageRgba8(rgba) => assert_eq!(
            rgba.pixels().map(|p| p.0).collect::<Vec<_>>(),
            expected_rgba16
        ),
        other => panic!("expected Rgba8, got {other:?}"),
    }

    // PNG round-trips preserve the high-byte conversion for 16-bit RGB/RGBA/LA.
    let rgb_png = encode_png(&DynamicImage::ImageRgb16(
        ImageBuffer::from_raw(2, 1, vec![0, 255, 257, 40_000, 65_280, 65_535])
            .expect("RGB16 PNG input"),
    ))
    .expect("encode RGB16 PNG");
    let decoded = load_image(&rgb_png).expect("decode RGB16 PNG");
    assert_eq!(
        to_rgb8(&decoded).pixels().map(|p| p.0).collect::<Vec<_>>(),
        vec![[0, 0, 1], [156, 255, 255]]
    );
    let rgba_png = encode_png(&DynamicImage::ImageRgba16(
        ImageBuffer::from_raw(2, 1, vec![0, 255, 257, 65_280, 40_000, 65_280, 65_535, 255])
            .expect("RGBA16 PNG input"),
    ))
    .expect("encode RGBA16 PNG");
    let decoded = load_image(&rgba_png).expect("decode RGBA16 PNG");
    assert_eq!(
        to_rgba8(&decoded).pixels().map(|p| p.0).collect::<Vec<_>>(),
        vec![[0, 0, 1, 255], [156, 255, 255, 0]]
    );
    let la_png = encode_png(&DynamicImage::ImageLumaA16(
        ImageBuffer::from_raw(2, 1, vec![0, 65_280, 40_000, 255]).expect("LA16 PNG input"),
    ))
    .expect("encode LA16 PNG");
    let decoded = load_image(&la_png).expect("decode LA16 PNG");
    assert_eq!(
        to_rgba8(&decoded).pixels().map(|p| p.0).collect::<Vec<_>>(),
        vec![[0, 0, 0, 255], [156, 156, 156, 0]]
    );
    assert_eq!(extract_alpha(&decoded).as_raw().as_slice(), &[255u8, 0][..]);
}

#[test]
fn load_image_no_orientation_keeps_exif_jpeg_unrotated() {
    let oriented = load_image(EXIF_ORIENTED_JPEG).expect("decode with orientation");
    assert_eq!((oriented.width(), oriented.height()), (2, 4));
    let oriented_rgb = oriented.to_rgb8();
    assert!(oriented_rgb.get_pixel(0, 0)[0] > 150);
    assert!(oriented_rgb.get_pixel(0, 3)[2] > 150);

    let raw = load_image_no_orientation(EXIF_ORIENTED_JPEG).expect("decode raw");
    assert_eq!((raw.width(), raw.height()), (4, 2));
    let raw_rgb = raw.to_rgb8();
    assert!(raw_rgb.get_pixel(0, 0)[0] > 150);
    assert!(raw_rgb.get_pixel(0, 0)[2] < 100);
    assert!(raw_rgb.get_pixel(3, 1)[2] > 150);
    assert!(raw_rgb.get_pixel(3, 1)[0] < 100);
}

#[test]
fn postprocess_sigmoid_minmax_matches_numpy_extremes_and_nan() {
    let predict = PredictOptions::default();
    let cases: [(&[f32], &[u8]); 9] = [
        (&[-100.0, -80.0, -100.0, -80.0], &[0, 255, 0, 255]),
        (&[-100.0, -90.0, -100.0, -90.0], &[0, 0, 0, 0]),
        (&[1.0, 1.0, 1.0, 1.0], &[0, 0, 0, 0]),
        (&[1.0, f32::NAN, 2.0, 3.0], &[0, 0, 0, 0]),
        (&[1.0, f32::INFINITY, 2.0, 3.0], &[0, 255, 141, 210]),
        (&[1.0, f32::NEG_INFINITY, 2.0, 3.0], &[195, 0, 235, 255]),
        (
            &[f32::NEG_INFINITY, f32::INFINITY, 0.0, 1.0],
            &[0, 255, 127, 186],
        ),
        (&[0.0, 1e-30, 0.0, 1e-30], &[0, 0, 0, 0]),
        (&[1.0, 1.0 + 1e-6, 1.0, 1.0 + 1e-6], &[0, 255, 0, 255]),
    ];
    for (logits, expected) in cases {
        let masks = postprocess_output(OutputMode::SigmoidMinMax, logits, 2, 2, 2, &predict)
            .expect("sigmoid postprocess");
        assert_eq!(masks[0].as_raw().as_slice(), expected, "logits {logits:?}");
    }
}

#[test]
fn postprocess_minmax_clip_and_nan_match_numpy() {
    let predict = PredictOptions::default();
    let finite = [-2.0f32, 0.0, 1.0, 5.0];
    for clip in [false, true] {
        let masks = postprocess_output(OutputMode::MinMax { clip }, &finite, 2, 2, 2, &predict)
            .expect("minmax postprocess");
        assert_eq!(masks[0].as_raw().as_slice(), &[0, 72, 109, 255]);
    }

    for output in [
        vec![3.0f32; 4],
        vec![1.0, f32::NAN, 2.0, 3.0],
        vec![1.0, f32::INFINITY, 2.0, 3.0],
        vec![1.0, f32::NEG_INFINITY, 2.0, 3.0],
        vec![f32::NEG_INFINITY, f32::INFINITY, 0.0, 1.0],
    ] {
        for clip in [false, true] {
            let masks = postprocess_output(OutputMode::MinMax { clip }, &output, 2, 2, 2, &predict)
                .expect("minmax postprocess");
            assert_eq!(
                masks[0].as_raw().as_slice(),
                &[0, 0, 0, 0],
                "output {output:?} clip {clip}"
            );
        }
    }

    for clip in [false, true] {
        let masks = postprocess_output(
            OutputMode::MinMax { clip },
            &[0.0, 1e-30, 0.0, 1e-30],
            2,
            2,
            2,
            &predict,
        )
        .expect("tiny-range minmax");
        assert_eq!(masks[0].as_raw().as_slice(), &[0, 255, 0, 255]);
    }
}

#[test]
fn postprocess_clip01_handles_nan_and_infinities() {
    let predict = PredictOptions::default();
    let cases: [(&[f32], &[u8]); 3] = [
        (&[0.0, f32::NAN, 0.5, 1.0], &[0, 0, 127, 255]),
        (
            &[0.0, f32::INFINITY, f32::NEG_INFINITY, 0.5],
            &[0, 255, 0, 127],
        ),
        (&[-1.0, 0.0, 0.5, 2.0], &[0, 0, 127, 255]),
    ];
    for (values, expected) in cases {
        let masks = postprocess_output(OutputMode::Clip01, values, 2, 2, 2, &predict)
            .expect("clip01 postprocess");
        assert_eq!(masks[0].as_raw().as_slice(), expected);
    }
}

#[test]
fn cloth_seg_argmax_handles_nan_and_ties_like_numpy() {
    // Class-major 4 x 4 plane for a 2x2 image. Pixels are:
    // [0, NaN, 1, 2] -> label 1 (first NaN)
    // [NaN, 5, 0, 0] -> label 0 (first NaN)
    // [0, 1, 2, 3]   -> label 3
    // [0, 4, 4, 1]   -> label 1 (first maximum)
    let output = [
        0.0,
        f32::NAN,
        0.0,
        0.0,
        f32::NAN,
        5.0,
        1.0,
        4.0,
        1.0,
        0.0,
        2.0,
        4.0,
        2.0,
        0.0,
        3.0,
        1.0,
    ];
    let masks = postprocess_output(
        OutputMode::ClothSeg,
        &output,
        2,
        2,
        2,
        &PredictOptions::default(),
    )
    .expect("cloth postprocess");
    assert_eq!(masks.len(), 3);
    assert_eq!(masks[0].as_raw().as_slice(), &[255, 0, 0, 255]);
    assert_eq!(masks[1].as_raw().as_slice(), &[0, 0, 0, 0]);
    assert_eq!(masks[2].as_raw().as_slice(), &[0, 0, 255, 0]);
}

fn spawn_response(content_type: &'static str, body: Vec<u8>) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind local server");
    let addr = listener.local_addr().expect("local addr");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept request");
        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            match stream.read(&mut chunk) {
                Ok(0) => break None,
                Ok(read) => {
                    buffer.extend_from_slice(&chunk[..read]);
                    if let Some(position) =
                        buffer.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        break Some(position + 4);
                    }
                }
                Err(_) => break None,
            }
        };
        if let Some(end) = header_end {
            let headers = String::from_utf8_lossy(&buffer[..end]);
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        value.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while buffer.len() < end + content_length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                }
            }
        }
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(&body);
        let _ = stream.flush();
    });
    (format!("http://{addr}"), handle)
}

fn remote_session(api_url: &str) -> WithoutBgSession {
    let options = SessionOptions {
        api_key: Some("sk_test".into()),
        timeout: Some(10.0),
        ..SessionOptions::default()
    };
    WithoutBgSession::new(&options)
        .expect("withoutbg session")
        .with_api_url(api_url)
}

#[test]
fn withoutbg_response_uses_pillow_luma_conversion() {
    let mask = DynamicImage::ImageRgb8(
        RgbImage::from_raw(4, 3, LUMA_RGB_INPUT.to_vec()).expect("mask dimensions"),
    );
    let body = encode_png(&mask).expect("encode mask png");
    let (base, handle) = spawn_response("image/png", body);
    let session = remote_session(&format!("{base}/alpha"));
    let input = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 3, Rgb([1, 2, 3])));
    let masks = session
        .predict(&input, &PredictOptions::default())
        .expect("withoutbg predict");
    handle.join().expect("server thread");
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (4, 3));
    assert_eq!(masks[0].as_raw().as_slice(), LUMA_RGB_EXPECTED);
}

#[test]
fn withoutbg_response_does_not_apply_exif_orientation() {
    let (base, handle) = spawn_response("image/jpeg", EXIF_ORIENTED_JPEG.to_vec());
    let session = remote_session(&format!("{base}/alpha"));
    let input = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 2, Rgb([0, 0, 0])));
    let masks = session
        .predict(&input, &PredictOptions::default())
        .expect("withoutbg predict");
    handle.join().expect("server thread");
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (4, 2));
    let raw = masks[0].as_raw();
    for y in 0..2usize {
        let left = raw[y * 4];
        let right = raw[y * 4 + 3];
        assert!(
            left > right + 30,
            "row {y}: expected red left brighter than blue right, got {left} vs {right}"
        );
    }
}

const CHECKSUM_CONTENT: &[u8] = b"verified model payload";
const CHECKSUM_MD5: &str = "md5:69f52ac3d393308239150e83a1c27c3e";
const CHECKSUM_SHA256: &str =
    "sha256:1d8fe724b30b9c9179845ea1fd1cc2e095dd718085bd55e2155a580b41c8dfe5";

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn file_matches_checksum_supports_md5_and_sha256() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.onnx");
    std::fs::write(&path, CHECKSUM_CONTENT).expect("write model");
    assert!(file_matches_checksum(&path, CHECKSUM_MD5).expect("md5 check"));
    assert!(file_matches_checksum(&path, CHECKSUM_SHA256).expect("sha256 check"));

    std::fs::write(&path, b"tampered").expect("tamper model");
    assert!(!file_matches_checksum(&path, CHECKSUM_MD5).expect("md5 mismatch"));
    assert!(!file_matches_checksum(&path, CHECKSUM_SHA256).expect("sha256 mismatch"));

    assert!(matches!(
        file_matches_checksum(&path, "nope:abc"),
        Err(RembgError::UnsupportedHash(_))
    ));
    assert!(matches!(
        file_matches_checksum(&path, "md5:xyz"),
        Err(RembgError::InvalidInput(_))
    ));
}

#[test]
fn resolve_existing_verified_rejects_tampered_model_and_vitmatte_files() {
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let model_dir = home.join("models").join("u2net");
    let vitmatte_dir = home.join("models").join("vitmatte");
    std::fs::create_dir_all(&model_dir).expect("model dir");
    std::fs::create_dir_all(&vitmatte_dir).expect("vitmatte dir");
    let model_path = model_dir.join("u2net.onnx");
    let vitmatte_path = vitmatte_dir.join("vitmatte-small-distinctions-646.onnx");
    std::fs::write(&model_path, CHECKSUM_CONTENT).expect("write model");
    std::fs::write(&vitmatte_path, CHECKSUM_CONTENT).expect("write vitmatte");

    let home_os = home.as_os_str().to_owned();
    temp_env::with_vars(
        [
            ("REMBG_HOME", Some(home_os.as_os_str())),
            ("U2NET_HOME", Some(OsStr::new(""))),
            ("XDG_DATA_HOME", Some(OsStr::new(""))),
            ("MODEL_CHECKSUM_DISABLED", None),
        ],
        || {
            assert_eq!(
                resolve_existing_verified("u2net", "u2net.onnx", Some(CHECKSUM_MD5))
                    .expect("verify model"),
                Some(model_path.clone())
            );
            assert_eq!(
                resolve_existing_verified(
                    "vitmatte",
                    "vitmatte-small-distinctions-646.onnx",
                    Some(CHECKSUM_SHA256)
                )
                .expect("verify vitmatte"),
                Some(vitmatte_path.clone())
            );

            std::fs::write(&model_path, b"tampered model").expect("tamper model");
            std::fs::write(&vitmatte_path, b"tampered vitmatte").expect("tamper vitmatte");
            assert_eq!(
                resolve_existing_verified("u2net", "u2net.onnx", Some(CHECKSUM_MD5))
                    .expect("verify tampered model"),
                None
            );
            assert_eq!(
                resolve_existing_verified(
                    "vitmatte",
                    "vitmatte-small-distinctions-646.onnx",
                    Some(CHECKSUM_SHA256)
                )
                .expect("verify tampered vitmatte"),
                None
            );

            // Disabled verification (checksum None) preserves the legacy
            // behavior of returning any existing file.
            assert_eq!(
                resolve_existing_verified("u2net", "u2net.onnx", None).expect("disabled"),
                Some(model_path.clone())
            );
        },
    );
}
