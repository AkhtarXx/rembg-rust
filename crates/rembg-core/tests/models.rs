use image::{DynamicImage, GrayImage, Rgb, RgbImage};
use rembg_core::RembgError;
use rembg_core::models::{
    MODEL_NAMES, ModelSpec, OnnxSession, OutputMode, download_model, downloadable_model_names,
    model_has_usage_cost, model_is_local, model_names, model_requires_credentials, model_spec,
    new_session, no_credentials_model_names, normalize_image, postprocess_output,
};
use rembg_core::onnx::provider_fallback_warning;
use rembg_core::session::{PredictOptions, Session, SessionOptions};

const BASE_URL: &str = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/";
const IMAGENET_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f64; 3] = [0.229, 0.224, 0.225];
const HALF_MEAN: [f64; 3] = [0.5, 0.5, 0.5];
const UNIT_STD: [f64; 3] = [1.0, 1.0, 1.0];

const EXPECTED_NAMES: &[&str] = &[
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-general-fp16",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "birefnet-cod",
    "birefnet-massive",
    "birefnet-dynamic",
    "isnet-anime",
    "dis_custom",
    "isnet-general-use",
    "sam",
    "silueta",
    "u2net_cloth_seg",
    "u2net_custom",
    "u2net_human_seg",
    "u2net",
    "u2netp",
    "bria-rmbg",
    "ben3",
    "ben_custom",
    "withoutbg",
    "atlascloud",
];

// Port of tests/test_normalize.py.
#[test]
fn normalize_matches_per_pixel_arithmetic() {
    let mean = IMAGENET_MEAN;
    let std = IMAGENET_STD;
    let pixels: Vec<u8> = (0..256).map(|value| value as u8).collect();

    for peak in [0u8, 127, 255] {
        let mut image = RgbImage::new(32, 8);
        for y in 0..8usize {
            for x in 0..32usize {
                let r = pixels[y * 32 + x].min(peak);
                let g = pixels[(7 - y) * 32 + x].min(peak);
                let b = pixels[y * 32 + (31 - x)].min(peak);
                image.put_pixel(x as u32, y as u32, Rgb([r, g, b]));
            }
        }

        let actual = normalize_image(&DynamicImage::ImageRgb8(image.clone()), mean, std, 32, 8);
        assert_eq!(actual.len(), 3 * 8 * 32);

        let denom = f64::from(peak).max(1e-6);
        let mut expected = Vec::with_capacity(3 * 8 * 32);
        for c in 0..3 {
            for y in 0..8usize {
                for x in 0..32usize {
                    let value = f64::from(image.get_pixel(x as u32, y as u32).0[c]);
                    let normalized = ((value / denom - mean[c]) / std[c]) as f32;
                    expected.push(normalized);
                }
            }
        }

        assert_eq!(actual, expected, "peak {peak}");
    }
}

#[test]
fn registry_names_and_flags() {
    assert_eq!(MODEL_NAMES, EXPECTED_NAMES);
    assert_eq!(model_names(), EXPECTED_NAMES);

    for &name in EXPECTED_NAMES {
        let remote = matches!(name, "withoutbg" | "atlascloud");
        assert_eq!(model_requires_credentials(name), remote, "{name}");
        assert_eq!(model_has_usage_cost(name), remote, "{name}");
        assert_eq!(model_is_local(name), !remote, "{name}");
    }

    assert!(!model_requires_credentials("unknown"));
    assert!(!model_has_usage_cost("unknown"));
    assert!(!model_is_local("unknown"));

    let no_credentials = no_credentials_model_names();
    let expected_no_credentials: Vec<&str> = EXPECTED_NAMES
        .iter()
        .copied()
        .filter(|name| !matches!(*name, "withoutbg" | "atlascloud"))
        .collect();
    assert_eq!(no_credentials, expected_no_credentials);

    let downloadable = downloadable_model_names();
    let expected_local: Vec<&str> = EXPECTED_NAMES
        .iter()
        .copied()
        .filter(|name| model_is_local(name))
        .collect();
    assert_eq!(downloadable, expected_local);
    assert!(downloadable.contains(&"sam"));
    assert!(downloadable.contains(&"birefnet-general-fp16"));
    assert!(!downloadable.contains(&"withoutbg"));
    assert!(!downloadable.contains(&"atlascloud"));

    assert!(model_spec("bria-rmbg").is_some());
    assert!(MODEL_NAMES.contains(&"bria-rmbg"));
}

struct ExpectedSpec {
    name: &'static str,
    filename: &'static str,
    checksum: &'static str,
    input_size: u32,
    mean: [f64; 3],
    std: [f64; 3],
    output: OutputMode,
}

#[test]
fn specs_match_python_registry() {
    let expected = [
        ExpectedSpec {
            name: "u2net",
            filename: "u2net.onnx",
            checksum: "md5:60024c5c889badc19c04ad937298a77b",
            input_size: 320,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::MinMax { clip: true },
        },
        ExpectedSpec {
            name: "u2netp",
            filename: "u2netp.onnx",
            checksum: "md5:8e83ca70e441ab06c318d82300c84806",
            input_size: 320,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::MinMax { clip: false },
        },
        ExpectedSpec {
            name: "u2net_human_seg",
            filename: "u2net_human_seg.onnx",
            checksum: "md5:c09ddc2e0104f800e3e1bb4652583d1f",
            input_size: 320,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::MinMax { clip: false },
        },
        ExpectedSpec {
            name: "silueta",
            filename: "silueta.onnx",
            checksum: "md5:55e59e0d8062d2f5d013f4725ee84782",
            input_size: 320,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::MinMax { clip: false },
        },
        ExpectedSpec {
            name: "isnet-general-use",
            filename: "isnet-general-use.onnx",
            checksum: "md5:fc16ebd8b0c10d971d3513d564d01e29",
            input_size: 1024,
            mean: HALF_MEAN,
            std: UNIT_STD,
            output: OutputMode::MinMax { clip: false },
        },
        ExpectedSpec {
            name: "isnet-anime",
            filename: "isnet-anime.onnx",
            checksum: "md5:6f184e756bb3bd901c8849220a83e38e",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: UNIT_STD,
            output: OutputMode::MinMax { clip: false },
        },
        ExpectedSpec {
            name: "u2net_cloth_seg",
            filename: "u2net_cloth_seg.onnx",
            checksum: "md5:2434d1f3cb744e0e49386c906e5a08bb",
            input_size: 768,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::ClothSeg,
        },
        ExpectedSpec {
            name: "birefnet-general",
            filename: "birefnet-general.onnx",
            checksum: "md5:7a35a0141cbbc80de11d9c9a28f52697",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-general-lite",
            filename: "birefnet-general-lite.onnx",
            checksum: "md5:4fab47adc4ff364be1713e97b7e66334",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-portrait",
            filename: "birefnet-portrait.onnx",
            checksum: "md5:c3a64a6abf20250d090cd055f12a3b67",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-dis",
            filename: "birefnet-dis.onnx",
            checksum: "md5:2d4d44102b446f33a4ebb2e56c051f2b",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-hrsod",
            filename: "birefnet-hrsod.onnx",
            checksum: "md5:c017ade5de8a50ff0fd74d790d268dda",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-cod",
            filename: "birefnet-cod.onnx",
            checksum: "md5:f6d0d21ca89d287f17e7afe9f5fd3b45",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-massive",
            filename: "birefnet-massive.onnx",
            checksum: "md5:33e726a2136a3d59eb0fdf613e31e3e9",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "birefnet-dynamic",
            filename: "birefnet-dynamic.onnx",
            checksum: "md5:4f9c4b2d2e16fe1788f98184e7f43d2b",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::SigmoidMinMax,
        },
        ExpectedSpec {
            name: "ben3",
            filename: "ben3.onnx",
            checksum: "sha256:798ff57f5cd8eef08eb8475f663369644ace44af14e2f3f261146e2322379af2",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::Clip01,
        },
        ExpectedSpec {
            name: "bria-rmbg",
            filename: "bria-rmbg.onnx",
            checksum: "sha256:5b486f08200f513f460da46dd701db5fbb47d79b4be4b708a19444bcd4e79958",
            input_size: 1024,
            mean: IMAGENET_MEAN,
            std: IMAGENET_STD,
            output: OutputMode::MinMax { clip: false },
        },
    ];

    for item in expected {
        let spec = model_spec(item.name).unwrap_or_else(|| panic!("missing {}", item.name));
        assert_eq!(spec.name, item.name);
        assert_eq!(spec.filename, item.filename, "{}", item.name);
        assert_eq!(spec.checksum, Some(item.checksum), "{}", item.name);
        assert_eq!(spec.input_size, item.input_size, "{}", item.name);
        assert_eq!(spec.mean, item.mean, "{}", item.name);
        assert_eq!(spec.std, item.std, "{}", item.name);
        assert_eq!(spec.output, item.output, "{}", item.name);
        assert!(!spec.requires_model_path, "{}", item.name);
        let url_filename = match item.name {
            "birefnet-general" => "BiRefNet-general-epoch_244.onnx",
            "birefnet-general-lite" => "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
            "birefnet-portrait" => "BiRefNet-portrait-epoch_150.onnx",
            "birefnet-dis" => "BiRefNet-DIS-epoch_590.onnx",
            "birefnet-hrsod" => "BiRefNet-HRSOD_DHU-epoch_115.onnx",
            "birefnet-cod" => "BiRefNet-COD-epoch_125.onnx",
            "birefnet-massive" => "BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.onnx",
            "birefnet-dynamic" => "BiRefNet_dynamic-1024x1024.onnx",
            "bria-rmbg" => "bria-rmbg-2.0.onnx",
            _ => item.filename,
        };
        let expected_url = format!("{BASE_URL}{url_filename}");
        assert_eq!(spec.url, Some(expected_url.as_str()), "{}", item.name);

        let checksum = spec.checksum.expect("regular models have a checksum");
        if let Some(digest) = checksum.strip_prefix("md5:") {
            assert_eq!(digest.len(), 32, "{}", item.name);
            assert!(
                digest
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "{}",
                item.name
            );
        } else if let Some(digest) = checksum.strip_prefix("sha256:") {
            assert_eq!(digest.len(), 64, "{}", item.name);
            assert!(
                digest
                    .chars()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "{}",
                item.name
            );
        } else {
            panic!("invalid checksum prefix for {}: {checksum}", item.name);
        }
    }

    let customs = [
        (
            "u2net_custom",
            "u2net_custom.onnx",
            320,
            IMAGENET_MEAN,
            IMAGENET_STD,
        ),
        ("dis_custom", "dis_custom.onnx", 1024, HALF_MEAN, UNIT_STD),
        ("ben_custom", "ben_custom.onnx", 1024, HALF_MEAN, UNIT_STD),
    ];
    for (name, filename, input_size, mean, std) in customs {
        let spec = model_spec(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(spec.name, name);
        assert_eq!(spec.filename, filename);
        assert_eq!(spec.url, None);
        assert_eq!(spec.checksum, None);
        assert_eq!(spec.input_size, input_size);
        assert_eq!(spec.mean, mean);
        assert_eq!(spec.std, std);
        assert_eq!(spec.output, OutputMode::MinMax { clip: false });
        assert!(spec.requires_model_path);
    }

    for name in [
        "birefnet-general-fp16",
        "sam",
        "withoutbg",
        "atlascloud",
        "unknown",
    ] {
        assert!(model_spec(name).is_none(), "{name}");
    }
}

#[test]
fn unknown_models_and_remote_download_dispatch() {
    let options = SessionOptions::default();

    let error = download_model("unknown", &options).err().unwrap();
    assert!(matches!(error, RembgError::UnsupportedModel(name) if name == "unknown"));

    let error = new_session("unknown", &options).err().unwrap();
    assert!(matches!(error, RembgError::UnsupportedModel(name) if name == "unknown"));

    assert_eq!(
        download_model("withoutbg", &options).unwrap(),
        std::path::PathBuf::new()
    );
    assert_eq!(
        download_model("atlascloud", &options).unwrap(),
        std::path::PathBuf::new()
    );
}

#[test]
fn postprocess_minmax_normalizes() {
    let output = [1.0f32, 2.0, 3.0, 4.0];
    let masks = postprocess_output(
        OutputMode::MinMax { clip: false },
        &output,
        2,
        2,
        2,
        &PredictOptions::default(),
    )
    .unwrap();
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (2, 2));
    assert_eq!(masks[0].as_raw().as_slice(), &[0u8, 85, 170, 255]);

    let masks = postprocess_output(
        OutputMode::MinMax { clip: true },
        &output,
        2,
        2,
        2,
        &PredictOptions::default(),
    )
    .unwrap();
    assert_eq!(masks[0].as_raw().as_slice(), &[0u8, 85, 170, 255]);
}

#[test]
fn postprocess_constant_output_is_all_zeros() {
    for mode in [
        OutputMode::MinMax { clip: false },
        OutputMode::MinMax { clip: true },
        OutputMode::SigmoidMinMax,
    ] {
        let output = [5.0f32; 4];
        let masks = postprocess_output(mode, &output, 2, 2, 2, &PredictOptions::default()).unwrap();
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].as_raw().as_slice(), &[0u8, 0, 0, 0]);
    }
}

#[test]
fn postprocess_sigmoid_minmax_matches_stable_sigmoid() {
    let logits = [-3.0f32, -1.0, 1.0, 3.0];
    let masks = postprocess_output(
        OutputMode::SigmoidMinMax,
        &logits,
        2,
        2,
        2,
        &PredictOptions::default(),
    )
    .unwrap();

    let sigmoid: Vec<f32> = logits
        .iter()
        .map(|&value| {
            if value >= 0.0 {
                1.0 / (1.0 + (-value).exp())
            } else {
                let exp = value.exp();
                exp / (1.0 + exp)
            }
        })
        .collect();
    let min = sigmoid.iter().copied().fold(f32::INFINITY, f32::min);
    let max = sigmoid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let expected: Vec<u8> = sigmoid
        .iter()
        .map(|&value| (((value - min) / (max - min)).clamp(0.0, 1.0) * 255.0) as u8)
        .collect();

    assert_eq!(masks[0].as_raw().as_slice(), expected.as_slice());
}

#[test]
fn postprocess_clip01_clamps_values() {
    let output = [-1.0f32, 0.0, 0.5, 2.0];
    let masks = postprocess_output(
        OutputMode::Clip01,
        &output,
        2,
        2,
        2,
        &PredictOptions::default(),
    )
    .unwrap();
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].as_raw().as_slice(), &[0u8, 0, 127, 255]);
}

#[test]
fn postprocess_resizes_to_target_dimensions() {
    let output = [0.0f32, 1.0, 2.0, 3.0];
    let masks = postprocess_output(
        OutputMode::MinMax { clip: false },
        &output,
        2,
        5,
        3,
        &PredictOptions::default(),
    )
    .unwrap();
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (5, 3));

    let masks = postprocess_output(
        OutputMode::Clip01,
        &[0.0f32, 0.25, 0.5, 1.0],
        2,
        7,
        4,
        &PredictOptions::default(),
    )
    .unwrap();
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (7, 4));
}

fn eye4() -> Vec<f32> {
    let mut output = vec![0.0f32; 16];
    for index in 0..4 {
        output[index * 4 + index] = 1.0;
    }
    output
}

fn assert_cloth_eye_masks(masks: &[GrayImage], expected: &[&[u8]]) {
    assert_eq!(masks.len(), expected.len());
    for (mask, expected_bytes) in masks.iter().zip(expected) {
        assert_eq!(mask.dimensions(), (4, 1));
        assert_eq!(mask.as_raw().as_slice(), *expected_bytes);
    }
}

#[test]
fn cloth_seg_eye_labels_and_categories() {
    let output = eye4();

    for model_size in [1u32, 2, 4] {
        let default_masks = postprocess_output(
            OutputMode::ClothSeg,
            &output,
            model_size,
            4,
            1,
            &PredictOptions::default(),
        )
        .unwrap();
        assert_cloth_eye_masks(
            &default_masks,
            &[&[0, 255, 0, 0], &[0, 0, 255, 0], &[0, 0, 0, 255]],
        );
    }

    let options = PredictOptions {
        cc: Some("upper".into()),
        ..PredictOptions::default()
    };
    let masks = postprocess_output(OutputMode::ClothSeg, &output, 1, 4, 1, &options).unwrap();
    assert_cloth_eye_masks(&masks, &[&[0, 255, 0, 0]]);

    let options = PredictOptions {
        cc: Some("lower".into()),
        ..PredictOptions::default()
    };
    let masks = postprocess_output(OutputMode::ClothSeg, &output, 1, 4, 1, &options).unwrap();
    assert_cloth_eye_masks(&masks, &[&[0, 0, 255, 0]]);

    let options = PredictOptions {
        cloth_category: Some("full".into()),
        ..PredictOptions::default()
    };
    let masks = postprocess_output(OutputMode::ClothSeg, &output, 1, 4, 1, &options).unwrap();
    assert_cloth_eye_masks(&masks, &[&[0, 0, 0, 255]]);

    let options = PredictOptions {
        cloth_category: Some("attire".into()),
        ..PredictOptions::default()
    };
    let masks = postprocess_output(OutputMode::ClothSeg, &output, 1, 4, 1, &options).unwrap();
    assert_cloth_eye_masks(&masks, &[&[0, 255, 255, 255]]);

    // An empty `cc` falls through to `cloth_category`.
    let options = PredictOptions {
        cc: Some(String::new()),
        cloth_category: Some("full".into()),
        ..PredictOptions::default()
    };
    let masks = postprocess_output(OutputMode::ClothSeg, &output, 1, 4, 1, &options).unwrap();
    assert_cloth_eye_masks(&masks, &[&[0, 0, 0, 255]]);
}

// Port of tests/test_cloth_seg_resize.py.
#[test]
fn cloth_seg_resize_does_not_mix_labels() {
    let size = 768usize;
    let pixels = size * size;
    let mut output = vec![0.0f32; 4 * pixels];
    for y in 0..size {
        for x in 0..size {
            let index = y * size + x;
            if x < 383 {
                output[pixels + index] = 10.0; // class 1: upper
            } else {
                output[3 * pixels + index] = 10.0; // class 3: full
            }
        }
    }

    for (target_w, target_h) in [(1234u32, 900u32), (500, 400), (3000, 2000)] {
        let masks = postprocess_output(
            OutputMode::ClothSeg,
            &output,
            768,
            target_w,
            target_h,
            &PredictOptions::default(),
        )
        .unwrap();
        assert_eq!(masks.len(), 3);
        for mask in &masks {
            assert_eq!(mask.dimensions(), (target_w, target_h));
        }
        assert!(masks[0].as_raw().iter().any(|&value| value != 0));
        assert!(masks[1].as_raw().iter().all(|&value| value == 0));
        assert!(masks[2].as_raw().iter().any(|&value| value != 0));
    }
}

#[test]
fn cloth_seg_rejects_oversized_target_before_allocating_masks() {
    // 4000 x 3001 is just over the 12M cloth target budget; the tiny 1x1
    // label grid ensures the rejection happens before any full-size mask is
    // allocated.
    let error = postprocess_output(
        OutputMode::ClothSeg,
        &eye4(),
        1,
        4000,
        3001,
        &PredictOptions::default(),
    )
    .expect_err("oversized cloth target must fail");
    match error {
        RembgError::InvalidInput(message) => {
            assert!(message.contains("cloth segmentation"), "{message}");
            assert!(message.contains("12004000"), "{message}");
            assert!(message.contains("12000000"), "{message}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

fn provider_list(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_string()).collect()
}

// Port of tests/test_provider_fallback.py.
#[test]
fn provider_fallback_warning_cases() {
    let cuda_cpu = provider_list(&["CUDAExecutionProvider", "CPUExecutionProvider"]);
    let cpu_only = provider_list(&["CPUExecutionProvider"]);

    let warning = provider_fallback_warning(&cuda_cpu, &cpu_only).expect("warning expected");
    assert!(warning.contains("running on CPU"));
    assert!(warning.contains("CUDAExecutionProvider"));

    assert!(provider_fallback_warning(&cuda_cpu, &cuda_cpu).is_none());
    assert!(provider_fallback_warning(&cpu_only, &cpu_only).is_none());

    for provider in ["ROCMExecutionProvider", "OpenVINOExecutionProvider"] {
        let requested = provider_list(&[provider, "CPUExecutionProvider"]);
        let warning = provider_fallback_warning(&requested, &cpu_only).expect("warning expected");
        assert!(warning.contains("running on CPU"));
        assert!(warning.contains(provider));
    }

    let requested = provider_list(&[
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]);
    let active = provider_list(&["ROCMExecutionProvider", "CPUExecutionProvider"]);
    assert!(provider_fallback_warning(&requested, &active).is_none());

    // A session that reports no providers at all is treated as CPU-only.
    assert!(provider_fallback_warning(&cuda_cpu, &[]).is_some());
}

// A 96-byte ONNX model: a single Identity node mapping x -> y with shape
// [1, 3, 2, 2] and opset 13 (generated once with onnx.helper).
const IDENTITY_MODEL: &[u8] = &[
    8, 8, 58, 86, 10, 16, 10, 1, 120, 18, 1, 121, 34, 8, 73, 100, 101, 110, 116, 105, 116, 121, 18,
    8, 105, 100, 101, 110, 116, 105, 116, 121, 90, 27, 10, 1, 120, 18, 22, 10, 20, 8, 1, 18, 16,
    10, 2, 8, 1, 10, 2, 8, 3, 10, 2, 8, 2, 10, 2, 8, 2, 98, 27, 10, 1, 121, 18, 22, 10, 20, 8, 1,
    18, 16, 10, 2, 8, 1, 10, 2, 8, 3, 10, 2, 8, 2, 10, 2, 8, 2, 66, 4, 10, 0, 16, 13,
];

#[test]
fn onnx_session_runs_tiny_identity_model() {
    static TINY_SPEC: ModelSpec = ModelSpec {
        name: "tiny",
        url: None,
        filename: "tiny.onnx",
        checksum: None,
        input_size: 2,
        mean: [0.0, 0.0, 0.0],
        std: [1.0, 1.0, 1.0],
        output: OutputMode::MinMax { clip: false },
        requires_model_path: false,
    };

    let directory = tempfile::tempdir().unwrap();
    let model_path = directory.path().join("tiny.onnx");
    std::fs::write(&model_path, IDENTITY_MODEL).unwrap();

    let session =
        OnnxSession::from_model_file("tiny", &TINY_SPEC, &model_path, &SessionOptions::default())
            .unwrap();
    assert_eq!(session.model_name(), "tiny");
    assert!(session.is_local());
    assert!(!session.requires_credentials());
    assert!(!session.has_usage_cost());

    let mut image = RgbImage::new(2, 2);
    image.put_pixel(0, 0, Rgb([10, 0, 0]));
    image.put_pixel(1, 0, Rgb([20, 0, 0]));
    image.put_pixel(0, 1, Rgb([30, 0, 0]));
    image.put_pixel(1, 1, Rgb([40, 0, 0]));

    let masks = session
        .predict(&DynamicImage::ImageRgb8(image), &PredictOptions::default())
        .unwrap();
    assert_eq!(masks.len(), 1);
    assert_eq!(masks[0].dimensions(), (2, 2));
    assert_eq!(masks[0].as_raw().as_slice(), &[0u8, 85, 170, 255]);
}
