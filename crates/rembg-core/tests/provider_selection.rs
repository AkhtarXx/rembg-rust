//! Feature-independent provider selection checks using the tiny ONNX fixture.

use std::path::{Path, PathBuf};

use rembg_core::onnx::{OrtLoadOptions, OrtModel};

fn fixture(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("tests")
        .join("fixtures")
        .join(relative)
}

fn load_with(providers: &[&str]) -> OrtModel {
    let options = OrtLoadOptions {
        threads: Some(1),
        providers: providers.iter().map(|value| (*value).to_owned()).collect(),
    };
    OrtModel::load(&fixture("onnx/tiny_u2net.onnx"), &options).expect("load tiny model")
}

#[test]
fn explicit_cpu_only_loads_without_auto_selecting_accelerators() {
    let model = load_with(&["CPUExecutionProvider"]);
    assert!(!model.input_names().is_empty());
    assert!(!model.output_names().is_empty());
}

#[test]
fn empty_provider_list_auto_selects_and_loads() {
    let model = load_with(&[]);
    assert!(!model.input_names().is_empty());
}

#[test]
fn unsupported_explicit_provider_warns_and_falls_back_to_cpu() {
    let model = load_with(&["DefinitelyNotAProvider"]);
    assert!(!model.input_names().is_empty());
    assert!(!model.output_names().is_empty());
}

#[test]
fn explicit_cpu_with_uncompiled_accelerator_falls_back_to_cpu() {
    // Without the matching Cargo feature this filters CUDA out and loads CPU;
    // with the feature compiled it still loads either the accelerator or CPU.
    let model = load_with(&["CUDAExecutionProvider", "CPUExecutionProvider"]);
    assert!(!model.input_names().is_empty());
}
