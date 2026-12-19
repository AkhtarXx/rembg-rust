//! Feature-independent provider selection checks using the tiny ONNX fixture.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use rembg_core::onnx::{
    MAX_SESSION_REPLICAS, OrtLoadOptions, OrtModel, default_replica_count, replica_intra_threads,
    resolve_replica_policy,
};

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

#[test]
fn default_replica_policy_is_memory_and_cpu_aware() {
    let small = 16 * 1024 * 1024;
    let medium = 120 * 1024 * 1024;
    let large = 400 * 1024 * 1024;

    assert_eq!(default_replica_count(small, 1), 1);
    assert_eq!(default_replica_count(small, 2), 2);
    assert_eq!(default_replica_count(small, 8), 4);
    assert_eq!(default_replica_count(medium, 1), 1);
    assert_eq!(default_replica_count(medium, 2), 2);
    assert_eq!(default_replica_count(medium, 8), 2);
    assert_eq!(default_replica_count(large, 8), 1);
    assert_eq!(default_replica_count(large, 1), 1);
}

#[test]
fn replica_thread_budget_avoids_oversubscription_and_respects_explicit_threads() {
    assert_eq!(replica_intra_threads(None, 1, 8), None);
    assert_eq!(replica_intra_threads(None, 2, 8), Some(4));
    assert_eq!(replica_intra_threads(None, 4, 8), Some(2));
    assert_eq!(replica_intra_threads(None, 3, 2), Some(1));
    assert_eq!(replica_intra_threads(None, 4, 4), Some(1));
    assert_eq!(replica_intra_threads(Some(3), 4, 8), Some(3));
    assert_eq!(replica_intra_threads(Some(1), 1, 8), Some(1));
}

fn deterministic_input() -> (Vec<i64>, Vec<f32>) {
    let shape = vec![1, 3, 320, 320];
    let count = 3 * 320 * 320;
    let data = (0..count)
        .map(|index| ((index % 17) as f32 - 8.0) / 16.0)
        .collect();
    (shape, data)
}

#[test]
fn explicit_replicas_are_lazy_and_concurrent_outputs_match() {
    let options = OrtLoadOptions {
        threads: Some(1),
        providers: vec!["CPUExecutionProvider".to_owned()],
    };
    let model = Arc::new(
        OrtModel::load_with_replicas(&fixture("onnx/tiny_u2net.onnx"), &options, Some(3))
            .expect("load tiny model with replicas"),
    );
    assert_eq!(model.max_replicas(), 3);
    assert_eq!(model.loaded_replicas(), 1);
    assert_eq!(model.effective_threads(), Some(1));

    let (shape, data) = deterministic_input();
    let (expected_shape, expected) = model
        .run(shape.clone(), data.clone())
        .expect("baseline run");
    assert_eq!(model.loaded_replicas(), 1);

    let threads = 8;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let model = Arc::clone(&model);
        let barrier = Arc::clone(&barrier);
        let shape = shape.clone();
        let data = data.clone();
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let mut last = None;
            for _ in 0..8 {
                let output = model
                    .run(shape.clone(), data.clone())
                    .expect("concurrent run");
                if let Some((ref prev_shape, ref prev)) = last {
                    assert_eq!(prev_shape, &output.0);
                    assert_eq!(prev, &output.1);
                }
                last = Some(output);
            }
            last.expect("at least one run")
        }));
    }
    for handle in handles {
        let (actual_shape, actual) = handle.join().expect("worker thread");
        assert_eq!(actual_shape, expected_shape);
        assert_eq!(actual, expected);
    }
    assert!(model.loaded_replicas() >= 2);
    assert!(model.loaded_replicas() <= 3);
}

#[test]
fn standard_load_uses_auto_replica_policy_and_stays_lazy() {
    let options = OrtLoadOptions {
        threads: Some(1),
        providers: vec!["CPUExecutionProvider".to_owned()],
    };
    let model =
        OrtModel::load(&fixture("onnx/tiny_u2net.onnx"), &options).expect("load tiny model");
    assert!(model.max_replicas() >= 1);
    assert_eq!(model.loaded_replicas(), 1);
}

#[test]
fn auto_pool_requires_explicit_threads_and_caps_total_threads() {
    let small = 16 * 1024 * 1024;
    assert_eq!(resolve_replica_policy(small, 8, None, None), 1);
    assert_eq!(resolve_replica_policy(small, 8, Some(2), None), 4);
    assert_eq!(resolve_replica_policy(small, 8, Some(4), None), 2);
    assert_eq!(resolve_replica_policy(small, 8, Some(8), None), 1);
    assert_eq!(resolve_replica_policy(small, 8, None, Some(4)), 4);
    assert_eq!(
        resolve_replica_policy(small, 8, None, Some(99)),
        MAX_SESSION_REPLICAS
    );
}

#[test]
fn default_threads_load_uses_single_session_fast_path() {
    let options = OrtLoadOptions {
        threads: None,
        providers: vec!["CPUExecutionProvider".to_owned()],
    };
    let model =
        OrtModel::load(&fixture("onnx/tiny_u2net.onnx"), &options).expect("load tiny model");
    assert_eq!(model.max_replicas(), 1);
    assert_eq!(model.loaded_replicas(), 1);
    let (shape, data) = deterministic_input();
    let (out_shape, out) = model.run(shape, data).expect("single-session run");
    assert_eq!(out_shape, vec![1, 1, 320, 320]);
    assert!(!out.is_empty());
}

#[test]
fn explicit_replica_limit_is_clamped_to_supported_range() {
    let options = OrtLoadOptions {
        threads: Some(1),
        providers: vec!["CPUExecutionProvider".to_owned()],
    };
    let path = fixture("onnx/tiny_u2net.onnx");

    let high = OrtModel::load_with_replicas(&path, &options, Some(usize::MAX))
        .expect("load tiny model with clamped high replica limit");
    assert_eq!(high.max_replicas(), MAX_SESSION_REPLICAS);
    assert_eq!(high.loaded_replicas(), 1);

    let low = OrtModel::load_with_replicas(&path, &options, Some(0))
        .expect("load tiny model with clamped low replica limit");
    assert_eq!(low.max_replicas(), 1);
    assert_eq!(low.loaded_replicas(), 1);
}
