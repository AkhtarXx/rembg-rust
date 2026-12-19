//! `ViTMatte` learned edge refinement.
//!
//! `ViTMatte` predicts an alpha matte directly from an RGB image and a trimap.
//! The model runs at a fixed 1024x1024 resolution; the image and trimap are
//! resized in and the predicted alpha is resized back out.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use image::{DynamicImage, GrayImage};
use parking_lot::{Condvar, Mutex};

use crate::error::{RembgError, Result};
use crate::image_ops::{
    f32_mask_to_gray, resize_mask_bilinear, resize_mask_nearest, resize_rgb_bilinear, to_rgb8,
};
use crate::onnx::{MAX_SESSION_REPLICAS, OrtLoadOptions, OrtModel};
use crate::session::Mask;
use crate::{download, paths};

pub const INPUT_SIZE: u32 = 1024;
pub const BASE_URL: &str = "https://github.com/danielgatis/rembg/releases/download/v0.0.0";
pub const DEFAULT_VARIANT: &str = "small-distinctions-646";

/// Maximum number of `ViTMatte` checkpoints kept loaded at once.
///
/// Each checkpoint is 110-380 MiB in memory, so keeping at most two variants
/// bounds the process footprint while still allowing the default and one
/// alternate variant to stay warm. Least-recently-used variants are evicted
/// when a different variant is loaded.
pub const MAX_CACHED_VITMATTE_SESSIONS: usize = 2;

/// Known checkpoints as `(name, file name, sha256)`.
pub const VARIANTS: &[(&str, &str, &str)] = &[
    (
        "small-distinctions-646",
        "vitmatte-small-distinctions-646.onnx",
        "d232841ac9d9657df3e62f6c92ed425ee25df18d337245cd8b903fc1ba183631",
    ),
    (
        "small-composition-1k",
        "vitmatte-small-composition-1k.onnx",
        "659b9bb2870f80cffbe20dae4c7f18417fbdf68c0195861d24e9082c28373a24",
    ),
    (
        "base-distinctions-646",
        "vitmatte-base-distinctions-646.onnx",
        "d30190833269c1bec3e37319fe67af151028d3be32f6f60f6663a51b209cc8c1",
    ),
    (
        "base-composition-1k",
        "vitmatte-base-composition-1k.onnx",
        "87bb10979f816061497ba6867b338c65a05cebd7d1507f6dde92a86382dec1f2",
    ),
];

static CONFIGURED_THREADS: AtomicUsize = AtomicUsize::new(0);
static CONFIGURED_REPLICAS: AtomicUsize = AtomicUsize::new(0);

static SESSIONS: OnceLock<BoundedSessionCache<OrtModel>> = OnceLock::new();

struct Flight<T> {
    outcome: Mutex<Option<std::result::Result<Arc<T>, String>>>,
    ready: Condvar,
}

struct CacheEntry<T> {
    key: String,
    value: Arc<T>,
}

struct CacheState<T> {
    entries: Vec<CacheEntry<T>>,
    loading: HashMap<String, Arc<Flight<T>>>,
}

/// Small bounded LRU cache with single-flight loading.
///
/// The first caller for a key becomes the loader; concurrent callers for the
/// same key wait on a per-key flight and share its result. Different keys are
/// loaded one at a time so a burst of distinct variants cannot construct
/// several large ONNX sessions simultaneously. The cached entry map is capped
/// at `capacity` and evicts the least-recently-used variant.
struct BoundedSessionCache<T> {
    capacity: usize,
    state: Mutex<CacheState<T>>,
    load_gate: Mutex<()>,
}

impl<T> BoundedSessionCache<T> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            state: Mutex::new(CacheState {
                entries: Vec::new(),
                loading: HashMap::new(),
            }),
            load_gate: Mutex::new(()),
        }
    }

    fn get_or_load<F>(&self, key: &str, load: F) -> Result<Arc<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        let (flight, is_loader) = {
            let mut state = self.state.lock();
            if let Some(index) = state.entries.iter().position(|entry| entry.key == key) {
                let entry = state.entries.remove(index);
                let value = Arc::clone(&entry.value);
                state.entries.push(entry);
                return Ok(value);
            }
            if let Some(flight) = state.loading.get(key) {
                (Arc::clone(flight), false)
            } else {
                let flight = Arc::new(Flight {
                    outcome: Mutex::new(None),
                    ready: Condvar::new(),
                });
                state.loading.insert(key.to_owned(), Arc::clone(&flight));
                (flight, true)
            }
        };

        if !is_loader {
            let mut outcome = flight.outcome.lock();
            loop {
                if let Some(result) = outcome.as_ref() {
                    return result.clone().map_err(RembgError::Other);
                }
                flight.ready.wait(&mut outcome);
            }
        }

        let outcome = {
            let _gate = self.load_gate.lock();
            load()
        };

        match outcome {
            Ok(value) => {
                let value = Arc::new(value);
                {
                    let mut state = self.state.lock();
                    state.loading.remove(key);
                    if let Some(index) = state.entries.iter().position(|entry| entry.key == key) {
                        state.entries.remove(index);
                    }
                    state.entries.push(CacheEntry {
                        key: key.to_owned(),
                        value: Arc::clone(&value),
                    });
                    while state.entries.len() > self.capacity {
                        state.entries.remove(0);
                    }
                }
                {
                    let mut slot = flight.outcome.lock();
                    *slot = Some(Ok(Arc::clone(&value)));
                    flight.ready.notify_all();
                }
                Ok(value)
            }
            Err(error) => {
                {
                    let mut state = self.state.lock();
                    state.loading.remove(key);
                }
                {
                    let mut slot = flight.outcome.lock();
                    *slot = Some(Err(error.to_string()));
                    flight.ready.notify_all();
                }
                Err(error)
            }
        }
    }

    #[cfg(test)]
    fn cached_keys(&self) -> Vec<String> {
        self.state
            .lock()
            .entries
            .iter()
            .map(|entry| entry.key.clone())
            .collect()
    }

    #[cfg(test)]
    fn is_loading(&self, key: &str) -> bool {
        self.state.lock().loading.contains_key(key)
    }
}

/// Configure process-global `ViTMatte` ONNX runtime limits.
///
/// `threads` sets the intra-op thread count; zero or `None` falls back to
/// `OMP_NUM_THREADS`. `replicas` caps session replicas and is clamped to
/// `1..=MAX_SESSION_REPLICAS`; `None` uses the memory-aware automatic policy.
/// Intended to be called at startup before the first `ViTMatte` session is
/// loaded; later changes only affect variants loaded afterwards.
pub fn configure_runtime(threads: Option<usize>, replicas: Option<usize>) {
    let threads = threads.filter(|&value| value > 0).unwrap_or(0);
    let replicas = replicas.map_or(0, |value| value.clamp(1, MAX_SESSION_REPLICAS));
    CONFIGURED_THREADS.store(threads, Ordering::SeqCst);
    CONFIGURED_REPLICAS.store(replicas, Ordering::SeqCst);
}

fn configured_threads() -> Option<usize> {
    let threads = CONFIGURED_THREADS.load(Ordering::SeqCst);
    (threads > 0).then_some(threads)
}

fn configured_replicas() -> Option<usize> {
    let replicas = CONFIGURED_REPLICAS.load(Ordering::SeqCst);
    (replicas > 0).then_some(replicas)
}

pub use crate::postprocess::trimap_from_mask;

/// Look up the file name and sha256 digest for a known variant.
pub fn variant_spec(variant: &str) -> Option<(&'static str, &'static str)> {
    VARIANTS
        .iter()
        .find(|entry| entry.0 == variant)
        .map(|entry| (entry.1, entry.2))
}

/// Validate a `ViTMatte` variant name, defaulting when `variant` is `None`.
pub fn resolve_variant(variant: Option<&str>) -> Result<String> {
    let Some(variant) = variant else {
        return Ok(DEFAULT_VARIANT.to_string());
    };
    if variant_spec(variant).is_some() {
        return Ok(variant.to_string());
    }
    let mut names: Vec<&str> = VARIANTS.iter().map(|entry| entry.0).collect();
    names.sort_unstable();
    Err(RembgError::InvalidInput(format!(
        "unknown vitmatte_model {variant:?}. Available: {}",
        names.join(", ")
    )))
}

/// Resolve the checkpoint path for `variant`, downloading it when missing.
pub fn download_models(variant: Option<&str>) -> Result<PathBuf> {
    let variant = resolve_variant(variant)?;
    let (fname, sha256) = variant_spec(&variant)
        .ok_or_else(|| RembgError::Other(format!("unknown vitmatte_model {variant:?}")))?;

    let url = format!("{BASE_URL}/{fname}");
    let hash = format!("sha256:{sha256}");
    let known_hash = if paths::checksum_disabled() {
        None
    } else {
        Some(hash.as_str())
    };
    if let Some(existing) = crate::models::resolve_existing_verified("vitmatte", fname, known_hash)?
    {
        return Ok(existing);
    }

    let model_dir = paths::model_dir("vitmatte");
    download::retrieve(&url, known_hash, fname, &model_dir, true)?;
    Ok(model_dir.join(fname))
}

fn omp_num_threads() -> Option<usize> {
    std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&threads| threads > 0)
}

/// Load a variant from the bounded session cache, downloading and loading it
/// at most once across concurrent callers for the same variant.
pub fn get_session(variant: &str) -> Result<Arc<OrtModel>> {
    let variant = resolve_variant(Some(variant))?;
    let sessions = SESSIONS.get_or_init(|| BoundedSessionCache::new(MAX_CACHED_VITMATTE_SESSIONS));
    sessions.get_or_load(&variant, || {
        let path = download_models(Some(&variant))?;
        let mut options = OrtLoadOptions::default();
        if let Some(threads) = configured_threads().or_else(omp_num_threads) {
            options.threads = Some(threads);
        }
        let model = OrtModel::load_with_replicas(&path, &options, configured_replicas())?;
        Ok(model)
    })
}

/// Resize the image and trimap to 1024x1024 and pack them into the NCHW
/// `pixel_values` tensor expected by `ViTMatte`.
pub fn build_vitmatte_input(
    image: &DynamicImage,
    trimap: &GrayImage,
) -> Result<(Vec<i64>, Vec<f32>)> {
    if image.width() == 0 || image.height() == 0 {
        return Err(RembgError::InvalidInput("image has zero size".into()));
    }
    if trimap.width() == 0 || trimap.height() == 0 {
        return Err(RembgError::InvalidInput("trimap has zero size".into()));
    }

    let rgb = to_rgb8(image);
    let rgb = resize_rgb_bilinear(&rgb, INPUT_SIZE, INPUT_SIZE);
    let trimap = resize_mask_nearest(trimap, INPUT_SIZE, INPUT_SIZE);

    let plane = (INPUT_SIZE * INPUT_SIZE) as usize;
    let mut data = Vec::with_capacity(4 * plane);
    for channel in 0..3 {
        data.extend(
            rgb.as_raw()
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| f32::from(pixel[channel]) / 255.0),
        );
    }
    data.extend(
        trimap
            .as_raw()
            .iter()
            .map(|&value| f32::from(value) / 255.0),
    );

    let shape = vec![1, 4, i64::from(INPUT_SIZE), i64::from(INPUT_SIZE)];
    Ok((shape, data))
}

/// Clip a predicted alpha plane to `[0, 1]`, convert it to 8-bit and resize it
/// to the target dimensions with bilinear filtering.
pub fn alpha_from_output(
    values: &[f32],
    width: u32,
    height: u32,
    target_w: u32,
    target_h: u32,
) -> Result<Mask> {
    if width == 0 || height == 0 || target_w == 0 || target_h == 0 {
        return Err(RembgError::InvalidInput(
            "alpha dimensions must be non-zero".into(),
        ));
    }
    let expected = width as usize * height as usize;
    if values.len() != expected {
        return Err(RembgError::Matting(format!(
            "expected {expected} alpha values for {width}x{height}, got {}",
            values.len()
        )));
    }

    let alpha = f32_mask_to_gray(values, width, height);
    if alpha.width() == target_w && alpha.height() == target_h {
        return Ok(alpha);
    }
    Ok(resize_mask_bilinear(&alpha, target_w, target_h))
}

/// Refine a mask into an alpha matte for `image` using `ViTMatte`.
pub fn vitmatte_alpha(
    image: &DynamicImage,
    mask: &Mask,
    variant: Option<&str>,
    foreground_threshold: i32,
    background_threshold: i32,
    erode_size: i32,
) -> Result<Mask> {
    let variant = resolve_variant(variant)?;
    let session = get_session(&variant)?;

    let trimap = trimap_from_mask(mask, foreground_threshold, background_threshold, erode_size);
    let (shape, data) = build_vitmatte_input(image, &trimap)?;

    let input_name = if session
        .input_names()
        .iter()
        .any(|name| name == "pixel_values")
    {
        "pixel_values"
    } else {
        session
            .input_names()
            .first()
            .map_or("pixel_values", String::as_str)
    };
    let outputs = session.run_named(vec![(input_name, shape, data)])?;
    let (_, values) = outputs
        .into_iter()
        .next()
        .ok_or_else(|| RembgError::Ort("ViTMatte model returned no outputs".into()))?;

    let expected = (INPUT_SIZE * INPUT_SIZE) as usize;
    let values = values
        .as_slice()
        .get(..expected)
        .unwrap_or(values.as_slice());
    alpha_from_output(
        values,
        INPUT_SIZE,
        INPUT_SIZE,
        image.width(),
        image.height(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_is_bounded_and_evicts_least_recently_used() {
        let cache = BoundedSessionCache::<usize>::new(2);
        let loads = AtomicUsize::new(0);
        let a = cache
            .get_or_load("a", || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(1)
            })
            .expect("load a");
        cache
            .get_or_load("b", || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(2)
            })
            .expect("load b");

        // Touch "a" so "b" becomes the least-recently-used entry.
        let a_again = cache
            .get_or_load("a", || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(99)
            })
            .expect("hit a");
        assert!(Arc::ptr_eq(&a, &a_again));
        assert_eq!(loads.load(Ordering::SeqCst), 2);
        assert_eq!(cache.cached_keys(), vec!["b".to_owned(), "a".to_owned()]);

        let c = cache
            .get_or_load("c", || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(3)
            })
            .expect("load c");
        assert_eq!(*c, 3);
        assert_eq!(loads.load(Ordering::SeqCst), 3);
        assert_eq!(cache.cached_keys(), vec!["a".to_owned(), "c".to_owned()]);

        let b_again = cache
            .get_or_load("b", || {
                loads.fetch_add(1, Ordering::SeqCst);
                Ok(20)
            })
            .expect("reload evicted b");
        assert_eq!(*b_again, 20);
        assert_eq!(loads.load(Ordering::SeqCst), 4);
        assert_eq!(cache.cached_keys(), vec!["c".to_owned(), "b".to_owned()]);
    }

    #[test]
    fn cache_single_flights_concurrent_loads_for_same_key() {
        let cache = Arc::new(BoundedSessionCache::<usize>::new(2));
        let loads = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let cache = Arc::clone(&cache);
            let loads = Arc::clone(&loads);
            let gate = Arc::clone(&gate);
            handles.push(std::thread::spawn(move || {
                cache
                    .get_or_load("shared", || {
                        loads.fetch_add(1, Ordering::SeqCst);
                        let (lock, changed) = &*gate;
                        let mut released = lock.lock();
                        while !*released {
                            changed.wait(&mut released);
                        }
                        Ok(42usize)
                    })
                    .map(|value| *value)
            }));
        }

        while loads.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        {
            let (lock, changed) = &*gate;
            *lock.lock() = true;
            changed.notify_all();
        }

        let results: Vec<usize> = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .expect("join worker")
                    .expect("load shared variant")
            })
            .collect();
        assert!(results.iter().all(|&value| value == 42));
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(cache.cached_keys(), vec!["shared".to_owned()]);
    }

    #[test]
    fn cache_clears_failed_load_and_allows_retry() {
        let cache = BoundedSessionCache::<usize>::new(1);
        let error = cache
            .get_or_load("bad", || Err(RembgError::Other("boom".to_owned())))
            .err()
            .expect("load fails");
        assert!(error.to_string().contains("boom"));
        assert!(!cache.is_loading("bad"));
        assert!(cache.cached_keys().is_empty());

        let value = cache
            .get_or_load("bad", || Ok(7usize))
            .expect("retry succeeds");
        assert_eq!(*value, 7);
        assert_eq!(cache.cached_keys(), vec!["bad".to_owned()]);
    }

    #[test]
    fn runtime_configuration_clamps_replicas_and_ignores_zero_threads() {
        configure_runtime(Some(0), Some(usize::MAX));
        assert_eq!(configured_threads(), None);
        assert_eq!(configured_replicas(), Some(MAX_SESSION_REPLICAS));

        configure_runtime(Some(3), Some(0));
        assert_eq!(configured_threads(), Some(3));
        assert_eq!(configured_replicas(), Some(1));

        configure_runtime(None, None);
        assert_eq!(configured_threads(), None);
        assert_eq!(configured_replicas(), None);
    }
}
