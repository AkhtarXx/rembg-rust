use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use image::DynamicImage;
use rembg_core::{
    BoxSession, Mask, PredictOptions, RembgError, Result, Session, SessionFactory, SessionOptions,
};
use rembg_server::cache::{SessionCache, cache_key};
use tokio::time::timeout;

const TIMEOUT: Duration = Duration::from_secs(10);

type BoxError = Box<dyn std::error::Error>;

#[derive(Debug)]
struct FakeSession {
    model_name: String,
}

impl Session for FakeSession {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn predict(&self, _image: &DynamicImage, _options: &PredictOptions) -> Result<Vec<Mask>> {
        Ok(Vec::new())
    }
}

/// A factory that blocks inside `create` until released, recording
/// concurrency and built options.
struct SlowBuilder {
    released: Mutex<bool>,
    condvar: Condvar,
    fail: AtomicBool,
    calls: AtomicUsize,
    active: AtomicUsize,
    max_active: AtomicUsize,
    built_options: Mutex<Vec<SessionOptions>>,
}

impl SlowBuilder {
    fn new() -> Self {
        Self {
            released: Mutex::new(false),
            condvar: Condvar::new(),
            fail: AtomicBool::new(false),
            calls: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            built_options: Mutex::new(Vec::new()),
        }
    }

    fn set_fail(&self, fail: bool) {
        self.fail.store(fail, Ordering::SeqCst);
    }

    fn release(&self) {
        let mut released = self.released.lock().unwrap_or_else(PoisonError::into_inner);
        *released = true;
        drop(released);
        self.condvar.notify_all();
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn active(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    fn max_active(&self) -> usize {
        self.max_active.load(Ordering::SeqCst)
    }

    fn built_options(&self) -> Vec<SessionOptions> {
        self.built_options
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl SessionFactory for SlowBuilder {
    fn create(&self, model: &str, options: &SessionOptions) -> Result<BoxSession> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(active, Ordering::SeqCst);

        let released = self.released.lock().unwrap_or_else(PoisonError::into_inner);
        let (released, wait_result) = self
            .condvar
            .wait_timeout_while(released, TIMEOUT, |done| !*done)
            .unwrap_or_else(PoisonError::into_inner);
        let timed_out = wait_result.timed_out() && !*released;
        drop(released);

        self.active.fetch_sub(1, Ordering::SeqCst);

        if timed_out {
            return Err(RembgError::Other(
                "builder timed out waiting for release".to_owned(),
            ));
        }
        if self.fail.load(Ordering::SeqCst) {
            return Err(RembgError::Other("build failed".to_owned()));
        }

        self.built_options
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(options.clone());

        Ok(Arc::new(FakeSession {
            model_name: model.to_owned(),
        }))
    }
}

fn factory(builder: &Arc<SlowBuilder>) -> Arc<dyn SessionFactory> {
    builder.clone()
}

async fn get_session(
    cache: &Arc<SessionCache>,
    builder: &Arc<SlowBuilder>,
    model: &str,
    options: SessionOptions,
) -> std::result::Result<BoxSession, BoxError> {
    let session = timeout(
        TIMEOUT,
        cache.get(factory(builder), model.to_owned(), options),
    )
    .await??;
    Ok(session)
}

async fn wait_until(label: &str, predicate: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + TIMEOUT;
    loop {
        if predicate() {
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            assert!(false, "condition not reached: {label}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn options_with_path(name: &str) -> SessionOptions {
    SessionOptions {
        model_path: Some(PathBuf::from(format!("/m/{name}"))),
        ..SessionOptions::default()
    }
}

#[test]
fn cache_key_includes_every_session_option() {
    let base = SessionOptions::default();
    let base_key = cache_key("u2net", &base);
    assert_eq!(base_key, cache_key("u2net", &SessionOptions::default()));
    assert_ne!(base_key, cache_key("isnet-general-use", &base));

    let model_path_a = cache_key(
        "u2net",
        &SessionOptions {
            model_path: Some(PathBuf::from("/models/a.onnx")),
            ..SessionOptions::default()
        },
    );
    let model_path_b = cache_key(
        "u2net",
        &SessionOptions {
            model_path: Some(PathBuf::from("/models/b.onnx")),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, model_path_a);
    assert_ne!(model_path_a, model_path_b);

    let providers = cache_key(
        "u2net",
        &SessionOptions {
            providers: vec![
                "CPUExecutionProvider".to_owned(),
                "CUDAExecutionProvider".to_owned(),
            ],
            ..SessionOptions::default()
        },
    );
    let reordered_providers = cache_key(
        "u2net",
        &SessionOptions {
            providers: vec![
                "CUDAExecutionProvider".to_owned(),
                "CPUExecutionProvider".to_owned(),
            ],
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, providers);
    assert_ne!(providers, reordered_providers);

    let sam_model = cache_key(
        "u2net",
        &SessionOptions {
            sam_model: Some("vit_b".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, sam_model);

    let sam_quant = cache_key(
        "u2net",
        &SessionOptions {
            sam_quant: true,
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, sam_quant);

    let api_key_a = cache_key(
        "u2net",
        &SessionOptions {
            api_key: Some("key-a".to_owned()),
            ..SessionOptions::default()
        },
    );
    let api_key_b = cache_key(
        "u2net",
        &SessionOptions {
            api_key: Some("key-b".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, api_key_a);
    assert_ne!(api_key_a, api_key_b);

    let remote_model = cache_key(
        "u2net",
        &SessionOptions {
            model: Some("atlas-model".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, remote_model);

    let timeout_a = cache_key(
        "u2net",
        &SessionOptions {
            timeout: Some(1.5),
            ..SessionOptions::default()
        },
    );
    let timeout_b = cache_key(
        "u2net",
        &SessionOptions {
            timeout: Some(2.5),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, timeout_a);
    assert_ne!(timeout_a, timeout_b);

    let poll_timeout = cache_key(
        "u2net",
        &SessionOptions {
            poll_timeout: Some(3.0),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, poll_timeout);

    let threads = cache_key(
        "u2net",
        &SessionOptions {
            threads: Some(4),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, threads);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cached_session_is_reused_without_building() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(8));
    let options = SessionOptions::default();

    let first = get_session(&cache, &builder, "u2net", options.clone()).await?;
    let second = get_session(&cache, &builder, "u2net", options).await?;

    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(builder.calls(), 1);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.pending_len(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn different_session_extras_build_different_sessions_and_same_options_reuse()
-> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(8));

    let options_a = SessionOptions {
        model_path: Some(PathBuf::from("/models/a.onnx")),
        providers: vec!["CPUExecutionProvider".to_owned()],
        api_key: Some("key-a".to_owned()),
        ..SessionOptions::default()
    };
    let options_b = SessionOptions {
        api_key: Some("key-b".to_owned()),
        ..options_a.clone()
    };

    let first = get_session(&cache, &builder, "u2net", options_a.clone()).await?;
    let second = get_session(&cache, &builder, "u2net", options_b).await?;
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(builder.calls(), 2);
    assert_eq!(cache.len(), 2);

    // Predict-only extras are not part of SessionOptions, so identical session
    // options must reuse the cached session rather than building another one.
    let third = get_session(&cache, &builder, "u2net", options_a.clone()).await?;
    assert!(Arc::ptr_eq(&first, &third));
    assert_eq!(builder.calls(), 2);

    let other_model = get_session(&cache, &builder, "isnet-general-use", options_a).await?;
    assert!(!Arc::ptr_eq(&first, &other_model));
    assert_eq!(other_model.model_name(), "isnet-general-use");
    assert_eq!(builder.calls(), 3);
    assert_eq!(builder.built_options().len(), 3);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_misses_for_one_key_share_a_single_build() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    let cache = Arc::new(SessionCache::new(8));
    let options = SessionOptions::default();

    let mut handles = Vec::new();
    for _ in 0..6 {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        let options = options.clone();
        handles.push(tokio::spawn(async move {
            cache.get(factory, "u2net".to_owned(), options).await
        }));
    }

    wait_until("one build and one pending entry", || {
        builder.calls() == 1 && cache.pending_len() == 1
    })
    .await;
    // Give every spawned task time to subscribe to the pending build.
    tokio::time::sleep(Duration::from_millis(50)).await;
    builder.release();

    let mut sessions = Vec::new();
    for handle in handles {
        let joined = timeout(TIMEOUT, handle).await??;
        sessions.push(joined?);
    }

    assert_eq!(builder.calls(), 1);
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.len(), 1);
    for session in &sessions[1..] {
        assert!(Arc::ptr_eq(&sessions[0], session));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_builds_are_capped_at_max_sessions() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    let cache = Arc::new(SessionCache::new(2));

    let mut handles = Vec::new();
    for index in 0..6 {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        let options = options_with_path(&index.to_string());
        handles.push(tokio::spawn(async move {
            cache.get(factory, "u2net".to_owned(), options).await
        }));
    }

    wait_until("two active builds and six pending entries", || {
        builder.active() == 2 && cache.pending_len() == 6
    })
    .await;
    assert_eq!(builder.max_active(), 2);
    builder.release();

    let mut sessions = Vec::new();
    for handle in handles {
        let joined = timeout(TIMEOUT, handle).await??;
        sessions.push(joined?);
    }

    assert_eq!(builder.calls(), 6);
    assert_eq!(builder.max_active(), 2);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(sessions.len(), 6);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_build_reaches_every_waiter_and_is_retried() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.set_fail(true);
    let cache = Arc::new(SessionCache::new(8));
    let options = SessionOptions::default();

    let mut handles = Vec::new();
    for _ in 0..3 {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        let options = options.clone();
        handles.push(tokio::spawn(async move {
            cache.get(factory, "u2net".to_owned(), options).await
        }));
    }

    wait_until("one failing build and one pending entry", || {
        builder.calls() == 1 && cache.pending_len() == 1
    })
    .await;
    // Give every spawned task time to subscribe to the pending build before
    // it fails, otherwise a late task would immediately retry it.
    tokio::time::sleep(Duration::from_millis(50)).await;
    builder.release();

    for handle in handles {
        let joined = timeout(TIMEOUT, handle).await??;
        match joined {
            Ok(_) => {
                return Err(std::io::Error::other("expected build failure").into());
            }
            Err(error) => {
                assert!(
                    error.to_string().contains("build failed"),
                    "unexpected error: {error}"
                );
            }
        }
    }

    assert_eq!(builder.calls(), 1);
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.len(), 0);

    builder.set_fail(false);
    let session = get_session(&cache, &builder, "u2net", options).await?;
    assert_eq!(session.model_name(), "u2net");
    assert_eq!(builder.calls(), 2);
    assert_eq!(cache.len(), 1);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lru_eviction_order() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(2));

    let a1 = get_session(&cache, &builder, "u2net", options_with_path("a")).await?;
    let b1 = get_session(&cache, &builder, "u2net", options_with_path("b")).await?;
    assert_eq!(builder.calls(), 2);

    // Touch a so b becomes least-recently-used.
    let a2 = get_session(&cache, &builder, "u2net", options_with_path("a")).await?;
    assert!(Arc::ptr_eq(&a1, &a2));
    assert_eq!(builder.calls(), 2);

    // Inserting c evicts b, not a.
    let _c = get_session(&cache, &builder, "u2net", options_with_path("c")).await?;
    assert_eq!(builder.calls(), 3);
    assert_eq!(cache.len(), 2);

    let a3 = get_session(&cache, &builder, "u2net", options_with_path("a")).await?;
    assert!(Arc::ptr_eq(&a1, &a3));
    assert_eq!(builder.calls(), 3);

    // b was evicted, so this builds a new session (and evicts c).
    let b2 = get_session(&cache, &builder, "u2net", options_with_path("b")).await?;
    assert!(!Arc::ptr_eq(&b1, &b2));
    assert_eq!(builder.calls(), 4);
    assert_eq!(cache.len(), 2);

    let built_paths: Vec<Option<PathBuf>> = builder
        .built_options()
        .into_iter()
        .map(|options| options.model_path)
        .collect();
    assert_eq!(
        built_paths,
        vec![
            Some(PathBuf::from("/m/a")),
            Some(PathBuf::from("/m/b")),
            Some(PathBuf::from("/m/c")),
            Some(PathBuf::from("/m/b")),
        ]
    );
    assert_eq!(cache.pending_len(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_size_zero_clamps_to_one() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(0));

    assert_eq!(cache.max_size(), 1);
    assert!(cache.is_empty());

    let a = get_session(&cache, &builder, "u2net", options_with_path("a")).await?;
    let b = get_session(&cache, &builder, "u2net", options_with_path("b")).await?;
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(cache.len(), 1);
    assert_eq!(builder.calls(), 2);

    let a2 = get_session(&cache, &builder, "u2net", options_with_path("a")).await?;
    assert!(!Arc::ptr_eq(&a, &a2));
    assert_eq!(builder.calls(), 3);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.pending_len(), 0);
    Ok(())
}
