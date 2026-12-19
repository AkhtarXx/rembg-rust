use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use image::DynamicImage;
use rembg_core::{
    BoxSession, Mask, PredictOptions, RembgError, Result, Session, SessionFactory, SessionOptions,
};
use rembg_server::cache::{BuildError, BuildErrorKind, SessionCache, cache_key};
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
    typed_error: Mutex<Option<&'static str>>,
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
            typed_error: Mutex::new(None),
            calls: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            built_options: Mutex::new(Vec::new()),
        }
    }

    fn set_fail(&self, fail: bool) {
        self.fail.store(fail, Ordering::SeqCst);
    }

    fn set_typed_error(&self, kind: &'static str) {
        *self
            .typed_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(kind);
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
        if let Some(kind) = *self
            .typed_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            return match kind {
                "required" => Err(RembgError::ModelPathRequired),
                "outside" => Err(RembgError::ModelPathOutside(PathBuf::from("/models"))),
                "missing" => Err(RembgError::MissingApiKey("missing key".to_owned())),
                "prompt" => Err(RembgError::InvalidPrompt("bad prompt".to_owned())),
                "unsupported" => Err(RembgError::UnsupportedModel("nope".to_owned())),
                "input" => Err(RembgError::InvalidInput("bad input".to_owned())),
                "image" => Err(RembgError::Image(image::ImageError::IoError(
                    std::io::Error::other("bad image"),
                ))),
                _ => Err(RembgError::Other("build failed".to_owned())),
            };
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
fn cache_key_normalizes_irrelevant_options_per_model() {
    let base = SessionOptions::default();
    let base_key = cache_key("u2net", &base);
    assert_eq!(base_key, cache_key("u2net", &SessionOptions::default()));
    assert_ne!(base_key, cache_key("isnet-general-use", &base));

    // Local regular ONNX models key only on model, providers and threads.
    let local_noise = SessionOptions {
        model_path: Some(PathBuf::from("/models/a.onnx")),
        sam_model: Some("vit_b".to_owned()),
        sam_quant: true,
        api_key: Some("key-a".to_owned()),
        model: Some("atlas-model".to_owned()),
        timeout: Some(1.5),
        poll_timeout: Some(3.0),
        ..SessionOptions::default()
    };
    assert_eq!(base_key, cache_key("u2net", &local_noise));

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

    let threads = cache_key(
        "u2net",
        &SessionOptions {
            threads: Some(4),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, threads);

    let replicas = cache_key(
        "u2net",
        &SessionOptions {
            session_replicas: Some(2),
            ..SessionOptions::default()
        },
    );
    let other_replicas = cache_key(
        "u2net",
        &SessionOptions {
            session_replicas: Some(3),
            ..SessionOptions::default()
        },
    );
    assert_ne!(base_key, replicas);
    assert_ne!(replicas, other_replicas);
    assert_eq!(
        replicas,
        cache_key(
            "u2net",
            &SessionOptions {
                session_replicas: Some(2),
                threads: None,
                ..SessionOptions::default()
            },
        )
    );
    assert_ne!(
        replicas,
        cache_key(
            "u2net",
            &SessionOptions {
                session_replicas: Some(2),
                threads: Some(4),
                ..SessionOptions::default()
            },
        )
    );
    // Custom models include the canonical model_path plus providers/threads.
    let custom_base = cache_key("u2net_custom", &SessionOptions::default());
    let custom_a = cache_key(
        "u2net_custom",
        &SessionOptions {
            model_path: Some(PathBuf::from("/models/a.onnx")),
            ..SessionOptions::default()
        },
    );
    let custom_b = cache_key(
        "u2net_custom",
        &SessionOptions {
            model_path: Some(PathBuf::from("/models/b.onnx")),
            ..SessionOptions::default()
        },
    );
    assert_ne!(custom_base, custom_a);
    assert_ne!(custom_a, custom_b);
    assert_eq!(
        custom_a,
        cache_key(
            "u2net_custom",
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/sub/../a.onnx")),
                ..SessionOptions::default()
            },
        )
    );
    assert_eq!(
        custom_a,
        cache_key(
            "u2net_custom",
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                api_key: Some("noise".to_owned()),
                model: Some("atlas-model".to_owned()),
                timeout: Some(2.0),
                poll_timeout: Some(4.0),
                sam_model: Some("vit_b".to_owned()),
                sam_quant: true,
                ..SessionOptions::default()
            },
        )
    );
    for name in ["dis_custom", "ben_custom"] {
        let a = cache_key(
            name,
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                ..SessionOptions::default()
            },
        );
        let b = cache_key(
            name,
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/b.onnx")),
                ..SessionOptions::default()
            },
        );
        assert_ne!(a, b, "model {name}");
    }

    // SAM keys on sam_model, sam_quant, providers and threads.
    let sam_base = cache_key("sam", &base);
    let sam_model = cache_key(
        "sam",
        &SessionOptions {
            sam_model: Some("vit_b".to_owned()),
            ..SessionOptions::default()
        },
    );
    let sam_quant = cache_key(
        "sam",
        &SessionOptions {
            sam_quant: true,
            ..SessionOptions::default()
        },
    );
    assert_ne!(sam_base, sam_model);
    assert_ne!(sam_base, sam_quant);
    assert_eq!(
        sam_base,
        cache_key(
            "sam",
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                api_key: Some("key-a".to_owned()),
                model: Some("atlas-model".to_owned()),
                timeout: Some(1.5),
                poll_timeout: Some(3.0),
                ..SessionOptions::default()
            },
        )
    );
    assert_ne!(
        sam_base,
        cache_key(
            "sam",
            &SessionOptions {
                threads: Some(2),
                ..SessionOptions::default()
            },
        )
    );
    assert_ne!(
        sam_base,
        cache_key(
            "sam",
            &SessionOptions {
                providers: vec!["CPUExecutionProvider".to_owned()],
                ..SessionOptions::default()
            },
        )
    );

    // Atlas Cloud keys on hashed api_key, remote model, timeouts, threads,
    // providers, and ignores model_path/SAM fields.
    let atlas_base = cache_key("atlascloud", &base);
    let api_key_a = cache_key(
        "atlascloud",
        &SessionOptions {
            api_key: Some("key-a".to_owned()),
            ..SessionOptions::default()
        },
    );
    let api_key_b = cache_key(
        "atlascloud",
        &SessionOptions {
            api_key: Some("key-b".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(atlas_base, api_key_a);
    assert_ne!(api_key_a, api_key_b);
    assert!(
        !api_key_a.contains("key-a"),
        "raw API key leaked into cache key"
    );

    let remote_model = cache_key(
        "atlascloud",
        &SessionOptions {
            model: Some("atlas-model".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(atlas_base, remote_model);

    let timeout_a = cache_key(
        "atlascloud",
        &SessionOptions {
            timeout: Some(1.5),
            ..SessionOptions::default()
        },
    );
    let timeout_b = cache_key(
        "atlascloud",
        &SessionOptions {
            timeout: Some(2.5),
            ..SessionOptions::default()
        },
    );
    assert_ne!(atlas_base, timeout_a);
    assert_ne!(timeout_a, timeout_b);

    let poll_timeout = cache_key(
        "atlascloud",
        &SessionOptions {
            poll_timeout: Some(3.0),
            ..SessionOptions::default()
        },
    );
    assert_ne!(atlas_base, poll_timeout);
    assert_ne!(
        atlas_base,
        cache_key(
            "atlascloud",
            &SessionOptions {
                threads: Some(4),
                ..SessionOptions::default()
            },
        )
    );
    assert_ne!(
        atlas_base,
        cache_key(
            "atlascloud",
            &SessionOptions {
                providers: vec!["CPUExecutionProvider".to_owned()],
                ..SessionOptions::default()
            },
        )
    );
    assert_eq!(
        atlas_base,
        cache_key(
            "atlascloud",
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                sam_model: Some("vit_b".to_owned()),
                sam_quant: true,
                ..SessionOptions::default()
            },
        )
    );

    // withoutBG keys on hashed api_key/timeouts but ignores the unused remote
    // model field.
    let without_base = cache_key("withoutbg", &base);
    let without_key_a = cache_key(
        "withoutbg",
        &SessionOptions {
            api_key: Some("key-a".to_owned()),
            ..SessionOptions::default()
        },
    );
    let without_key_b = cache_key(
        "withoutbg",
        &SessionOptions {
            api_key: Some("key-b".to_owned()),
            ..SessionOptions::default()
        },
    );
    assert_ne!(without_base, without_key_a);
    assert_ne!(without_key_a, without_key_b);
    assert!(!without_key_a.contains("key-a"));
    assert_eq!(
        without_base,
        cache_key(
            "withoutbg",
            &SessionOptions {
                model: Some("atlas-model".to_owned()),
                ..SessionOptions::default()
            },
        )
    );
    assert_ne!(
        without_base,
        cache_key(
            "withoutbg",
            &SessionOptions {
                timeout: Some(1.5),
                ..SessionOptions::default()
            },
        )
    );
    // withoutBG ignores poll_timeout, which is only used by Atlas Cloud.
    assert_eq!(
        without_base,
        cache_key(
            "withoutbg",
            &SessionOptions {
                poll_timeout: Some(3.0),
                ..SessionOptions::default()
            },
        )
    );
    assert_eq!(
        without_base,
        cache_key(
            "withoutbg",
            &SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                sam_model: Some("vit_b".to_owned()),
                sam_quant: true,
                ..SessionOptions::default()
            },
        )
    );
}

#[test]
fn cache_key_includes_session_replicas_for_all_models() {
    let cases: &[(&str, SessionOptions)] = &[
        ("u2net", SessionOptions::default()),
        (
            "u2net_custom",
            SessionOptions {
                model_path: Some(PathBuf::from("/models/a.onnx")),
                ..SessionOptions::default()
            },
        ),
        (
            "sam",
            SessionOptions {
                sam_model: Some("vit_b".to_owned()),
                ..SessionOptions::default()
            },
        ),
        (
            "atlascloud",
            SessionOptions {
                api_key: Some("key-a".to_owned()),
                ..SessionOptions::default()
            },
        ),
        (
            "withoutbg",
            SessionOptions {
                api_key: Some("key-a".to_owned()),
                ..SessionOptions::default()
            },
        ),
    ];
    for (model, base) in cases {
        let base_key = cache_key(model, base);
        let replicas_two = SessionOptions {
            session_replicas: Some(2),
            ..base.clone()
        };
        let replicas_three = SessionOptions {
            session_replicas: Some(3),
            ..base.clone()
        };
        let key_two = cache_key(model, &replicas_two);
        let key_three = cache_key(model, &replicas_three);
        assert_ne!(base_key, key_two, "model {model}");
        assert_ne!(key_two, key_three, "model {model}");
        assert_ne!(
            key_two,
            cache_key(
                model,
                &SessionOptions {
                    threads: Some(2),
                    ..replicas_two
                },
            ),
            "threads must stay in the key for {model}"
        );
    }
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
async fn irrelevant_session_extras_reuse_the_cached_session() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(8));

    let options_a = SessionOptions {
        model_path: Some(PathBuf::from("/models/a.onnx")),
        providers: vec!["CPUExecutionProvider".to_owned()],
        api_key: Some("key-a".to_owned()),
        model: Some("atlas-model".to_owned()),
        timeout: Some(1.5),
        poll_timeout: Some(2.0),
        sam_model: Some("vit_b".to_owned()),
        sam_quant: true,
        ..SessionOptions::default()
    };
    let options_b = SessionOptions {
        model_path: Some(PathBuf::from("/models/b.onnx")),
        api_key: Some("key-b".to_owned()),
        model: Some("other-model".to_owned()),
        timeout: Some(9.0),
        poll_timeout: Some(9.0),
        sam_model: None,
        sam_quant: false,
        ..options_a.clone()
    };

    let first = get_session(&cache, &builder, "u2net", options_a.clone()).await?;
    let second = get_session(&cache, &builder, "u2net", options_b).await?;
    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(builder.calls(), 1);
    assert_eq!(cache.len(), 1);

    // Predict-only extras are not part of SessionOptions, so identical session
    // options must reuse the cached session rather than building another one.
    let third = get_session(&cache, &builder, "u2net", options_a).await?;
    assert!(Arc::ptr_eq(&first, &third));
    assert_eq!(builder.calls(), 1);

    let other_model = get_session(
        &cache,
        &builder,
        "isnet-general-use",
        SessionOptions::default(),
    )
    .await?;
    assert!(!Arc::ptr_eq(&first, &other_model));
    assert_eq!(other_model.model_name(), "isnet-general-use");
    assert_eq!(builder.calls(), 2);
    assert_eq!(builder.built_options().len(), 2);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn custom_paths_and_remote_credentials_build_distinct_sessions()
-> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.release();
    let cache = Arc::new(SessionCache::new(8));

    let custom_a = SessionOptions {
        model_path: Some(PathBuf::from("/models/a.onnx")),
        ..SessionOptions::default()
    };
    let custom_b = SessionOptions {
        model_path: Some(PathBuf::from("/models/b.onnx")),
        ..SessionOptions::default()
    };
    let first = get_session(&cache, &builder, "u2net_custom", custom_a.clone()).await?;
    let second = get_session(&cache, &builder, "u2net_custom", custom_b).await?;
    let third = get_session(&cache, &builder, "u2net_custom", custom_a).await?;
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(Arc::ptr_eq(&first, &third));
    assert_eq!(builder.calls(), 2);

    let remote_a = SessionOptions {
        api_key: Some("key-a".to_owned()),
        ..SessionOptions::default()
    };
    let remote_b = SessionOptions {
        api_key: Some("key-b".to_owned()),
        ..SessionOptions::default()
    };
    let remote_first = get_session(&cache, &builder, "atlascloud", remote_a.clone()).await?;
    let remote_second = get_session(&cache, &builder, "atlascloud", remote_b).await?;
    let remote_third = get_session(&cache, &builder, "atlascloud", remote_a).await?;
    assert!(!Arc::ptr_eq(&remote_first, &remote_second));
    assert!(Arc::ptr_eq(&remote_first, &remote_third));
    assert_eq!(builder.calls(), 4);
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
            cache.get(factory, "u2net_custom".to_owned(), options).await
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

    let a1 = get_session(&cache, &builder, "u2net_custom", options_with_path("a")).await?;
    let b1 = get_session(&cache, &builder, "u2net_custom", options_with_path("b")).await?;
    assert_eq!(builder.calls(), 2);

    // Touch a so b becomes least-recently-used.
    let a2 = get_session(&cache, &builder, "u2net_custom", options_with_path("a")).await?;
    assert!(Arc::ptr_eq(&a1, &a2));
    assert_eq!(builder.calls(), 2);

    // Inserting c evicts b, not a.
    let _c = get_session(&cache, &builder, "u2net_custom", options_with_path("c")).await?;
    assert_eq!(builder.calls(), 3);
    assert_eq!(cache.len(), 2);

    let a3 = get_session(&cache, &builder, "u2net_custom", options_with_path("a")).await?;
    assert!(Arc::ptr_eq(&a1, &a3));
    assert_eq!(builder.calls(), 3);

    // b was evicted, so this builds a new session (and evicts c).
    let b2 = get_session(&cache, &builder, "u2net_custom", options_with_path("b")).await?;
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

    let a = get_session(&cache, &builder, "u2net_custom", options_with_path("a")).await?;
    let b = get_session(&cache, &builder, "u2net_custom", options_with_path("b")).await?;
    assert!(!Arc::ptr_eq(&a, &b));
    assert_eq!(cache.len(), 1);
    assert_eq!(builder.calls(), 2);

    let a2 = get_session(&cache, &builder, "u2net_custom", options_with_path("a")).await?;
    assert!(!Arc::ptr_eq(&a, &a2));
    assert_eq!(builder.calls(), 3);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.pending_len(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pending_builds_are_capped_and_rejected_without_spawning()
-> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    let cache = Arc::new(SessionCache::with_max_pending(2, 2));
    assert_eq!(cache.max_pending(), 2);

    let mut handles = Vec::new();
    for name in ["a", "b"] {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        let options = options_with_path(name);
        handles.push(tokio::spawn(async move {
            cache.get(factory, "u2net_custom".to_owned(), options).await
        }));
    }
    wait_until("two pending entries", || cache.pending_len() == 2).await;
    // Pending entries are inserted before the detached build tasks reach the
    // blocking factory; wait for both factories to start so the assertion
    // below does not depend on scheduling latency under load.
    wait_until("two builder calls", || builder.calls() == 2).await;

    // Same-key waiters still join the existing pending build at the cap.
    let same_key = {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        let options = options_with_path("a");
        tokio::spawn(async move { cache.get(factory, "u2net_custom".to_owned(), options).await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;

    let rejected = timeout(
        TIMEOUT,
        cache.get(
            factory(&builder),
            "u2net_custom".to_owned(),
            options_with_path("c"),
        ),
    )
    .await
    .expect("queue check should not block");
    let Err(error) = rejected else {
        return Err(std::io::Error::other("expected queue full error").into());
    };
    assert!(
        error.to_string().contains("session build queue is full"),
        "unexpected error: {error}"
    );
    assert_eq!(builder.calls(), 2);
    assert_eq!(cache.pending_len(), 2);

    builder.release();
    for handle in handles {
        let joined = timeout(TIMEOUT, handle).await??;
        let _session = joined?;
    }
    let same = timeout(TIMEOUT, same_key).await??;
    let _same_session = same?;
    assert_eq!(builder.calls(), 2);
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.len(), 2);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_build_errors_preserve_variant_for_owner() -> std::result::Result<(), BoxError> {
    let cases: &[(&str, fn(&RembgError) -> bool)] = &[
        ("required", |error| {
            matches!(error, RembgError::ModelPathRequired)
        }),
        ("outside", |error| {
            matches!(
                error,
                RembgError::ModelPathOutside(path) if path == &PathBuf::from("/models")
            )
        }),
        (
            "missing",
            |error| matches!(error, RembgError::MissingApiKey(message) if message == "missing key"),
        ),
        (
            "prompt",
            |error| matches!(error, RembgError::InvalidPrompt(message) if message == "bad prompt"),
        ),
        (
            "unsupported",
            |error| matches!(error, RembgError::UnsupportedModel(model) if model == "nope"),
        ),
        (
            "input",
            |error| matches!(error, RembgError::InvalidInput(message) if message == "bad input"),
        ),
        ("image", |error| {
            matches!(error, RembgError::Image(_))
                || matches!(error, RembgError::InvalidInput(message) if message == "Invalid image data.")
        }),
    ];

    for (kind, check) in cases {
        let builder = Arc::new(SlowBuilder::new());
        builder.release();
        builder.set_typed_error(kind);
        let cache = Arc::new(SessionCache::new(2));
        let result = timeout(
            TIMEOUT,
            cache.get(
                factory(&builder),
                "u2net".to_owned(),
                SessionOptions::default(),
            ),
        )
        .await?;
        let Err(error) = result else {
            return Err(std::io::Error::other(format!("expected error for {kind}")).into());
        };
        assert!(check(&error), "unexpected error for {kind}: {error}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_build_errors_reach_owner_and_waiter() -> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.set_typed_error("outside");
    let cache = Arc::new(SessionCache::new(4));

    let mut handles = Vec::new();
    for _ in 0..2 {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        handles.push(tokio::spawn(async move {
            cache
                .get(
                    factory,
                    "u2net_custom".to_owned(),
                    SessionOptions::default(),
                )
                .await
        }));
    }
    wait_until("one failing pending build", || {
        builder.calls() == 1 && cache.pending_len() == 1
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    builder.release();

    for handle in handles {
        let result = timeout(TIMEOUT, handle).await??;
        let Err(error) = result else {
            return Err(std::io::Error::other("expected typed error").into());
        };
        assert!(
            matches!(
                error,
                RembgError::ModelPathOutside(ref path) if path == &PathBuf::from("/models")
            ),
            "unexpected error: {error}"
        );
    }
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.len(), 0);
    Ok(())
}

#[test]
fn image_build_errors_preserve_kind_for_owner_and_waiters() -> std::result::Result<(), BoxError> {
    let error = RembgError::Image(image::ImageError::IoError(std::io::Error::other(
        "bad image",
    )));
    let build_error = BuildError::from_error(&error);
    assert_eq!(build_error.kind, BuildErrorKind::Image);
    let restored = build_error.to_error();
    assert!(
        matches!(restored, RembgError::InvalidInput(ref message) if message == "Invalid image data."),
        "unexpected restored error: {restored}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn image_build_errors_reach_owner_and_waiter_as_client_errors()
-> std::result::Result<(), BoxError> {
    let builder = Arc::new(SlowBuilder::new());
    builder.set_typed_error("image");
    let cache = Arc::new(SessionCache::new(4));

    let mut handles = Vec::new();
    for _ in 0..2 {
        let cache = Arc::clone(&cache);
        let factory = factory(&builder);
        handles.push(tokio::spawn(async move {
            cache
                .get(factory, "u2net".to_owned(), SessionOptions::default())
                .await
        }));
    }
    wait_until("one failing pending build", || {
        builder.calls() == 1 && cache.pending_len() == 1
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    builder.release();

    for handle in handles {
        let result = timeout(TIMEOUT, handle).await??;
        let Err(error) = result else {
            return Err(std::io::Error::other("expected image build error").into());
        };
        assert!(
            matches!(error, RembgError::Image(_)) || matches!(error, RembgError::InvalidInput(_)),
            "unexpected error: {error}"
        );
    }
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.len(), 0);
    Ok(())
}
