//! Thin wrapper around `ort` (ONNX Runtime) used by every local session.

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::DynTensor;
use parking_lot::Mutex;

use crate::error::{RembgError, Result};

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn ort_error(error: impl std::fmt::Display) -> RembgError {
    RembgError::Ort(error.to_string())
}

fn compiled_accelerators() -> Vec<String> {
    let mut providers = Vec::new();
    if cfg!(feature = "cuda") {
        providers.push("CUDAExecutionProvider".to_owned());
    }
    if cfg!(feature = "rocm") {
        providers.push("ROCMExecutionProvider".to_owned());
    }
    if cfg!(feature = "directml") {
        providers.push("DirectMLExecutionProvider".to_owned());
    }
    if cfg!(feature = "openvino") {
        providers.push("OpenVINOExecutionProvider".to_owned());
    }
    providers
}

fn provider_is_compiled(provider: &str) -> bool {
    if provider.eq_ignore_ascii_case("CPUExecutionProvider") {
        return true;
    }
    if provider.eq_ignore_ascii_case("CUDAExecutionProvider") {
        return cfg!(feature = "cuda");
    }
    if provider.eq_ignore_ascii_case("ROCMExecutionProvider") {
        return cfg!(feature = "rocm");
    }
    if provider.eq_ignore_ascii_case("DirectMLExecutionProvider") {
        return cfg!(feature = "directml");
    }
    if provider.eq_ignore_ascii_case("OpenVINOExecutionProvider") {
        return cfg!(feature = "openvino");
    }
    false
}

/// Initialize the process-global ONNX Runtime environment exactly once.
pub fn init_ort() -> Result<&'static Environment> {
    let result = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("rembg")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    });
    match result {
        Ok(env) => Ok(env),
        Err(message) => Err(RembgError::Ort(message.clone())),
    }
}

/// Options controlling how an ONNX model is loaded.
#[derive(Debug, Clone, Default)]
pub struct OrtLoadOptions {
    /// Number of intra/inter-op threads. `None` leaves ONNX Runtime defaults.
    pub threads: Option<usize>,
    /// Requested execution providers. Accelerators require the matching Cargo feature.
    pub providers: Vec<String>,
}

/// Return a warning when an accelerator was requested but only CPU is active.
///
/// Mirrors the Python `_warn_on_provider_fallback` check so a silent CPU
/// fallback is visible in logs.
pub fn provider_fallback_warning(requested: &[String], active: &[String]) -> Option<String> {
    let wanted: Vec<&String> = requested
        .iter()
        .filter(|p| p.as_str() != "CPUExecutionProvider")
        .collect();
    if wanted.is_empty() {
        return None;
    }
    if active.iter().any(|p| p != "CPUExecutionProvider") {
        return None;
    }
    let names: Vec<&str> = wanted.iter().map(|s| s.as_str()).collect();
    Some(format!(
        "{} was requested but the session is running on CPU. ONNX Runtime could not load the provider, usually because the matching runtime libraries are missing or are a different major version than the ONNX Runtime build. Inference will be slow.",
        names.join(", ")
    ))
}

fn build_session(
    env: &Environment,
    path: &Path,
    options: &OrtLoadOptions,
    _with_accelerators: bool,
) -> Result<Session> {
    let mut builder = Session::builder(env).map_err(ort_error)?;
    if let Some(threads) = options.threads.filter(|&n| n > 0) {
        builder = builder.with_intra_threads(threads).map_err(ort_error)?;
        builder = builder.with_inter_threads(threads).map_err(ort_error)?;
    }

    #[allow(unused_mut)]
    let mut providers: Vec<ort::ep::ExecutionProviderDispatch> = Vec::new();
    #[cfg(feature = "cuda")]
    if _with_accelerators
        && options
            .providers
            .iter()
            .any(|p| p.eq_ignore_ascii_case("CUDAExecutionProvider"))
    {
        providers.push(ort::ep::CUDA::default().build().error_on_failure());
    }
    #[cfg(feature = "rocm")]
    if _with_accelerators
        && options
            .providers
            .iter()
            .any(|p| p.eq_ignore_ascii_case("ROCMExecutionProvider"))
    {
        providers.push(ort::ep::ROCm::default().build().error_on_failure());
    }
    #[cfg(feature = "directml")]
    if _with_accelerators
        && options
            .providers
            .iter()
            .any(|p| p.eq_ignore_ascii_case("DirectMLExecutionProvider"))
    {
        providers.push(ort::ep::DirectML::default().build().error_on_failure());
    }
    #[cfg(feature = "openvino")]
    if _with_accelerators
        && options
            .providers
            .iter()
            .any(|p| p.eq_ignore_ascii_case("OpenVINOExecutionProvider"))
    {
        providers.push(ort::ep::OpenVINO::default().build().error_on_failure());
    }

    if !providers.is_empty() {
        builder = builder
            .with_execution_providers(providers)
            .map_err(ort_error)?;
    }

    builder.commit_from_file(path).map_err(ort_error)
}

/// A loaded ONNX model that can be executed repeatedly.
pub struct OrtModel {
    session: Mutex<Session>,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

impl OrtModel {
    /// Load an ONNX model from disk. Accelerator requests fall back to CPU with
    /// a warning if the requested provider was not compiled in or cannot be
    /// loaded at runtime.
    pub fn load(path: &Path, options: &OrtLoadOptions) -> Result<Self> {
        let env = init_ort()?;
        // With no explicit provider list, mirror Python's automatic selection
        // by using every accelerator compiled into this build.
        let requested: Vec<String> = if options
            .providers
            .iter()
            .any(|p| !p.eq_ignore_ascii_case("CPUExecutionProvider"))
        {
            options.providers.clone()
        } else {
            compiled_accelerators()
        };
        let supported: Vec<String> = requested
            .iter()
            .filter(|provider| provider_is_compiled(provider))
            .cloned()
            .collect();
        let unsupported: Vec<String> = requested
            .iter()
            .filter(|provider| !provider_is_compiled(provider))
            .cloned()
            .collect();

        if !unsupported.is_empty() {
            if let Some(warning) =
                provider_fallback_warning(&unsupported, &["CPUExecutionProvider".into()])
            {
                tracing::warn!(%warning, "requested execution provider is not compiled into this build");
            }
        }

        let effective = OrtLoadOptions {
            threads: options.threads,
            providers: supported,
        };
        let use_accelerators = effective
            .providers
            .iter()
            .any(|p| !p.eq_ignore_ascii_case("CPUExecutionProvider"));
        let session = if use_accelerators {
            match build_session(env, path, &effective, true) {
                Ok(session) => session,
                Err(first_error) => {
                    tracing::warn!(
                        "{}; falling back to CPU ({first_error})",
                        provider_fallback_warning(
                            &effective.providers,
                            &["CPUExecutionProvider".into()]
                        )
                        .unwrap_or_else(|| "execution provider failed".into())
                    );
                    build_session(env, path, &effective, false)?
                }
            }
        } else {
            build_session(env, path, &effective, false)?
        };

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|outlet| outlet.name().to_string())
            .collect();
        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|outlet| outlet.name().to_string())
            .collect();
        if input_names.is_empty() {
            return Err(RembgError::Ort(format!(
                "model {} has no inputs",
                path.display()
            )));
        }
        Ok(Self {
            session: Mutex::new(session),
            input_names,
            output_names,
        })
    }

    /// Names of the model inputs in declaration order.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Names of the model outputs in declaration order.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// Run the model with a single f32 tensor on the first input and return the
    /// first output tensor as `(shape, data)`.
    pub fn run(
        &self,
        shape: Vec<i64>,
        data: Vec<f32>,
    ) -> Result<(Vec<i64>, Vec<f32>)> {
        let input_name = self
            .input_names
            .first()
            .cloned()
            .ok_or_else(|| RembgError::Ort("model has no inputs".into()))?;
        let mut outputs = self.run_named(vec![(input_name.as_str(), shape, data)])?;
        if outputs.is_empty() {
            return Err(RembgError::Ort("model returned no outputs".into()));
        }
        Ok(outputs.remove(0))
    }

    /// Run the model with any number of named f32 tensors and return all
    /// outputs as `(shape, data)` pairs in declaration order.
    pub fn run_named(
        &self,
        inputs: Vec<(&str, Vec<i64>, Vec<f32>)>,
    ) -> Result<Vec<(Vec<i64>, Vec<f32>)>> {
        let mut tensors: Vec<(String, DynTensor)> = Vec::with_capacity(inputs.len());
        for (name, shape, data) in inputs {
            let expected = shape
                .iter()
                .try_fold(1usize, |acc, &dim| {
                    usize::try_from(dim).ok().and_then(|d| acc.checked_mul(d))
                })
                .ok_or_else(|| {
                    RembgError::Ort(format!("input '{name}' has an invalid shape {shape:?}"))
                })?;
            if expected != data.len() {
                return Err(RembgError::Ort(format!(
                    "input '{name}' shape {shape:?} expects {expected} values, got {}",
                    data.len()
                )));
            }
            let tensor = ort::value::Tensor::from_array((shape, data))
                .map_err(ort_error)?
                .upcast();
            tensors.push((name.to_string(), tensor));
        }

        let mut session = self.session.lock();
        let outputs = session.run(tensors).map_err(ort_error)?;
        let mut result = Vec::with_capacity(outputs.len());
        for index in 0..outputs.len() {
            let value = &outputs[index];
            let (shape, data) = value.try_extract_tensor::<f32>().map_err(ort_error)?;
            result.push((shape.iter().copied().collect(), data.to_vec()));
        }
        Ok(result)
    }
}
