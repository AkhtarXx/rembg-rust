# Architecture

Rembg is a Rust workspace implementing the complete background-removal pipeline:
image decoding, model management, ONNX inference, mask post-processing, edge
refinement, cloud API sessions, a CLI, an HTTP server, and a load generator.

## Workspace layout

| Crate / path | Responsibility |
| --- | --- |
| `crates/rembg-core` | Core library: sessions, model registry, paths, downloads, image operations, extras parsing, ONNX wrapper and conversion, matting, SAM, ViTMatte, remote API sessions |
| `crates/rembg-server` | Axum HTTP server: `/api/remove`, `/api` docs, `/openapi.json`, `/` UI, CORS, SSRF protection, upload limits, bounded LRU session cache |
| `crates/rembg-cli` | `rembg` binary exposing `i`, `p`, `b`, `s`, `d`, and `m` subcommands |
| `crates/rembg-loadtest` | Real HTTP load generator used to verify large-scale runs such as the 1,000,000-request test |
| `docs` | Architecture and load-testing documentation |

Dependency direction:

```text
rembg-cli ──> rembg-core
    │
    └──────> rembg-server ──> rembg-core

rembg-loadtest ──HTTP──> running rembg-server
```

`rembg-loadtest` does not depend on the other workspace crates; it talks to a
running server over HTTP.

## `rembg-core` module map

| Module | Responsibility |
| --- | --- |
| `lib.rs` | Public re-exports (`new_session`, `remove_image`, `remove_bytes`, `remove_to_png`, options, session traits, extras parsers, model helpers) and `VERSION` |
| `error.rs` | `RembgError` error enum and `Result<T>` alias |
| `session.rs` | `Session` trait, `SessionFactory`, `SessionOptions`, `PredictOptions`, `RemoveOptions`, `Mask` (`GrayImage`), and `BoxSession` (`Arc<dyn Session>`) |
| `remove.rs` | End-to-end pipeline: `remove_image`, `remove_bytes`, `remove_to_png` |
| `models.rs` | Registered model names (24), model capability predicates, session construction, and input normalization |
| `paths.rs` | `REMBG_HOME` / `XDG_DATA_HOME` / legacy `U2NET_HOME` resolution, per-model directories, existing-file fallback, `model_path` validation, tilde expansion, checksum opt-out |
| `download.rs` | HTTPS model download, MD5/SHA-256 verification, CA bundle resolution, temporary file and atomic replacement |
| `image_ops.rs` | Decoding with EXIF orientation, PNG encoding, conversions, resizing, mask formatting, vertical concatenation |
| `extras.rs` | `parse_extras` allowlist and `parse_bgcolor` validation shared by CLI and server |
| `onnx.rs` | Thin `ort` wrapper: global environment initialization, session loading, provider fallback warnings, named tensor execution |
| `onnx_convert.rs` | Pure-Rust float32 to float16 ONNX conversion for `birefnet-general-fp16` |
| `cutout.rs` | Naive cutout, `putalpha`, color decontamination, alpha matting cutout, background compositing |
| `matting.rs` | Closed-form alpha matting and multilevel foreground estimation |
| `postprocess.rs` | Binary erosion, trimap creation, and mask post-processing |
| `sam.rs` | SAM encoder/decoder session, checkpoint allowlist, prompt handling, prepared-image embedding reuse |
| `vitmatte.rs` | ViTMatte variant validation, trimap preprocessing, inference, alpha refinement |
| `remote/mod.rs`, `remote/withoutbg.rs`, `remote/atlascloud.rs` | Cloud API sessions with credential checks, upload limits, and async polling |

## Processing pipeline

1. **Decode.** `image_ops::load_image` decodes supported formats and applies EXIF
   orientation. 16-bit inputs are handed to the model as their high byte,
   matching the original Python behavior; normalization uses Python's f64
   literals.
2. **Select session.** `new_session(model, &SessionOptions)` resolves the model
   registry entry, downloads missing files with checksum verification, and
   constructs the session. `SessionOptions` carries model path, execution
   providers, SAM settings, remote credentials/model/timeouts, thread count, and
   the optional `session_replicas` cap (1..=8).
3. **Predict masks.** `Session::predict` returns one or more 8-bit masks
   (`GrayImage`) at the input image dimensions. Most models run a fixed-size
   normalized tensor and resize the mask back; SAM accepts point/rectangle
   prompts; `u2net_cloth_seg` returns one mask per cloth category.
4. **Post-process.** `post_process_mask` optionally applies grey opening,
   Gaussian blur, and thresholding. `only_mask` returns the mask directly.
5. **Cutout.** The pipeline chooses one of:
   - naive cutout (mask multiplied into RGBA),
   - `putalpha` (mask applied as alpha, original color preserved),
   - decontamination (multilevel foreground estimation, alpha unchanged),
   - alpha matting (trimap, closed-form alpha solver, foreground estimation,
     with fallback to decontamination on solver failure),
   - ViTMatte (learned alpha refinement followed by decontamination unless
     `putalpha` is set).
6. **Composite and encode.** `bgcolor` optionally composites the cutout over a
   solid RGBA color. Results are encoded as PNG bytes for CLI/server output or
   returned as a `DynamicImage`.

## `rembg-server` module map

| Module | Responsibility |
| --- | --- |
| `lib.rs` | `ServerConfig`, `AppState`, `build_app` / `build_app_with_factory`, `serve`, router wiring for `/api/remove` (GET and POST), `/api`, `/openapi.json`, and `/` |
| `cache.rs` | `SessionCache`: bounded LRU of sessions with single-flight builds, concurrent build cap, and uncached failures |
| `ssrf.rs` | IP classification and IPv6 transition-address unwrapping for URL-based requests |

Server request flow:

1. Axum applies CORS (any origin, credentials disabled) and the request body
   limit for `/api/remove` (50 MiB image plus 1 MiB multipart overhead).
2. `GET /api/remove` validates the `url` (scheme, host, DNS resolution, public
   IPs, transition addresses), fetches the image with the connection pinned to
   the validated IP, re-validates redirects, and enforces the 50 MiB limit.
   `POST /api/remove` reads the multipart `file` field.
3. Query/form parameters and `extras` JSON are validated with the shared core
   helpers (`parse_extras`, `parse_bgcolor`). Remote models are rejected unless
   `ServerConfig::allow_remote_models` is enabled.
4. The session cache returns a cached session or builds one through the
   injected `SessionFactory`; session-affecting extras are part of the cache
   key, prediction-only extras are not.
5. The core removal pipeline runs (blocking work is kept off the async
   reactor), and the PNG result is returned with `image/png`.

## `rembg-cli` subcommands

| Subcommand | Flow |
| --- | --- |
| `i` | Read one image (file or stdin), build options from flags and extras, run one session, write PNG to file, stdout, or `<stem>.out.png` |
| `p` | Walk an input folder, reuse one session, skip existing outputs, optionally delete processed inputs and watch for new/changed files, confirm billable remote models |
| `b` | Read fixed-size RGB24 frames from stdin, run each through the session, write PNG frames to stdout or a printf-pattern output path |
| `s` | Translate server flags into `ServerConfig` and call `rembg_server::serve` |
| `d` | Download requested models (or all downloadable local models) through the core registry |
| `m` | Copy legacy flat model files into per-model directories, optionally deleting sources and cleaning orphan `tmp*` files |

## Feature flags and platform notes

- `rembg-core` features: `cuda` (`ort/cuda`), `rocm` (`ort/rocm`), `directml`
  (`ort/directml`), and `openvino` (`ort/openvino`). Default builds use CPU
  execution. The default `ort-sys` prebuilt ONNX Runtime archive has no ROCm
  variant, so `rocm` requires a custom ROCm-enabled ONNX Runtime supplied via
  `ORT_LIB_PATH` / `ORT_LIB_LOCATION` (or built from source).
- `rembg-cli` exposes `cuda`, `rocm`, `directml`, and `openvino` features that
  forward to the matching `rembg-core` feature; `Dockerfile_nvidia_cuda_cudnn_gpu`
  uses `cuda`, and CI compile-checks `directml` on Windows.
- The `ort` crate downloads prebuilt ONNX Runtime binaries at build time by
  default. Its `copy-dylibs` feature places shared libraries next to build
  outputs; the Dockerfiles copy any `*onnxruntime*.so*` files into
  `/usr/local/lib` and set `LD_LIBRARY_PATH`.
- Workspace lints forbid `unsafe_code` and enable pedantic Clippy lints.
- Rust edition is 2024; MSRV is 1.92.

## Testing and CI

- `cargo test --workspace --all-targets --locked` runs unit and integration
  tests, including tiny real ONNX model tests, Pillow-generated resize golden
  cases, pymatting matting goldens, and structural ONNX FP16 converter tests.
- `.github/workflows/ci.yml` runs formatting, Clippy, an MSRV check on Rust
  1.92.0, the test matrix on Ubuntu, Windows, and macOS 15 (arm64), a Windows
  DirectML feature compile check, a RustSec security audit, a real-model
  `u2netp` parity job, a release build, and a CPU Docker build with a
  `rembg --version` smoke test plus an HTTP API smoke test against the
  checked-in tiny ONNX model.
- `.github/workflows/release.yml` builds release archives for Linux, Windows,
  and macOS arm64 from version tags (`v*` or `workflow_dispatch`), publishes
  SHA-256 checksums, and generates an SPDX JSON SBOM. Artifact signing and
  provenance attestation are optional follow-ups.
- Large-scale load testing is documented in
  [LOAD_TESTING.md](LOAD_TESTING.md).
