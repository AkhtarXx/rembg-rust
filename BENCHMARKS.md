# Benchmarks and verification

All numbers below were produced by real runs. Unless a row or bullet is
explicitly labeled as a committed test, the figures are local/offline
measurements and are not reproduced by CI. Raw reports from local runs are not
committed to this repository; they were kept in private workspaces
(`rembg-bench-results/` and `benchmarks/results/`). The 2026-12-19 verification
numbers were measured on a Windows host with an Intel Core Ultra 5 135U
(12 cores / 14 logical processors); the 2026-12-18 container numbers are kept
as historical context and are labeled separately.

## Summary

| Test | Scope | Result |
| --- | --- | --- |
| Workspace test suite | core, server, CLI, load generator | **474 passed, 0 failed** (`cargo test --workspace --all-targets --locked`, including the opt-in real-model tests with `REMBG_U2NETP_PATH` set) |
| Pillow image-ops golden tests | committed 168-case resize golden fixture + committed luma/normalization/sigmoid/min-max unit tests | **Committed 168-case Pillow-generated resize golden file matches exactly (including the parallel path)**; committed luma/normalization unit goldens pass; offline validation across 60 random 8x8 sigmoid cases (3,840/3,840 values) and a broader resize matrix (516,731 Lanczos + 515,776 bilinear + 127,312 nearest + 2,220 luma values) was also 100% exact |
| Real-model parity (`u2netp`) | committed Rust vs Python golden alpha masks, 4 fixtures | committed opt-in test asserts mask IoU >= 0.9995, alpha MAE <= 0.1/255 and max diff <= 2 against the Python goldens; offline Rust CLI vs Python output measured **0 diff (exact)** on all 4 fixtures after the f64-normalization fix; 16-bit RGB PNG offline reproducer also measured **0 diff** |
| Closed-form alpha matting | committed pymatting goldens (16x16, 8x8 tiny fixture, 128x128, 80x80 parallel path) + offline full-size comparison | committed tests check pymatting 1.1.16 SHA-256 goldens on 16x16, 8x8 lossless `tiny.png`, 128x128, and an 80x80 case with 4,700 unknown pixels (> the 4,096 Rayon threshold); full 850x601 **offline** comparison: f32 alpha **bitwise identical**; u8 alpha max diff **1** (f32 cast rounding); release CLI `ae=6`: anime 1.63 s, plants-1 20.3 s / ~659 MB (vs Python pymatting ~36 s on plants-1) |
| Resize throughput | 4000x3000 -> 1024x1024 Lanczos, release, offline local microbenchmark (`cargo run --release -p rembg-core --example bench_resize`) | best **88.7 ms** / mean 110.4 ms after row parallelization (earlier run 425.8 -> 124.8 ms); golden output unchanged |
| Tiny-model HTTP load test | round-3 default (single-session fast path), 5,000 requests, concurrency 64, offline local run | **5,000 / 5,000 succeeded, 0 failures**, 407-427 req/s, p50 141-143 ms, p95 228-257 ms, p99 261-336 ms under a loaded host (other processes at 68-96% CPU; see section 2 for the pool history and caveats) |
| Historical 500k load soak | pre-fix 500,000 requests, concurrency 64, offline local run | **500,000 / 500,000 succeeded, 0 failures**, 358.9 req/s, p50 158.6 ms, p95 304.3 ms, p99 459.6 ms |
| Historical container benchmark | Rust vs Python, Docker 2 CPU / 4 GB, `u2netp` (pre-fix), offline local run | Rust HTTP readiness 0.31 s vs Python 113.6 s; memory 539 MiB vs 2.95 GiB |

## 1. Correctness and accuracy (2026-12-19)

- `cargo test --workspace --all-targets --locked`: **474 tests passed, 0
  failed** after the round-3 fixes (including the opt-in real-model tests when
  `REMBG_U2NETP_PATH` is set). The suite includes real ONNX Runtime execution of
  checked-in tiny ONNX graphs (`tests/fixtures/onnx/`), real TCP HTTP server
  tests, differential bit-exactness tests for cutout/postprocess/matting, and
  the committed golden tests below.
- **Pillow-compatible image operations**:
  - **Committed resize golden test**
    (`crates/rembg-core/tests/resize_golden.rs` against the committed
    `tests/fixtures/pillow-resize-golden.txt` fixture): 168 Pillow-generated
    resize cases across RGB/Gray, Lanczos/bilinear/nearest, extreme aspect
    ratios and Pillow pass-order edge cases, including the Rayon parallel
    path; outputs are compared exactly.
  - **Broader offline validation** (not a committed per-value test): the same
    resize matrix was compared offline across 168 cases with:
    - Lanczos: **516,731 / 516,731 exact (100.0000%)**, max diff **0**
    - Bilinear: **515,776 / 515,776 exact (100.0000%)**, max diff **0**
    - Gray nearest: **127,312 / 127,312 exact (100.0000%)**, max diff **0**
    - RGB/RGBA -> luma (Pillow BT.601): **2,220 / 2,220 exact**, max diff **0**
  - Committed luma, normalization and NumPy-compatible
    `SigmoidMinMax`/min-max/clip/NaN handling unit goldens live in
    `crates/rembg-core/tests/accuracy_parity.rs` (including Python-derived
    f64 normalization digests that fail with the old f32 constants and
    extreme-logit, constant, NaN and Inf cases). A broader **offline** run
    across 60 random 8x8 sigmoid/min-max cases was 3,840/3,840 exact (100%);
    that 60-case loop is not a committed test.
- **Real-model parity (`u2netp`)** (`crates/rembg-core/tests/integration.rs`,
  `tests/fixtures/u2netp-golden/`): Rust CLI vs original Python rembg on four
  fixtures, with Python-generated alpha masks checked in as goldens. The
  committed opt-in test (`real_u2netp_matches_python_golden_masks`) asserts the
  alpha metrics; the RGB columns and the tighter exact numbers below are
  offline measurements against Python output:

  | Fixture | Size | Mask IoU @128 | Alpha MAE / 255 | Alpha max diff | RGB MAE / 255 (offline) | RGB max diff (offline) |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | `anime-girl-1.jpg` | 850x601 | 1.000000 | 0.0000 | 0 | 0.0000 | 0 |
  | `car-1.jpg` | 480x360 | 1.000000 | 0.0000 | 0 | 0.0000 | 0 |
  | `cloth-1.jpg` | 739x1134 | 1.000000 | 0.0000 | 0 | 0.0000 | 0 |
  | `plants-1.jpg` | 987x1481 | 1.000000 | 0.0000 | 0 | 0.0000 | 0 |

  Earlier 1/255 differences were caused by normalization constants stored as
  f32 instead of Python's f64 literals; after that fix (and the 16-bit
  high-byte conversion fix), the offline Rust CLI vs Python comparison measured
  **0 diff** on all four fixtures. A 32x32 16-bit RGB PNG reproducer also
  matched Python with **0 diff** after the high-byte conversion fix.
  For inputs containing transparent pixels (palette+tRNS PNG, transparent GIF,
  alpha-WebP, RGBA with alpha=0), the Rust CLI's default `bgcolor=(0,0,0,0)`
  composites transparent-pixel RGB to zero; the Python library API
  (`remove()` with `bgcolor=None`) preserves it. Visible pixels (alpha > 0)
  still match exactly. Use `--bgcolor` explicitly on the Python CLI side for
  a fully byte-exact comparison.
  Normalization and 16-bit conversion are covered by committed tests. The
  committed opt-in golden-mask test keeps a cross-platform tolerance of
  IoU >= 0.9995, alpha MAE <= 0.1/255 and max diff <= 2 against the alpha
  goldens, and CI runs it in a dedicated parity job that downloads `u2netp`
  and verifies its MD5.
- **Known format limitations** (Rust `image` crate decoder gaps vs Pillow):
  - Float32 TIFF (IEEE FP sample format) is rejected with a decode error;
    Python Pillow opens and converts it. Use 8-bit or 16-bit TIFF.
  - ICO files with BMP-embedded images work; ICO files with PNG-embedded
    images are handled by a PNG-signature fallback decoder (added round 3).
  - PSD, MPO, WMF and other Pillow-only formats are not supported.
- **Alpha matting parity**:
  - Committed tests (`crates/rembg-core/tests/matting_parity.rs`) assert
    SHA-256 u8 alpha goldens generated offline with pymatting 1.1.16 on a
    16x16 synthetic case, an 8x8 lossless tiny fixture, a 128x128
    deterministic synthetic case, and an 80x80 case with 4,700 unknown pixels
    that exercises the parallel CSR matvec/CG path (>4,096 threshold).
  - Full-size comparisons with pymatting/CLI are **offline measurements, not
    committed tests**:
    - `ae=6`, 192x192 crop: alpha u8 max diff **0**, MAE **0**; CLI RGBA
      output vs Python with default transparent background: **0 diff**.
    - `ae=6`, full 850x601 `anime-girl-1.jpg`: f32 alpha **bitwise identical**
      to pymatting; u8 alpha max diff **1**, MAE **0.00052/255**; RGB max diff
      **1**, MAE **0.00022/255**; mask IoU **1.000000**.
    - `ae=10`, full 850x601: f32 alpha **bitwise identical**; u8 max diff
      **1**, MAE **0.00039/255**.
    - The occasional u8 difference of 1 is the public f32 alpha rounding; the
      underlying f64 solution matches pymatting.
    - Larger fixture scaling after round-2 ICHOL buffer reuse/compact indices/
      memory budgets: `plants-1.jpg` 987x1481 `ae=6` measured ~20.3 s / ~659 MB
      in a release CLI run (earlier ~23-27 s / ~765-772 MB; Python pymatting
      ~36 s on the same fixture). The solver keeps a 512 MiB sparse budget,
      32M ICHOL nnz cap, and limits the matrix-free Jacobi fallback to <=4096
      unknown pixels; larger ICHOL failures fall back through decontaminate to
      the naive cutout (matching Python's "always produce output" behavior for
      oversized images). Note that Rust catches any
      `RembgError` around alpha matting while Python catches only `ValueError`,
      and the 512 MiB sparse / 32M nnz budgets reject oversized trimaps, so
      extreme large-unknown-region inputs fall back sooner than Python's
      full solve.
- **FP16 converter** (`crates/rembg-core/tests/onnx_convert.rs`): committed
  structural Rust tests cover blocked ops (`TopK`, `RoiAlign`,
  `NonMaxSuppression`, etc.) staying float32 with casts around them, `Resize`
  scales kept float32, `GroupNorm`/`SkipGroupNorm` float parameter inputs
  (indices 1 and 2) kept float32 while `X` converts to fp16, dtype-attribute
  ops, nested `If` subgraphs with captured outer tensors and converted branch
  outputs, graph aliases/initializer outputs, full external-data rejection and
  size limits. No Python is invoked by these Rust tests. Offline validation
  (not committed) checked converted synthetic graphs with Python `onnx 1.24.0`
  `onnx.checker.check_model` and ONNX Runtime 1.30 CPU inference: Resize opset
  10/13 variants and blocked ops matched fp32 exactly; nested `If` matched
  within ~3.5e-4.

Limitations: real-model golden parity is currently enforced for `u2netp`
(the only small checkpoint that can be fetched in CI). Larger production
checkpoints (`u2net`, `birefnet`, `bria-rmbg`, SAM, ViTMatte) are covered by
tiny-model structural tests and the shared image/matting golden tests, but
their full checkpoints are not part of CI. The committed resize golden fixture
and small matting goldens are supplemented by offline full-matrix/full-size
measurements; those offline numbers are not reproduced by CI. FP16/quantized/
GPU-provider paths are separate tolerance classes and are not claimed as
bit-exact with fp32.

## 2. Performance and bit-exact optimizations (2026-12-19)

- **Closed-form matting solver** (`crates/rembg-core/src/matting.rs`):
  pymatting-compatible sparse Laplacian assembly + thresholded ICHOL
  preconditioner + CG, with the matrix-free Jacobi solver kept only as a small
  fallback (<=4096 unknown pixels). Round 2 reuses ICHOL scratch buffers across
  shift attempts, uses compact u32 indices/workspace and adds memory/nnz
  budgets. The pre-round-2 solver timings below are offline local dev-profile
  measurements:
  - Full 850x601 `ae=6`: **1,835 -> 6 CG iterations**, **8.629 s -> 0.775 s**
    internal solver time (**11.1x**, dev profile). Breakdown after: matrix
    build 74 ms, ICHOL 592 ms, CG 109 ms.
  - Full 850x601 `ae=10`: **2,191 -> 8 iterations**, **16.148 s -> 1.090 s**
    (**14.8x**).
  - 192x192 crop `ae=6`: **1,034 -> 4 iterations**, **0.736 s -> 0.075 s**
    (~9.8x).
  - Release CLI end-to-end on the full fixture (`ae=6`, includes model load,
    `u2netp` inference, matting, PNG encode), measured separately in the
    release profile: **1.63 s** after round 2 (earlier 2.19-2.21 s); `ae=10`:
    **2.54 s** earlier; `plants-1.jpg` 987x1481 `ae=6`: **20.3 s**. These
    release-profile numbers are not compared against the dev-profile solver
    timings above.
- **Resize** (`crates/rembg-core/src/resize.rs`): Pillow-compatible fixed-point
  two-pass resampling parallelized over rows with Rayon when both source and
  destination have at least 65,536 pixels (small images, including the tiny
  load-test model, stay sequential). Release microbenchmarks on this host
  (offline local measurements):
  - RGB Lanczos 4000x3000 -> 1024x1024: best **88.7 ms**, mean 110.4 ms in the
    checked-in `bench_resize` example (earlier run 425.8 -> 124.8 ms)
  - RGB Lanczos 850x601 -> 320x320: best **13.7 ms**, mean 40.1 ms (noisy host)
  - Gray Lanczos 320x320 -> 850x601: best **9.7 ms**, mean 15.9 ms
  - Output remains byte-exact against the 168-case committed Pillow golden
    fixture, including 50 parallel-path cases.
- **Post-processing** (`crates/rembg-core/src/postprocess.rs`):
  - `binary_erosion` `Square(n)` now uses separable horizontal prefix counts +
    vertical sliding counts instead of `n^2` offsets per pixel: `ae=255` drops
    from 65,025 checks/pixel to a handful of linear passes; `Square(usize::MAX)`
    is safe. Randomized differential tests compare against the slow reference
    across shapes, sizes and border values.
  - `trimap_from_mask` fuses thresholding/erosion (no two intermediate full
    masks); Gaussian/grey morphology precompute reflected row/column indices
    and parallelize rows with Rayon while preserving accumulation order
    (bit-exact 512x512 differential tests). Dev/test-profile
    `post_process_mask` on a 4000x3000 random mask improved **2.7766 s ->
    497.38 ms** (~5.6x) with identical output checksum. In release CLI runs on
    a synthetic 4000x3000 PNG, `u2netp` without/with `-ppm` measured ~1.77-1.91
    s vs ~1.71-1.86 s (the `-ppm` overhead is now within run noise, compared
    with ~1.0-1.3 s extra measured before round 2).
- **Cutout and pipeline** (`cutout.rs`, `remove.rs`, CLI `b`):
  - Removed unconditional input clones (`prepare_model_image_cow`,
    RGB8 borrow in `normalize_image`, raw copies in `concat_v_multi`);
    in-place RGBA background compositing with precomputed per-alpha LUT;
    raw-slice loops; `b` reuses its frame buffer. Differential tests cover all
    alpha values, 8 background colors, all variants and Luma16 fallback
    (bit-exact).
- **Server concurrency / HTTP path**:
  - `OrtModel` owns a lazy bounded replica pool (cap `MAX_SESSION_REPLICAS = 8`).
    The automatic policy now keeps **one session** when neither an explicit
    thread count (`--threads N` or `OMP_NUM_THREADS`) nor `--session-replicas`
    is set, using a direct session-mutex fast path (no condvar/queue overhead,
    preserving single-request latency and tail behavior). When threads are
    explicit, the memory-aware tier (<=32 MiB up to 4, <=250 MiB up to 2, larger
    1) is capped so `threads * replicas <= available_parallelism` (with a
    minimum of one replica when `threads > CPU`); explicit `--session-replicas`
    is clamped to `1..=8` and is honored as an explicit user override. Slot
    handoff is FIFO via per-waiter channels (no `notify_all` thundering herd or
    barging), loading is RAII-guarded, and total intra-op threads stay bounded
    near the CPU count when the automatic pool is active.
  - Measured `u2netp` concurrency 4 with `--threads 2` (host under load):
    1 replica **0.836 req/s** p50 4635 ms vs auto pool **1.744 req/s** p50
    1691 ms (~2.1x throughput, ~2.7x lower p50); an earlier lighter-load run
    measured 1.114 vs 2.191 req/s (p50 3540 vs 1636 ms). With `--threads 1`
    (earlier run): 0.741 -> 1.745 req/s. With default host threads (one
    session already saturating all 14 logical CPUs), `u2netp` throughput is
    CPU-bound and flat; the pool helps when per-session threads leave CPU
    headroom (common in containers).
  - Round-3 hardening: client-supplied `extras.session_replicas` is ignored by
    the HTTP server (server config only, capped at 8); query/multipart extras
    capped at 256 KiB; ViTMatte uses a bounded 2-variant LRU cache with
    single-flight loading and follows server thread/replica settings; DNS
    lookups for SSRF/Atlas Cloud output URLs have 10 s timeouts; decoded images
    capped at 16M pixels/512 MiB with heavy-path budgets (12M px matting/
    foreground/SAM/cloth, 768 MiB foreground working set, 512 MiB SAM warp,
    16M px postprocess); fp16/SAM sidecar verification rejects symlinks.
  - Streaming multipart parsing (no whole-body Vec + field copy), independent
    form-overhead/field caps, body-read timeout, admission permits held until
    timed-out blocking work finishes, and `TCP_NODELAY` are implemented and
    covered by server tests.
- **Tiny-model HTTP load test** (release binary, `u2net_custom` with
  checked-in 202-byte `tiny_u2net.onnx`, 2x2 PNG, concurrency 64,
  `--max-sessions 4`), offline local runs:

  | Metric | Round-3 default (fast path) | Pre-pool 5,000 | Round-2 pool (superseded) | Historical 500,000 soak (pre-fix) |
  | --- | ---: | ---: | ---: | ---: |
  | Successes / failures | 5,000 / 5,000, 0 | 5,000 / 5,000, 0 | 5,000 / 5,000, 0 | 500,000 / 500,000, 0 |
  | Throughput | 407-427 req/s | 531.9 req/s | 693.9 req/s | 358.9 req/s |
  | Mean latency | 149-156 ms | 119.7 ms | 91.8 ms | 178.3 ms |
  | p50 | 141-143 ms | 116.7 ms | 66.3 ms | 158.6 ms |
  | p95 | 228-257 ms | 148.2 ms | 264.8 ms | 304.3 ms |
  | p99 | 261-336 ms | 167.8 ms | 418.8 ms | 459.6 ms |
  | Max | 316-413 ms | 233.2 ms | 735.0 ms | 1,952.0 ms |

  The round-3 tiny-model runs were measured while other host processes held
  CPU load at 68-96%, so absolute throughput/latency are not directly
  comparable to earlier idle-host runs; structurally, the default fast path
  removes the round-2 pool's condvar wakeup tail regression (round-2
  single-replica runs measured p99 513-589 ms vs pre-pool 167.8 ms; the final
  expert re-run measured 148-201 ms p99, matching/beating pre-pool). The 5,000-request runs and the
  historical 500,000-request pre-fix soak are **not directly comparable**
  (different request counts, times, and code revisions). Every 200 response is
  checked for the 8-byte PNG signature only (not a full PNG decode). This
  remains a stability/plumbing soak with a tiny model, not a production-model
  throughput benchmark. Raw reports are not committed; rerun
  `scripts/loadtest-1m.ps1` locally to reproduce.

## 3. Historical 500,000-request soak (2026-12-18, pre-fix)

The release binary (`rembg s --no-ui --max-sessions 4`) ran locally, driven by
the Rust `rembg-loadtest` generator over real HTTP/1.1 keep-alive connections
with real multipart uploads and real ONNX Runtime inference of the checked-in
tiny model (`u2net_custom`, `tiny_u2net.onnx`).

| Metric | Value |
| --- | ---: |
| Requested | 500,000 |
| Completed | 500,000 |
| Successes | 500,000 |
| Failures | 0 |
| Elapsed | 1393.25 s (23.2 min) |
| Throughput | 358.9 req/s |
| Mean latency | 178.3 ms |
| p50 | 158.6 ms |
| p95 | 304.3 ms |
| p99 | 459.6 ms |
| Max | 1952.0 ms |
| Response bytes | 43,000,000 |

A 1,000,000-request run has not been performed. The runner script defaults to
1,000,000 requests; the measured run above was invoked with `-Requests 500000`.

## 4. Historical local container benchmark (2026-12-18, pre-fix)

Both images were built from their own Dockerfiles, run with `--cpus=2
--memory=4g` and `OMP_NUM_THREADS=2`, preloading `u2netp`. Accuracy fixture:
`tests/fixtures/anime-girl-1.jpg`; latency/throughput/soak fixture:
`tests/fixtures/car-1.jpg`.

The cold-start column measures time until the server answered an HTTP readiness
request (`200`), not time until a model session is loaded; both servers load
the `u2netp` session lazily on the first inference request.

| Metric | Rust | Original Python |
| --- | ---: | ---: |
| Cold start to first HTTP 200 (readiness only, model not loaded) | **310 ms** | 113,563 ms |
| Sequential mean latency (8 req) | 905.6 ms | 897.6 ms |
| Throughput, concurrency 4 (10 req) | **0.955 req/s** | 0.507 req/s |
| Soak valid requests (concurrency 8) | 100/100 | 100/100 |
| Invalid-model requests (expected 422) | 10/10 | 10/10 |
| Any 5xx during soak | No | No |
| Memory after soak | **538.8 MiB** | 2,945 MiB (2.95 GiB) |

Accuracy between the two containers on `u2netp` in that pre-fix run:

| Metric | Value |
| --- | ---: |
| Output size | 850x601 both |
| Mask IoU @128 | 0.9986 |
| Alpha MAE | 0.0815 / 255 |
| RGB MAE | 0.0251 / 255 |
| Foreground coverage | 0.19462 (Rust) / 0.19466 (Python) |

Those container accuracy numbers predate the Pillow-compatible resize/luma,
f64 normalization, 16-bit conversion and matting solver fixes; the current
local parity numbers in section 1 supersede them (IoU 1.0, 0 diff on the same
fixture in the local release CLI run). The container startup/memory/throughput
measurements were not rerun after the fixes.
