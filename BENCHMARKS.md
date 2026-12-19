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
| Workspace test suite | core, server, CLI, load generator | **Passing** (`cargo test --workspace --all-targets --locked`); 392 passed, 0 failed at the 2026-12-19 baseline run, plus the committed round-2 golden/structural tests described below |
| Pillow image-ops golden tests | committed 168-case resize golden fixture + committed luma/sigmoid/min-max unit tests | **Committed 168-case Pillow-generated resize golden file matches exactly (including the parallel path)**; committed luma and 3,840/3,840 sigmoid/min-max unit values are exact; broader offline resize matrix (516,731 Lanczos + 515,776 bilinear + 127,312 nearest + 2,220 luma values) was also 100% exact |
| Real-model parity (`u2netp`) | committed Rust vs Python golden alpha masks, 4 fixtures | committed opt-in test asserts mask IoU **1.000000** on all 4, alpha MAE **<= 0.0001/255**, max diff **1**; RGB parity figures (MAE **<= 0.0001/255**, max diff **1**) are offline measurements vs Python output and are not asserted by the committed test |
| Closed-form alpha matting | committed small synthetic pymatting goldens + offline full-size pymatting comparison | committed tests check pymatting 1.1.16 SHA-256 goldens on 16x16 and 8x8 cases (plus a larger synthetic golden added in round 2); full 850x601 **offline** comparison: f32 alpha **bitwise identical**; u8 alpha max diff **1** (f32 cast rounding); solver **8.63 s -> 0.775 s** (~11x, dev profile, offline measurement) |
| Resize throughput | 4000x3000 -> 1024x1024 Lanczos, release, offline local microbenchmark | **425.8 ms -> 124.8 ms** (~3.4x) after row parallelization; golden output unchanged |
| Tiny-model HTTP load test | post-fix 5,000 requests, concurrency 64, offline local run | **5,000 / 5,000 succeeded, 0 failures**, **531.9 req/s**, p50 116.7 ms, p95 148.2 ms, p99 167.8 ms (not directly comparable to the historical 500k soak) |
| Historical 500k load soak | pre-fix 500,000 requests, concurrency 64, offline local run | **500,000 / 500,000 succeeded, 0 failures**, 358.9 req/s, p50 158.6 ms, p95 304.3 ms, p99 459.6 ms |
| Historical container benchmark | Rust vs Python, Docker 2 CPU / 4 GB, `u2netp` (pre-fix), offline local run | Rust HTTP readiness 0.31 s vs Python 113.6 s; memory 539 MiB vs 2.95 GiB |

## 1. Correctness and accuracy (2026-12-19)

- `cargo test --workspace --all-targets --locked`: **392 tests passed, 0
  failed** at the 2026-12-19 baseline run; round-2 adds the committed golden
  and structural tests described below. The suite includes real ONNX Runtime
  execution of checked-in tiny ONNX graphs (`tests/fixtures/onnx/`), real TCP
  HTTP server tests, differential bit-exactness tests for
  cutout/postprocess/matting, and the committed golden tests below.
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
  - Committed luma unit goldens and NumPy-compatible
    `SigmoidMinMax`/min-max/clip/NaN handling live in
    `crates/rembg-core/tests/accuracy_parity.rs`: **3,840 / 3,840 exact
    (100%)** across 60 random 8x8 cases plus extreme-logit, constant, NaN and
    Inf cases.
- **Real-model parity (`u2netp`)** (`crates/rembg-core/tests/integration.rs`,
  `tests/fixtures/u2netp-golden/`): Rust CLI vs original Python rembg on four
  fixtures, with Python-generated alpha masks checked in as goldens. The
  committed opt-in test (`real_u2netp_matches_python_golden_masks`) asserts the
  alpha metrics; the RGB columns and the tighter exact numbers below are
  offline measurements against Python output:

  | Fixture | Size | Mask IoU @128 | Alpha MAE / 255 | Alpha max diff | RGB MAE / 255 (offline) | RGB max diff (offline) |
  | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | `anime-girl-1.jpg` | 850x601 | 1.000000 | 0.0000 | 1 | 0.0000 | 0 |
  | `car-1.jpg` | 480x360 | 1.000000 | 0.0001 | 1 | 0.0001 | 1 |
  | `cloth-1.jpg` | 739x1134 | 1.000000 | 0.0000 | 1 | 0.0000 | 1 |
  | `plants-1.jpg` | 987x1481 | 1.000000 | 0.0001 | 1 | 0.0000 | 1 |

  Residual 1/255 differences are attributed to input decoder/JPEG differences
  (`zune-jpeg` in Rust vs `libjpeg-turbo` in Pillow) and floating-point
  normalization differences; they are not solely a JPEG-decoding effect.
  Normalization now uses Python's f64 literals, and 16-bit inputs are handed to
  the model as their high byte like Python; both are covered by committed
  tests. The committed opt-in test asserts IoU >= 0.9995, alpha MAE <= 0.1/255
  and max diff <= 2 against the alpha goldens, and CI runs it in a dedicated
  parity job that downloads `u2netp` and verifies its MD5.
- **Alpha matting parity**:
  - Committed tests (`crates/rembg-core/tests/matting_parity.rs`) assert
    SHA-256 u8 alpha goldens generated offline with pymatting 1.1.16 on a
    16x16 synthetic case and an 8x8 lossless tiny fixture; round 2 adds a
    larger synthetic golden case.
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
  preconditioner + CG, with the matrix-free Jacobi solver kept as fallback.
  The solver timings below are offline local dev-profile measurements:
  - Full 850x601 `ae=6`: **1,835 -> 6 CG iterations**, **8.629 s -> 0.775 s**
    internal solver time (**11.1x**, dev profile). Breakdown after: matrix
    build 74 ms, ICHOL 592 ms, CG 109 ms.
  - Full 850x601 `ae=10`: **2,191 -> 8 iterations**, **16.148 s -> 1.090 s**
    (**14.8x**).
  - 192x192 crop `ae=6`: **1,034 -> 4 iterations**, **0.736 s -> 0.075 s**
    (~9.8x).
  - Release CLI end-to-end on the full fixture (`ae=6`, includes model load,
    `u2netp` inference, matting, PNG encode), measured separately in the
    release profile: **2.19-2.21 s** warm (3.01 s first run); `ae=10`:
    **2.54 s**. These release-profile numbers are not compared against the
    dev-profile solver timings above.
- **Resize** (`crates/rembg-core/src/resize.rs`): Pillow-compatible fixed-point
  two-pass resampling parallelized over rows with Rayon when both source and
  destination have at least 65,536 pixels (small images, including the tiny
  load-test model, stay sequential). Release microbenchmarks on this host
  (offline local measurements):
  - RGB Lanczos 4000x3000 -> 1024x1024: **425.8 -> 124.8 ms** (~3.4x)
  - RGB Lanczos 850x601 -> 320x320: **24.6 -> 16.4 ms**
  - Gray Lanczos 320x320 -> 850x601: **16.3 ms** (unchanged in that run)
  - Output remains byte-exact against the Pillow golden tests.
- **Post-processing** (`crates/rembg-core/src/postprocess.rs`):
  - `binary_erosion` `Square(n)` now uses separable horizontal prefix counts +
    vertical sliding counts instead of `n^2` offsets per pixel: `ae=255` drops
    from 65,025 checks/pixel to a handful of linear passes; `Square(usize::MAX)`
    is safe. Randomized differential tests compare against the slow reference
    across shapes, sizes and border values.
  - `trimap_from_mask` fuses thresholding/erosion (no two intermediate full
    masks); Gaussian/grey morphology precompute reflected row/column indices
    while preserving accumulation order (bit-exact tests).
- **Cutout and pipeline** (`cutout.rs`, `remove.rs`, CLI `b`):
  - Removed unconditional input clones; in-place RGBA background compositing
    with precomputed per-alpha LUT; raw-slice loops; `b` reuses its frame
    buffer. Differential tests cover all alpha values, 8 background colors,
    all variants and Luma16 fallback (bit-exact).
- **Tiny-model HTTP load test** (post-fix, release binary, `u2net_custom` with
  checked-in 202-byte `tiny_u2net.onnx`, 2x2 PNG, concurrency 64,
  `--max-sessions 4`), offline local runs:

  | Metric | Post-fix 5,000 requests | Historical 500,000 soak (pre-fix) |
  | --- | ---: | ---: |
  | Successes / failures | 5,000 / 5,000, 0 | 500,000 / 500,000, 0 |
  | Throughput | **531.9 req/s** | 358.9 req/s |
  | Mean latency | 119.7 ms | 178.3 ms |
  | p50 | 116.7 ms | 158.6 ms |
  | p95 | 148.2 ms | 304.3 ms |
  | p99 | 167.8 ms | 459.6 ms |
  | Max | 233.2 ms | 1,952.0 ms |

  The 5,000-request post-fix run and the historical 500,000-request pre-fix
  soak are **not directly comparable**: they used different request counts,
  were run at different times, and the 500k soak predates the fixes. The table
  is not a controlled A/B speedup comparison; the 5k run shows zero-failure
  behavior after the fixes and the 500k run is historical context. Every 200
  response is checked for the 8-byte PNG signature only (not a full PNG
  decode). This remains a stability/plumbing soak with a tiny model, not a
  production-model throughput benchmark. Raw reports are not committed; rerun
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

Those container accuracy numbers predate the Pillow-compatible resize/luma and
matting solver fixes; the current local parity numbers in section 1 supersede
them (IoU 1.0, alpha MAE <= 0.0001/255 on the same fixture). The container
startup/memory/throughput measurements were not rerun after the fixes.
