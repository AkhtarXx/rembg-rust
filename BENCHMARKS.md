# Benchmarks and verification

All numbers below were produced by real runs on 2026-12-18. No numbers are
estimated or mocked. Raw reports from local runs are kept outside version
control (`rembg-bench-results/` and `benchmarks/results/`).

## Summary

| Test | Scope | Result |
| --- | --- | --- |
| Workspace test suite | core, server, CLI, load generator | **304 passed, 0 failed** at the benchmark run (305 with the later warmup-failure test) |
| Real model parity (`u2netp`) | Rust CLI vs original Python on single fixture `anime-girl-1.jpg` | mask IoU **0.9986**, alpha MAE **0.082/255**, RGB MAE **0.033/255** local CLI run (**0.0251/255** in container rerun) |
| Local 500k load test | tiny-model stability soak: 500,000 real HTTP + real ONNX inference requests, concurrency 64 | **500,000 / 500,000 succeeded, 0 failures**, 358.9 req/s, 23.2 min |
| Local container benchmark | Rust vs Python, Docker 2 CPU / 4 GB, `u2netp` | Rust HTTP readiness 0.31 s vs Python 113.6 s; memory 539 MiB vs 2.95 GiB |

## 1. Correctness and parity

- `cargo test --workspace --all-targets --locked`: **304 tests passed** at
  the benchmark run; the current suite adds one warmup-failure test in
  `rembg-loadtest` (305 total).
- Tests include real ONNX Runtime execution of checked-in tiny ONNX graphs
  (`tests/fixtures/onnx/`): `u2net_custom` end-to-end, SAM encoder/decoder,
  ViTMatte, fp16 conversion/caching, plus the HTTP server over a real TCP
  listener.
- Opt-in real-model test (`REMBG_U2NETP_PATH=.../u2netp.onnx`) runs the full
  `u2netp` pipeline on `tests/fixtures/anime-girl-1.jpg`:
  - Rust output: 850x601 RGBA, foreground coverage 0.19462
  - Python reference: 850x601 RGBA, foreground coverage 0.19466
  - Mask IoU @128: **0.9986**
  - Alpha MAE: **0.082 / 255**
  - RGB MAE: **0.033 / 255** (local CLI run; the container comparison in
    section 3 measured **0.0251 / 255** on the same fixture, and the two
    measurements are reported separately rather than averaged)

Parity is a single-image check with one model (`u2netp`), not a broad accuracy
benchmark. Pixel output is not bit-identical between the Rust and Python
implementations, and any accuracy tolerances used by opt-in parity tests are
intentionally loose; do not interpret these numbers as zero accuracy loss
across models or images.

## 2. Local 500,000-request load test (tiny-model stability soak)

This is a stability soak of the full HTTP, multipart, image decode/encode, and
real ONNX Runtime pipeline using the checked-in tiny model, not a throughput
benchmark for production models (which are much slower). The release binary
(`rembg s --no-ui --max-sessions 4`) ran locally, driven by the Rust
`rembg-loadtest` generator over real HTTP/1.1 keep-alive connections with real
multipart uploads and real ONNX Runtime inference of the checked-in tiny model
(`u2net_custom`, `tiny_u2net.onnx`). Every 200 response was checked for the
8-byte PNG signature (a fast signature-only check, not a full PNG decode).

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
1,000,000 requests; the measured run above was invoked with `-Requests 500000`
(at 358.9 req/s, 1,000,000 requests would take roughly 46 minutes).

## 3. Local container benchmark (Rust vs original Python)

Both images built from their own Dockerfiles, run with `--cpus=2 --memory=4g`
and `OMP_NUM_THREADS=2`, preloading `u2netp`. Accuracy fixture:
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

Accuracy between the two containers on `u2netp`:

| Metric | Value |
| --- | ---: |
| Output size | 850x601 both |
| Mask IoU @128 | 0.9986 |
| Alpha MAE | 0.0815 / 255 |
| RGB MAE | 0.0251 / 255 |
| Foreground coverage | 0.19462 (Rust) / 0.19466 (Python) |

The container rerun measured RGB MAE 0.0251/255 versus 0.033/255 in the local
CLI run in section 1; both are single-image measurements on the same fixture
and are reported separately.
