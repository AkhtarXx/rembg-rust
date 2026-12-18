# Benchmarks and verification

All numbers below were produced by real runs on 2026-12-18. No numbers are
estimated or mocked. Raw reports from local runs are kept outside the repository
(`rembg-bench-results/` and `benchmarks/results/`, which is gitignored).

## Summary

| Test | Scope | Result |
| --- | --- | --- |
| Workspace test suite | 304 tests across core, server, CLI, load generator | **304 passed, 0 failed** |
| Real model parity (`u2netp`) | Rust CLI vs original Python on `anime-girl-1.jpg` | mask IoU **0.9986**, alpha MAE **0.082**, RGB MAE **0.033** (container comparison: **0.025**) |
| Local 500k load test | 500,000 real HTTP + real ONNX inference requests, concurrency 64 | **500,000 / 500,000 succeeded, 0 failures**, 358.9 req/s, 23.2 min |
| Local container benchmark | Rust vs Python, Docker 2 CPU / 4 GB, `u2netp` | Rust cold start 0.31 s vs Python 113.6 s; memory 539 MiB vs 2.95 GiB |

## 1. Correctness and parity

- `cargo test --workspace --all-targets --locked`: **304 tests passed**.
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
  - RGB MAE: **0.033 / 255**

## 2. Local 500,000-request load test

Release binary (`rembg s --no-ui --max-sessions 4`) running locally, driven by
the Rust `rembg-loadtest` generator over real HTTP/1.1 keep-alive connections
with real multipart uploads and real ONNX Runtime inference of the checked-in
tiny model (`u2net_custom`, `tiny_u2net.onnx`). Every 200 response was verified
to start with the PNG signature.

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

A 1,000,000-request run uses the same script with default parameters; it was not
run in this session (at the measured rate it would take roughly 46 minutes).

## 3. Local container benchmark (Rust vs original Python)

Both images built from their own Dockerfiles, run with `--cpus=2 --memory=4g`
and `OMP_NUM_THREADS=2`, preloading `u2netp`. Accuracy fixture:
`tests/fixtures/anime-girl-1.jpg`; latency/throughput/soak fixture:
`tests/fixtures/car-1.jpg`.

| Metric | Rust | Original Python |
| --- | ---: | ---: |
| Cold start to ready HTTP 200 | **310 ms** | 113,563 ms |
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

A separate private edge-container validation was also performed; its
deployment configuration is intentionally not part of this public repository.
