# Contributing

Thank you for improving rembg. This repository is the Rust port of the original
Python project; see [README.md](README.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the architecture and usage
contracts.

## Development environment

- Install Rust 1.92 or newer (CI checks the 1.92.0 MSRV).
  `rust-toolchain.toml` selects the stable toolchain with `rustfmt` and
  `clippy` components; the Docker images pin Rust 1.100.1.
- On Debian/Ubuntu, install `pkg-config`, `libssl-dev`, and `cmake` so `ort-sys`
  and the TLS dependencies can build.
- `protoc` is vendored by `protoc-bin-vendored`; do not install it separately.
- The first build downloads prebuilt ONNX Runtime binaries through `ort`. No
  system ONNX Runtime installation is required.

Build the workspace:

```bash
cargo build --release --workspace --locked
```

The CLI binary is `target/release/rembg` (`target\release\rembg.exe` on
Windows).

## Formatting and linting

Run the same checks as CI before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --lib --bins --locked -- -D warnings -A clippy::pedantic
cargo clippy --workspace --all-targets --locked
```

`rustfmt.toml` uses stable options only (`edition = "2024"`, `max_width = 100`,
`use_field_init_shorthand = true`). The workspace denies `unsafe_code` and
configures the pedantic Clippy group, `unwrap_used`, `expect_used`, and
`panic` as warnings. CI denies warnings for library and binary targets and
also lints all targets, so prefer explicit, documented code and avoid
`unwrap()`/`expect()` in non-test code.

## Tests

Run the full test suite:

```bash
cargo test --workspace --all-targets --locked
```

The tests include unit tests and integration tests that build and run tiny real
ONNX models through ONNX Runtime, Pillow-generated resize golden cases,
pymatting matting goldens, and structural ONNX FP16 converter tests. They do
not download the multi-gigabyte production checkpoints, and the Rust tests do
not invoke Python; Python-generated fixtures are checked in as data. Tests that
touch environment variables or model directories use temporary directories;
keep new tests isolated in the same way and do not depend on files in a
developer's home directory.

For load testing and the 1,000,000-request procedure, see
[docs/LOAD_TESTING.md](docs/LOAD_TESTING.md). Do not claim a load test passed
unless you have run it and recorded the results.

## Pull request guidelines

- Keep changes scoped and consistent with the existing crate structure and
  naming conventions.
- Update the README, USAGE, or docs when behavior, CLI flags, API parameters,
  environment variables, or Docker images change.
- Add or update tests for bug fixes and new behavior.
- Make sure the Markdown stays lint-clean with `.markdownlint.yaml`.
- Do not commit generated build artifacts, production model files (`*.onnx`,
  `*.part`) — the tiny checked-in `tests/fixtures/onnx/*.onnx` test fixtures
  are the exception — `.rembg/` or `.u2net/` directories, load-test reports, or
  local environment files. `Cargo.lock` is committed for this workspace.
- Do not commit secrets, API keys, tokens, certificates, or `.env` files. Use
  environment variables or local untracked files for credentials.

## Models and licensing

The repository code is licensed under the MIT License (`LICENSE.txt`). Model
weights have their own licenses, independent of the code:

- `bria-rmbg` (RMBG-2.0) is released under the BRIA license, which requires a
  paid agreement for commercial use.
- `ben3` includes Meta's DINOv3 encoder and is subject to the DINOv3 License
  (no military, nuclear, espionage, or weapons use; redistribution must include
  that license).
- Other models have their own upstream licenses; check the linked source before
  using a model commercially.

Do not bundle model weights in the repository or Docker images. The only
exception is the tiny synthetic ONNX test fixtures under `tests/fixtures/onnx/`,
which are used by the test suite and load generator. When adding a new model or
checkpoint, document its source URL, checksum, and license notes in the README
and keep the checksum verification path intact.

## CI

`.github/workflows/ci.yml` runs formatting, Clippy, an MSRV check on Rust
1.92.0, tests on Ubuntu, Windows, and macOS 15 (arm64), a Windows DirectML
feature compile check, a RustSec security audit, a real-model `u2netp` parity
job, a release build, and a Docker build with a CLI `rembg --version` smoke
test plus an HTTP API smoke test against the checked-in tiny ONNX model.
Tagged releases are built by `.github/workflows/release.yml` with SHA-256
checksums and an SPDX JSON SBOM. `cargo-deny` license-policy enforcement and
signed build provenance are not configured yet and remain follow-ups.
