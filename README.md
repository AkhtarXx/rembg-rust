# rembg

<p align="center">
  <img src="logo.png" alt="Rembg logo" width="600" />
</p>

<p align="center">
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="rust-toolchain.toml"><img src="https://img.shields.io/badge/rust-1.92%2B-orange.svg" alt="Rust 1.92+" /></a>
  <img src="https://img.shields.io/badge/edition-2024-blue.svg" alt="Rust edition 2024" />
</p>

Rembg is a tool to remove image backgrounds. This repository is a complete Rust
port of the original Python [rembg](https://github.com/danielgatis/rembg)
project. It ships a `rembg` command line tool, the `rembg-core` library crate,
the `rembg-server` Axum HTTP server, a load generator, and Docker deployment
options.

## Features

- Multiple background-removal models, including BiRefNet variants, IS-Net/DIS,
  U-2-Net variants, BRIA RMBG-2.0, BEN3, SAM, and cloud API backends.
- Edge handling modes: naive cutout, color decontamination, closed-form alpha
  matting, and ViTMatte learned edge refinement.
- Segment Anything (SAM) prompting with points and rectangles, including
  reusable encoder embeddings for trying several prompts on one image.
- CLI subcommands `i`, `p`, `b`, `s`, `d`, and `m` that mirror the original
  Python CLI, including stdin/stdout support and folder watch mode.
- Axum HTTP server with `/api/remove` (GET from URL and POST multipart upload),
  API documentation at `/api`, `/openapi.json`, a browser UI at `/`, CORS,
  SSRF protection, upload limits, and a bounded LRU session cache.
- Model download verification (MD5/SHA-256), per-model storage layout, legacy
  `~/.u2net` fallback, and a migration command.
- Pure-Rust ONNX Runtime bindings through the `ort` crate; no Python runtime is
  required.
- Rust edition 2024, MSRV 1.92, workspace lint configuration, and `unsafe_code`
  forbidden in the workspace.

## Requirements

- Rust 1.92 or newer. `rust-toolchain.toml` selects the stable channel with
  `rustfmt` and `clippy` components; the Docker images pin Rust 1.100.1.
- A C/C++ toolchain and linker. On Debian/Ubuntu install `pkg-config`,
  `libssl-dev` (used by the build-time downloader in `ort-sys`), and `cmake`
  (used by some TLS dependency builds). `protoc` is vendored by
  `protoc-bin-vendored` and does not need to be installed separately.
- ONNX Runtime is handled by the `ort` crate. Its default features download
  prebuilt ONNX Runtime binaries during the first build, so network access is
  needed for the initial build and a system ONNX Runtime installation is not
  required. Prebuilt ONNX Runtime 1.31 archives cover
  `x86_64-unknown-linux-gnu` (glibc >= 2.38 with matching libstdc++),
  `aarch64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, and
  `aarch64-apple-darwin`. x86_64 macOS and musl targets are not supported by
  the prebuilt archives; supply a compatible ONNX Runtime build with
  `ORT_LIB_PATH` or `ORT_LIB_LOCATION` (or build ONNX Runtime from source) for
  those targets.
- Model weights are downloaded on first use (or ahead of time with `rembg d`)
  into `$REMBG_HOME/models/`. Large models need several gigabytes of free disk
  space; for example, `bria-rmbg` is about 1.02 GB and `ben3` is about 434 MB.
- GPU builds need a CUDA/cuDNN runtime compatible with ONNX Runtime; see
  [Docker](#docker) and the NVIDIA Dockerfile. ROCm builds require a custom
  ROCm-enabled ONNX Runtime build (see [Installation](#installation)).
- Supported input image formats are PNG, JPEG, GIF, WebP, BMP, TIFF, TGA, PNM,
  ICO, and QOI. Output is always PNG. TGA has no magic signature, so
  `remove_bytes` and the HTTP API cannot detect it by content; the batch `p`
  command falls back to TGA decoding when it recognizes the file.

## Installation

Build the release binary from the workspace:

```bash
cargo build --release -p rembg-cli --locked
```

The binary is written to `target/release/rembg` on Unix-like systems and
`target\release\rembg.exe` on Windows. To build every workspace crate instead:

```bash
cargo build --release --workspace --locked
```

Install the `rembg` binary into your Cargo bin directory:

```bash
cargo install --path crates/rembg-cli --locked
```

Build with CUDA support (the `rembg-cli` `cuda` feature forwards to
`rembg-core/cuda`):

```bash
cargo build --release -p rembg-cli --features cuda --locked
```

`rembg-core` also exposes `rocm`, `directml`, and `openvino` features for the
corresponding ONNX Runtime execution providers. The default `ort-sys` prebuilt
ONNX Runtime archive does not include ROCm, so `--features rocm` requires a
custom ROCm-enabled ONNX Runtime build supplied through `ORT_LIB_PATH` /
`ORT_LIB_LOCATION` (or built from source). `directml` is available on Windows;
`cuda` and `openvino` depend on matching ONNX Runtime and system libraries.

## Quick start

### Command line

```bash
# Show the version.
rembg --version

# Process a single file.
rembg i input.png output.png

# Omit the output path to write input.out.png (or stdout when piped).
rembg i input.png

# Read from stdin and write PNG to stdout.
cat input.png | rembg i > output.png

# Choose a model, return only the mask, or refine edges.
rembg i -m u2netp input.png output.png
rembg i -om input.png mask.png
rembg i -a -af 240 -ab 10 -ae 10 input.png output.png
rembg i -dc input.png output.png
rembg i -vm input.png output.png

# Composite the cutout over a background color.
rembg i -bgc 255 255 255 255 input.png output.png

# Process a folder, optionally watching it and deleting processed inputs.
rembg p input_dir output_dir
rembg p -w -d input_dir output_dir

# Process raw RGB24 frames from FFmpeg.
ffmpeg -i input.mp4 -ss 10 -an -f rawvideo -pix_fmt rgb24 pipe:1 \
  | rembg b 1280 720 -o frames/output-%03u.png

# Run the HTTP server (the default Docker command).
rembg s --host 0.0.0.0 --port 7000 --log_level info

# Pre-download model files.
rembg d bria-rmbg

# Migrate models from the legacy ~/.u2net layout.
rembg m --dry-run
rembg m
```

### Library

Add `rembg-core` and `image` to your `Cargo.toml`:

```toml
[dependencies]
image = "0.25"
rembg-core = { path = "crates/rembg-core" }
```

Remove the background from encoded image bytes:

```rust
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let session = new_session("bria-rmbg", &SessionOptions::default())?;
    let input = std::fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    std::fs::write("output.png", output)?;
    Ok(())
}
```

For decoded images, alpha matting, SAM prompting, cloud APIs, and custom
models, see [USAGE.md](USAGE.md).

## Command line reference

The `rembg` binary exposes these subcommands:

| Subcommand | Purpose |
| --- | --- |
| `i` | Process a single image from a file, stdin, or stdout |
| `p` | Process a folder recursively, with optional watch mode |
| `b` | Process raw RGB24 frames from stdin |
| `s` | Run the HTTP server |
| `d` | Download model files ahead of time |
| `m` | Migrate models from the legacy `~/.u2net` layout |

Use `rembg --help` for the main command and `rembg <COMMAND> --help` for
subcommand help. `rembg --version` and `rembg -V` print the version.

### Shared processing flags

The `i` and `p` subcommands accept the following processing flags. `b` shares
the model, alpha matting, mask, ViTMatte, background-color, and extras options
alongside its stream arguments.

| Flag | Default | Description |
| --- | --- | --- |
| `-m`, `--model <NAME>` | `bria-rmbg` | Registered model name |
| `-a`, `--alpha-matting` | off | Use closed-form alpha matting |
| `-af`, `--alpha-matting-foreground-threshold <N>` | `240` | Trimap foreground threshold |
| `-ab`, `--alpha-matting-background-threshold <N>` | `10` | Trimap background threshold |
| `-ae`, `--alpha-matting-erode-size <N>` | `10` | Erosion structure size |
| `-om`, `--only-mask` | off | Output only the grayscale mask |
| `-ppm`, `--post-process-mask` | off | Post-process the mask into a smooth binary mask |
| `-dc`, `--decontaminate` | off | Remove background color fringing on soft edges |
| `-vm`, `--vitmatte` | off | Refine edges with ViTMatte |
| `-bgc`, `--bgcolor <R> <G> <B> <A>` | transparent | Background color to replace the removed background with |
| `-x`, `--extras <JSON>` | none | Extra options as a JSON object (see the allowlisted keys below) |

### rembg `i`

Process one image. Both input and output may be `-` (or omitted when the
corresponding stream is not a terminal) to use stdin/stdout:

```bash
rembg i path/to/input.png path/to/output.png
rembg i path/to/input.png          # writes path/to/input.out.png
cat input.png | rembg i > output.png
```

If the output path is omitted and stdout is redirected, the PNG is written to
stdout. If stdout is a terminal and the input is a file, the output is written
next to the input as `<input_stem>.out.png`.

Examples with extra options:

```bash
# Return only the mask.
rembg i -om path/to/input.png path/to/output.png

# Alpha matting with custom thresholds.
rembg i -a -af 270 -ab 20 -ae 11 path/to/input.png path/to/output.png

# Color decontamination.
rembg i -dc path/to/input.png path/to/output.png

# ViTMatte with a non-default checkpoint.
rembg i -vm -x '{"vitmatte_model": "base-distinctions-646"}' path/to/input.png path/to/output.png

# SAM prompt.
rembg i -m sam -x '{"sam_prompt": [{"type": "point", "data": [724, 740], "label": 1}]}' examples/plants-1.jpg examples/plants-1.out.png

# Custom model.
rembg i -m u2net_custom -x '{"model_path": "~/.rembg/models/u2net/u2net.onnx"}' path/to/input.png path/to/output.png

# withoutBG cloud API.
export WITHOUTBG_API_KEY=sk_...
rembg i -m withoutbg path/to/input.png path/to/output.png

# Atlas Cloud API.
export ATLASCLOUD_API_KEY=apikey-...
rembg i -m atlascloud path/to/input.png path/to/output.png

# API key via extras instead of the environment.
rembg i -m withoutbg -x '{"api_key":"sk_..."}' path/to/input.png path/to/output.png
```

The Atlas Cloud job is asynchronous and can take over a minute per image. Pick
another Atlas Cloud model with `ATLASCLOUD_MODEL` or
`-x '{"model": "midjourney/v8.1/remove-background"}'`.

### rembg `p`

Process every image in a folder recursively. Results are written to
`<output>/<input_stem>.png`; existing outputs are skipped, and files that are
not images are ignored. `p` adds `-w`/`--watch`, `-d`/`--delete_input`, and
`--accept-usage-cost`.

```bash
rembg p path/to/input path/to/output
rembg p -w path/to/input path/to/output   # watch for new/changed files
rembg p -d path/to/input path/to/output   # delete input after processing
```

For models that bill per image (`withoutbg`, `atlascloud`), `p` warns before
sending images. Interactive runs ask for confirmation; non-interactive runs
refuse to proceed unless `--accept-usage-cost` is passed:

```bash
rembg p -m withoutbg --accept-usage-cost path/to/input path/to/output
```

### rembg `b`

Process a stream of raw RGB24 frames from stdin. `width` and `height` must
match the input dimensions. With `-o`/`--output_specifier`, each frame is
written as a PNG using a printf-style filename pattern; without it, PNG frames
are written to stdout.

```bash
rembg b <width> <height> -o <output_specifier>
```

| Argument | Description |
| --- | --- |
| `width` | Width of each input frame in pixels |
| `height` | Height of each input frame in pixels |
| `-o`, `--output_specifier <PATTERN>` | Printf-style output filename pattern, e.g. `output-%03u.png` |

Example with FFmpeg:

```bash
ffmpeg -i input.mp4 -ss 10 -an -f rawvideo -pix_fmt rgb24 pipe:1 \
  | rembg b 1280 720 -o folder/output-%03u.png
```

The `-an -f rawvideo -pix_fmt rgb24 pipe:1` flags are required for FFmpeg
compatibility.

### rembg `s`

Start the HTTP server. The API documentation is served at
`http://localhost:7000/api`, the OpenAPI schema at `/openapi.json`, the
browser UI at `/`, and a lightweight liveness probe at `/healthz`.

```bash
rembg s --host 0.0.0.0 --port 7000 --log_level info
rembg s --no-ui
rembg s --allow-remote-models
rembg s --max-sessions 4
rembg s --threads 2 --session-replicas 4
```

| Flag | Default | Description |
| --- | --- | --- |
| `-p`, `--port <PORT>` | `7000` | Port to listen on |
| `-h`, `--host <HOST>` | `0.0.0.0` | Host/interface to bind |
| `-l`, `--log_level <LEVEL>` | `info` | Log level |
| `-t`, `--threads <N>` | unset | ONNX Runtime intra-op thread hint; `OMP_NUM_THREADS` is the fallback when unset. Setting an explicit thread count also enables the capped automatic session replica pool |
| `--session-replicas <N>` | unset | Maximum ONNX sessions per cached model (`1..=8`). Unset uses the automatic memory/CPU-aware policy (one session by default; pool capped by `threads * replicas <= CPU` when threads are explicit). HTTP clients cannot override this |
| `--no-ui` | off | Disable the browser UI at `/` |
| `--allow-remote-models` | off | Allow `withoutbg` and `atlascloud` in requests |
| `--max-sessions <N>` | `8` | Maximum number of model sessions kept loaded |

Cloud models are disabled by default because a request without its own
`api_key` would be billed to the API key in the server's environment.

### rembg `d`

Download model files ahead of time. With no model names, `d` iterates all local
model entries; remote backends (`withoutbg`, `atlascloud`) have no local files
and are skipped. Custom model entries still require `model_path` and have no
built-in file to download.

```bash
rembg d bria-rmbg
rembg d u2net u2netp isnet-general-use
rembg d
```

Downloads are verified against known checksums unless
`MODEL_CHECKSUM_DISABLED` is set, and interrupted downloads are written through
temporary files so a partial file is never treated as complete.

### rembg `m`

Migrate models from the legacy flat `~/.u2net` directory into the per-model
layout. Files are copied rather than moved by default.

```bash
rembg m --dry-run          # show what would happen
rembg m                    # copy into the new layout, leaving originals
rembg m --delete-source    # remove each source file once copied
rembg m --clean-orphans    # also delete leftover tmp* files from interrupted downloads
```

If the legacy and current directories resolve to the same path, there is
nothing to migrate. `--delete-source` only removes a legacy file after it has
been copied (or when an identical-sized copy already exists in the new layout).

### Extras allowlist

`-x`/`--extras` (and the HTTP `extras` parameter) accepts a JSON object with
only these keys. Unknown keys, non-object JSON, and values of the wrong type
are rejected before any model is loaded.

| Key | Type | Scope | Description |
| --- | --- | --- | --- |
| `model_path` | string | session | Path to a custom ONNX model under `$REMBG_HOME` or the legacy home |
| `session_replicas` | integer | tuning | Per-model ONNX session replica cap (`1..=8`). Honored by CLI/library callers; the HTTP server ignores client values and uses `--session-replicas` |
| `sam_model` | string | session | SAM checkpoint: `sam_vit_b_01ec64`, `sam_vit_l_0b3195`, or `sam_vit_h_4b8939` |
| `sam_quant` | boolean | session | Use the quantized SAM encoder and decoder |
| `api_key` | string | session | API key for `withoutbg` or `atlascloud` |
| `model` | string | session | Atlas Cloud model id |
| `timeout` | number | session | Remote HTTP timeout in seconds |
| `poll_timeout` | number | session | Atlas Cloud polling timeout in seconds |
| `sam_prompt` | array | prediction | SAM marks: `{"type":"point","data":[x,y],"label":1}` or `{"type":"rectangle","data":[x1,y1,x2,y2]}` |
| `cc` | string | prediction | Cloth category alias for `u2net_cloth_seg`: `upper`, `lower`, `full`, or `attire` |
| `cloth_category` | string | prediction | Cloth category for `u2net_cloth_seg` |
| `vitmatte_model` | string | prediction | ViTMatte checkpoint variant |
| `putalpha` | boolean | prediction | Apply the mask as alpha without color decontamination |

## HTTP API

Start the server with `rembg s`. The default address is
`http://localhost:7000`.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/remove` | Remove the background from an image fetched from the `url` query parameter |
| `POST` | `/api/remove` | Remove the background from an image uploaded as multipart field `file` |
| `GET` | `/api` | Interactive API documentation |
| `GET` | `/openapi.json` | OpenAPI schema |
| `GET` | `/healthz` | Liveness probe returning `{"status":"ok","version":"..."}` |
| `GET` | `/` | Browser UI (disabled with `--no-ui`) |

Successful removal responses are PNG bytes with `Content-Type: image/png`.

### Examples

```bash
# Upload an image.
curl -s -F file=@/path/to/input.jpg "http://localhost:7000/api/remove" -o output.png

# Upload an image with a model and a background color.
curl -s -F file=@/path/to/input.jpg -F model=u2net \
  "http://localhost:7000/api/remove?bgc=255,255,255,255" -o output.png

# Remove the background from an image URL.
curl -s "http://localhost:7000/api/remove?url=https://example.com/input.jpg&model=isnet-general-use&dc=true" -o output.png

# Pass extras as URL-encoded JSON on a GET request.
curl -s -G "http://localhost:7000/api/remove" \
  --data-urlencode "url=https://example.com/input.jpg" \
  --data-urlencode "vm=true" \
  --data-urlencode 'extras={"vitmatte_model": "base-distinctions-646"}' \
  -o output.png

# Fetch the OpenAPI schema.
curl -s http://localhost:7000/openapi.json
```

For `POST`, send `file` as `multipart/form-data`. Processing options may be
supplied as multipart form fields and/or query-string parameters alongside
`file`.

### Parameters

`GET` reads these from the query string; `POST` accepts them as multipart form
fields and/or query-string parameters.

| Parameter | Default | Description |
| --- | --- | --- |
| `url` | required for GET | Image URL; only `http` and `https` are allowed |
| `file` | required for POST | Uploaded image file (multipart form field) |
| `model` | `bria-rmbg` | Registered model name; exact match required |
| `a` | `false` | Enable alpha matting |
| `af` | `240` | Alpha matting foreground threshold, `0` to `255` |
| `ab` | `10` | Alpha matting background threshold, `0` to `255` |
| `ae` | `10` | Alpha matting erode structure size, `0` to `255` |
| `om` | `false` | Output only the mask |
| `ppm` | `false` | Post-process the mask |
| `dc` | `false` | Decontaminate edges |
| `vm` | `false` | Refine edges with ViTMatte |
| `bgc` | none | Background color as `R,G,B` or `R,G,B,A`, each `0` to `255` |
| `extras` | none | JSON object using the extras allowlist |

Invalid parameters, unsupported models, disallowed URLs, and malformed extras
are rejected with a client error. Uploads or URL-fetched images larger than
50 MiB are rejected; oversized `POST` bodies return `413`.

## Choosing an edge mode

Rembg has four ways to turn a mask into a cutout. They differ in how they treat
the soft pixels along an edge: hair, fur, fabric, and motion blur.

| Mode | Flag / option | Fixes edge color | Refines the mask | Cost |
| --- | --- | --- | --- | --- |
| Naive | *(default)* | No | No | Free |
| Decontaminate | `-dc` / `decontaminate: true` | Yes | No | Negligible |
| Alpha matting | `-a` / `alpha_matting: true` | Yes | Yes | Slow |
| ViTMatte | `-vm` / `vitmatte: true` | Yes | Yes | Slow, extra download |

These are alternatives, not layers. `-a` already decontaminates internally, and
`-vm` also decontaminates the refined alpha internally, so passing `-dc` with
either changes nothing. `-vm` takes precedence over `-a`. Pick one mode:

- **Use the default (naive)** when the subject has hard edges (products, cars,
  logos, screenshots), or when the background was already close in color to the
  subject. There is nothing to correct, so extra work buys nothing.
- **Use `-dc`** when the cutout has a colored halo: the subject was shot against
  a strongly colored background (green grass, blue sky, a painted wall) and
  that color survives as a rim around hair or fine detail. This is the common
  case and is cheap enough to leave on for a whole batch.
- **Use `-a`** when the shape of the mask is wrong, not just its color: the
  model cut through strands of hair, or left a hard stair-stepped edge where
  the subject is genuinely soft. It re-estimates coverage with a closed-form
  solver and is much slower than `-dc`. The solver can fail to converge on some
  images; rembg falls back to a decontaminated cutout when that happens.
- **Use `-vm`** for the same problem as `-a` when you want fine detail back.
  ViTMatte predicts alpha with a network instead of solving for it, so it
  recovers more wispy strands and cannot fail to converge. It costs an extra
  ~110 MB download on first use and runs slower than `-a`. Pick a different
  checkpoint with `-x '{"vitmatte_model": "base-distinctions-646"}'`:

| Checkpoint | Download | Notes |
| --- | --- | --- |
| `small-distinctions-646` | ~110 MB | Default; best quality per byte |
| `small-composition-1k` | ~110 MB | Trained on synthetic composites |
| `base-distinctions-646` | ~380 MB | Slightly more detail, about 2.5x the runtime |
| `base-composition-1k` | ~380 MB | Larger checkpoint, synthetic training set |

### Which model to pair it with

The newer models (`bria-rmbg`, `birefnet-*`, `isnet-general-use`) already
produce a soft, well-shaped alpha, so their masks rarely need `-a`. Reach for
`-dc` first and only try `-a` if the edge shape itself is wrong. `bria-rmbg` is
the default, so this advice applies unless you pass `-m`.

The older models (`u2net`, `u2netp`, `silueta`) tend to produce firmer, blockier
edges. They benefit most from `-a` on hair-heavy portraits, and are also where
its solver is most likely to struggle.

For portraits specifically, `birefnet-portrait` with `-dc` is a good starting
point, and `-vm` when hair detail matters more than runtime. If you are
batch-processing and cannot inspect each result, prefer `-dc` over `-a`: it is
faster and cannot fail.

> **Note:** `-ppm` (post-process mask) thresholds the mask into a fully binary
> one, leaving no partially transparent pixels. Combining it with `-dc` is
> pointless because there is nothing left to correct. Use one or the other.

## Color decontamination

On a soft edge (hair, fur, motion blur) a pixel is not purely foreground or
purely background. The camera captured a blend of the two:

```text
captured = alpha * foreground + (1 - alpha) * background
```

Making that pixel semi-transparent does not undo the blend, so the background
color stays mixed into it and shows up as a colored halo around fine detail. A
subject shot against green grass keeps a green rim; against a blue wall, a blue
one. This is the same operation Photoshop calls *Decontaminate Colors* and Nuke
calls *decontamination*.

Rembg can estimate the true foreground color and write that instead. This is
opt-in:

```rust
use rembg_core::RemoveOptions;

let options = RemoveOptions {
    decontaminate: true,
    ..RemoveOptions::default()
};
```

```bash
rembg i -dc path/to/input.png path/to/output.png   # single file
rembg p -dc path/to/input path/to/output           # folder
```

```bash
curl -s "http://localhost:7000/api/remove?url=https://example.com/input.jpg&dc=true" -o output.png
```

Notes:

- It only changes color, never coverage; the alpha channel is untouched.
- The cost is negligible next to model inference, which dominates runtime.
- `-a` and `-vm` already do this internally, so `-dc` is ignored there.

## Models

Local ONNX models are downloaded automatically on first use and saved under
`$REMBG_HOME/models/` (see [Model storage and migration](#model-storage-and-migration)).
The `withoutbg` and `atlascloud` models are cloud API backends and do not
download local files.

### Available models

All 24 registered model names are listed below. Release assets are hosted under
`https://github.com/danielgatis/rembg/releases/download/v0.0.0/`.

| Model | Download / endpoint | Notes | Source and license |
| --- | --- | --- | --- |
| `birefnet-general` | [BiRefNet-general-epoch_244.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx) | General-purpose BiRefNet model, 1024x1024 | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-general-lite` | [BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx) | Lighter, faster general model | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-general-fp16` | No separate download; converts `birefnet-general` to float16 on first use | Roughly 30% faster on CUDA with near-identical masks; does not reduce VRAM and is usually slower on CPU | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-portrait` | [BiRefNet-portrait-epoch_150.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-portrait-epoch_150.onnx) | Human portraits | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-dis` | [BiRefNet-DIS-epoch_590.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-DIS-epoch_590.onnx) | Dichotomous image segmentation (DIS) | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-hrsod` | [BiRefNet-HRSOD_DHU-epoch_115.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-HRSOD_DHU-epoch_115.onnx) | High-resolution salient object detection (HRSOD) | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-cod` | [BiRefNet-COD-epoch_125.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-COD-epoch_125.onnx) | Concealed object detection (COD) | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-massive` | [BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-massive-TR_DIS5K_TR_TEs-epoch_420.onnx) | Trained on a massive dataset | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet); check upstream license |
| `birefnet-dynamic` | [BiRefNet_dynamic-1024x1024.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet_dynamic-1024x1024.onnx) | General-use model trained on arbitrary input shapes (256x256 to 2304x2304); this export runs at 1024x1024 | [ZhengPeng7/BiRefNet_dynamic](https://huggingface.co/ZhengPeng7/BiRefNet_dynamic); check upstream license |
| `isnet-anime` | [isnet-anime.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx) | High-accuracy anime character segmentation | [SkyTNT/anime-segmentation](https://github.com/SkyTNT/anime-segmentation); check upstream license |
| `dis_custom` | None; requires `model_path` | Custom DIS-architecture model, 1024x1024 with mean 0.5 and std 1.0 | You supply the weights; check their license |
| `isnet-general-use` | [isnet-general-use.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx) | General use cases (IS-Net/DIS) | [xuebinqin/DIS](https://github.com/xuebinqin/DIS); check upstream license |
| `sam` | [sam_vit_b_01ec64.encoder.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/sam_vit_b_01ec64.encoder.onnx), [sam_vit_b_01ec64.decoder.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/sam_vit_b_01ec64.decoder.onnx) | Segment Anything with point/rectangle prompts. Default checkpoint `sam_vit_b_01ec64`; `sam_model` also accepts `sam_vit_l_0b3195` and `sam_vit_h_4b8939`; `sam_quant: true` downloads quantized files. The `vit_h` encoder also downloads three sidecar blobs | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything); check upstream license |
| `silueta` | [silueta.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/silueta.onnx) | Same family as u2net, with a smaller ~43 MB file | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net); check upstream license |
| `u2net_cloth_seg` | [u2net_cloth_seg.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_cloth_seg.onnx) | Cloth parsing for human portraits: upper body, lower body, and full body masks. Choose with `cc` or `cloth_category` (`upper`, `lower`, `full`, `attire`); omit for all three | [levindabhi/cloth-segmentation](https://github.com/levindabhi/cloth-segmentation); check upstream license |
| `u2net_custom` | None; requires `model_path` | Custom U2-Net-architecture model, 320x320 with ImageNet mean/std | You supply the weights; check their license |
| `u2net_human_seg` | [u2net_human_seg.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx) | Human segmentation | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net); check upstream license |
| `u2net` | [u2net.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx) | General use cases | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net); check upstream license |
| `u2netp` | [u2netp.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx) | Lightweight version of u2net | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net); check upstream license |
| `bria-rmbg` | [bria-rmbg-2.0.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx) | **Default.** BRIA AI's state-of-the-art RMBG-2.0 background-removal model. About 1.02 GB and runs at 1024x1024, so it is slower than u2net; pass `-m u2net` for a smaller, faster model with blockier edges. RMBG-2.0 is released under a [BRIA license](https://huggingface.co/briaai/RMBG-2.0) that requires a paid agreement for commercial use | [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0); BRIA license, paid agreement required for commercial use |
| `ben3` | [ben3.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/ben3.onnx) | Prama LLC's open BEN3 foreground mask generator (MIT), mirrored from the [FP32 ONNX export by Crealika](https://huggingface.co/Crealika/BEN3-ONNX/tree/39eec8b229faabf547c4952993288dcf81dc3309). Runs at 1024x1024 (~434 MB), faster and lighter than birefnet-general. Its weights include Meta's DINOv3 encoder, so they are also subject to the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md) (no military, nuclear, espionage or weapons use; redistribution must include that license) | [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3); MIT plus DINOv3 License terms |
| `ben_custom` | None; requires `model_path` | Custom BEN-architecture model, 1024x1024 with mean 0.5 and std 1.0 | You supply the weights; check their license |
| `withoutbg` | [API](https://api.withoutbg.com/v1.0/alpha-channel) / [website](https://withoutbg.com/) | Cloud API backend; no local model. Requires `WITHOUTBG_API_KEY` or `api_key`; maximum upload is 20 MB after PNG encoding; images are sent to withoutBG's servers. [Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=models) | Subject to withoutBG's terms of service |
| `atlascloud` | [API](https://www.atlascloud.ai) | Cloud API backend; no local model. Requires `ATLASCLOUD_API_KEY` or `api_key`; default model is `midjourney/v8.2/remove-background`, overridden with `model` or `ATLASCLOUD_MODEL`. Requests are asynchronous and can take over a minute; maximum upload is 20 MB after PNG encoding; images are sent to Atlas Cloud's servers | Subject to Atlas Cloud's terms of service |

Model weights carry their own licenses, independent of rembg's MIT license.
In particular, `bria-rmbg` (RMBG-2.0) requires a paid agreement for commercial
use under the BRIA license, and `ben3` includes Meta's DINOv3 encoder and is
subject to the DINOv3 License (no military, nuclear, espionage or weapons use;
redistribution must include that license). Check the linked upstream source
before using any model commercially.

### ViTMatte checkpoints

ViTMatte is an edge refiner used by `-vm`, not a registered segmentation
session. Its checkpoints are downloaded on first use into
`$REMBG_HOME/models/vitmatte/`:

| Checkpoint | Download | Notes |
| --- | --- | --- |
| `small-distinctions-646` | [vitmatte-small-distinctions-646.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vitmatte-small-distinctions-646.onnx) | Default; ~110 MB |
| `small-composition-1k` | [vitmatte-small-composition-1k.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vitmatte-small-composition-1k.onnx) | ~110 MB |
| `base-distinctions-646` | [vitmatte-base-distinctions-646.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vitmatte-base-distinctions-646.onnx) | ~380 MB |
| `base-composition-1k` | [vitmatte-base-composition-1k.onnx](https://github.com/danielgatis/rembg/releases/download/v0.0.0/vitmatte-base-composition-1k.onnx) | ~380 MB |

## Environment variables

| Variable | Description |
| --- | --- |
| `REMBG_HOME` | Root directory for rembg data. Models live under `$REMBG_HOME/models/<model>/`. Defaults to `$XDG_DATA_HOME/rembg` if `XDG_DATA_HOME` is set, otherwise `~/.rembg`. |
| `XDG_DATA_HOME` | Base data directory used when `REMBG_HOME` is not set. The current home becomes `$XDG_DATA_HOME/rembg` and the legacy home becomes `$XDG_DATA_HOME/.u2net`. |
| `U2NET_HOME` | Deprecated. Still honored and takes precedence over `REMBG_HOME` when set, so existing setups keep working. Prefer `REMBG_HOME`. |
| `REMBG_DEFAULT_MODEL` | Default model for HTTP server requests that omit `model`. Must be an allowed model name for the server configuration (local models, or remote models when `--allow-remote-models` is set); empty or invalid values fall back to `bria-rmbg`. |
| `MODEL_CHECKSUM_DISABLED` | When set (for example `MODEL_CHECKSUM_DISABLED=1`), disables hash verification for downloaded models. Useful for using custom or converted model files without rembg re-downloading the originals. |
| `OMP_NUM_THREADS` | Number of threads used by ONNX Runtime for inference when threads are not explicitly configured (for example when `rembg s` is run without `--threads`). |
| `WITHOUTBG_API_KEY` | API key for the `withoutbg` cloud session. [Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=env). |
| `ATLASCLOUD_API_KEY` | API key for the `atlascloud` cloud session. |
| `ATLASCLOUD_MODEL` | Atlas Cloud model used by the `atlascloud` session. Defaults to `midjourney/v8.2/remove-background`. |
| `REQUESTS_CA_BUNDLE` | Custom CA bundle path for model downloads. Checked first, then `CURL_CA_BUNDLE`, then `SSL_CERT_FILE`. |
| `CURL_CA_BUNDLE` | Custom CA bundle path for model downloads. Checked after `REQUESTS_CA_BUNDLE` and before `SSL_CERT_FILE`. |
| `SSL_CERT_FILE` | Custom CA bundle path for model downloads. Checked last. |

## Model storage and migration

Each model gets its own directory under `$REMBG_HOME/models/`:

```text
$REMBG_HOME/
└── models/
    ├── u2net/
    │   └── u2net.onnx
    ├── birefnet-general/
    │   └── birefnet-general.onnx
    ├── birefnet-general-fp16/
    │   └── birefnet-general-fp16.onnx
    ├── sam/
    │   ├── sam_vit_b_01ec64.encoder.onnx
    │   └── sam_vit_b_01ec64.decoder.onnx
    └── vitmatte/
        └── vitmatte-small-distinctions-646.onnx
```

Earlier versions put every model directly in `~/.u2net/` (or `$U2NET_HOME`),
regardless of architecture. That directory is still read as a fallback, so
upgrading never re-downloads a model you already have. New downloads always go
to the per-model layout above.

To move existing downloads across:

```bash
rembg m --dry-run     # show what would move
rembg m               # copy into the new layout, leaving the originals alone
rembg m --delete-source
```

The originals are kept unless you pass `--delete-source`, so a partial run
cannot lose a multi-gigabyte download. Interrupted downloads leave temporary
files behind; `--clean-orphans` removes leftover `tmp*` files from the legacy
directory.

## Custom model files

If you need to use a modified version of a model (for example, converted to a
different ONNX IR version for compatibility with an older CUDA toolkit), you
can prevent rembg from overwriting it:

1. Set `MODEL_CHECKSUM_DISABLED=1`.
2. Place your custom `.onnx` file in that model's directory (for example
   `~/.rembg/models/u2net/u2net.onnx`) with the expected filename.
3. Rembg detects the existing file and uses it without re-downloading.

For custom architectures, use one of the custom sessions (`u2net_custom`,
`dis_custom`, or `ben_custom`) and pass `model_path` through `-x`, the HTTP
`extras` parameter, or `SessionOptions.model_path`:

```bash
rembg i -m u2net_custom \
  -x '{"model_path": "~/.rembg/models/u2net/u2net.onnx"}' \
  path/to/input.png path/to/output.png
```

`model_path` must resolve inside `$REMBG_HOME` or the legacy home directory.
Paths outside those roots, traversal sequences, sibling-prefix paths such as
`/data/rembg-evil`, and symlinks that escape the root are rejected. `~` is
expanded before validation.

## Security notes

- **Remote models are off by default in the HTTP server.** `withoutbg` and
  `atlascloud` are rejected unless the server is started with
  `--allow-remote-models`, because a request without its own `api_key` would
  bill the API key in the server's environment. Do not enable this on an
  untrusted network unless you intend to fund those calls.
- **SSRF protection for `GET /api/remove?url=...`.** Only `http` and `https`
  URLs are allowed. The hostname is resolved and every resolved address is
  checked; private, loopback, link-local, reserved, multicast, and unspecified
  addresses are blocked. IPv6 transition addresses are unwrapped and both the
  wrapper and any embedded IPv4 address must be public, covering IPv4-mapped
  (`::ffff:0:0/96`), 6to4 (`2002::/16`), Teredo (`2001::/32`), and NAT64
  (`64:ff9b::/96`) addresses. Connections are pinned to the validated IP to
  prevent DNS rebinding, every redirect is re-validated (up to 4 redirects /
  5 HTTP requests for URL fetches; model downloads allow up to 5 redirects),
  and the downloaded body is limited to 50 MiB.
- **Extras allowlist.** Both the CLI and the HTTP API accept only the 13 keys
  listed in [Extras allowlist](#extras-allowlist). Malformed JSON, non-object
  values, unknown keys, and wrong value types are rejected before a model is
  loaded. Session-affecting extras are part of the session cache key;
  prediction-only extras reuse the cached session. HTTP `extras` is capped at
  256 KiB and the server ignores client-supplied `session_replicas` (it always
  uses server configuration, capped at 8).
- **Model names and parameters are validated.** HTTP `model` values must match
  a registered model name exactly, with remote models excluded unless enabled.
  `af`, `ab`, and `ae` are bounded to `0` to `255`; `bgc` must contain three or
  four integers from `0` to `255`; SAM prompts are schema-checked; `sam_model`
  and `vitmatte_model` are allowlisted before they reach a URL or file path.
- **Upload and memory limits.** `POST /api/remove` streams multipart data with
  at most 50 MiB of image data, 1 MiB of non-file form overhead, 32 form fields
  (including `file`), and a 256 KiB `extras` field; size-limit violations return
  `413` and exceeding the field-count cap returns `400`.
  URL-fetched images and cloud API uploads are limited to 50 MiB and 20 MiB
  (after PNG encoding) respectively. Decoded images are capped at 32,768 px per
  side, 16,000,000 pixels, and 512 MiB before allocation; heavy operations have
  lower budgets (12M pixels for matting/foreground/SAM/cloth, 768 MiB estimated
  foreground working set, 512 MiB SAM warp memory, 16M pixels for postprocess)
  and return a clean error instead of allocating multi-GiB buffers. Body reads
  time out after 30 s (`408`), admission is bounded (`max_in_flight` default 64,
  `503` + `Retry-After`), request processing times out after 300 s (`504`), and
  a timed-out blocking task keeps its admission permit until it finishes.
  Server-side DNS resolution for URL fetches and Atlas Cloud output URLs is
  bounded to 10 s.
- **Path validation.** `model_path` is canonicalized with symlinks resolved and
  must stay within `$REMBG_HOME` or the legacy home. Traversal, sibling-prefix
  paths, and symlink escapes are refused.
- **Download integrity.** Model files are fetched over HTTPS (loopback HTTP is
  allowed only for local tests), redirects are limited to 5 hops with
  HTTPS-to-HTTP downgrades rejected, downloads are capped at 4 GiB, and files
  are verified against pinned SHA-256 or MD5 digests (SAM files are pinned by
  MD5), then atomically moved into place. Existing regular/ViTMatte/SAM files
  are re-verified before reuse; converted fp16 outputs and assembled SAM
  `vit_h` sidecars carry atomic SHA-256 sidecar metadata and reject symlinked
  or mismatched files. `MODEL_CHECKSUM_DISABLED` is an explicit opt-out for
  custom files. Atlas Cloud output URLs must be `https` and pass the same
  public-IP/DNS-pinned SSRF guard as URL fetches (private, loopback, link-local,
  reserved, metadata and transition addresses are rejected).
- **Bounded session cache and ViTMatte.** The server keeps at most
  `--max-sessions` model sessions in a bounded LRU cache (default 8). Concurrent
  misses for the same key share a single build, pending builds are capped, and
  failed builds are not cached. Each local model may lazily add up to its
  replica cap (default one session; explicit `--threads`/`--session-replicas`
  enables a capped pool with FIFO slot handoff, and `--session-replicas` is
  capped at 8). ViTMatte sessions use a bounded 2-variant LRU cache with
  single-flight loading and follow the server's thread/replica settings.
- **CORS.** The server allows cross-origin requests from any origin but
  disables credentials, so browser cookies and ambient credentials are not
  exposed.
- **Docker.** The container images run as a non-root user and store models in
  the `/data/rembg` volume (`REMBG_HOME=/data/rembg`). `docker-compose.yml`
  additionally uses a read-only root filesystem with a `/tmp` tmpfs, drops all
  capabilities, sets `no-new-privileges`, enables `init`, applies CPU/memory
  limits, and binds to `127.0.0.1` by default.
- **Secrets.** Do not commit API keys, `.env` files, or model credentials. Pass
  keys through environment variables or request extras and keep
  `--allow-remote-models` disabled on public servers.

## Docker

The root `Dockerfile` builds a CPU image for local or self-hosted use.

### CPU image

Build the image:

```bash
docker build -t rembg .
```

The image builds the release `rembg` binary, copies any ONNX Runtime shared
libraries produced by `ort-sys` into `/usr/local/lib`, and runs as a non-root
user with `REMBG_HOME=/data/rembg`. Models are not baked into the image; they
are downloaded on first use or ahead of time with `rembg d`. The default
command starts the HTTP server on port 7000.

Run a one-off CLI command:

```bash
docker run --rm -v "$PWD:/data" -v rembg_models:/data/rembg rembg \
  i /data/input.png /data/output.png
```

Pre-download a model into the named volume:

```bash
docker run --rm -v rembg_models:/data/rembg rembg d bria-rmbg
```

Run the server:

```bash
docker run --rm -p 7000:7000 -v rembg_models:/data/rembg rembg
```

Or use Docker Compose (CPU service plus a commented GPU service):

```bash
docker compose up --build
```

The compose service runs with a read-only root filesystem, a writable
`/data/rembg` volume, a `/tmp` tmpfs, `init`, all capabilities dropped,
`no-new-privileges`, and resource limits (2 CPUs, 4 GB memory). It binds to
`127.0.0.1:${PUBLIC_PORT:-7000}` by default; set `PUBLIC_PORT` to change the
host port, and edit the port mapping if you need another interface. The slim
runtime image does not include `curl` or `wget`, so no container `HEALTHCHECK`
is defined; probe `GET /healthz` from the host, for example:

```bash
curl -fsS http://127.0.0.1:7000/healthz
```

The container runs as a non-root user. When bind-mounting a host directory
instead of a named volume, make sure it is writable by the container user.

### NVIDIA CUDA GPU image

Requirements: a host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed and an NVIDIA GPU with a compatible driver.

Build the GPU image:

```bash
docker build -t rembg-nvidia-cuda-cudnn-gpu -f Dockerfile_nvidia_cuda_cudnn_gpu .
```

The GPU Dockerfile builds with the `cuda` feature (`rembg-core/cuda` via the
`rembg-cli` feature forwarding) and uses CUDA 13/cuDNN base images matching the
ONNX Runtime 1.31 prebuilt binaries downloaded by `ort-sys` 2.0.0-rc.15. The
image is much larger than the CPU image and does not include model weights.

Run the container:

```bash
docker run --rm -it --gpus all \
  -v "$PWD:/data" -v rembg_models:/data/rembg \
  rembg-nvidia-cuda-cudnn-gpu \
  i -m birefnet-general /data/input.png /data/output.png
```

Tips:

- Use a named volume or writable host directory for `/data/rembg` so models
  are not re-downloaded for every container.
- If an accelerator is requested but ONNX Runtime cannot load it, rembg logs a
  warning and falls back to CPU.
- If your workload needs CUDA math libraries not present in the runtime image,
  switch the runtime base in `Dockerfile_nvidia_cuda_cudnn_gpu` to the matching
  `-cudnn-devel-ubuntu24.04` image.

## Testing and load testing

Run the workspace test suite:

```bash
cargo test --workspace --all-targets --locked
```

The suite includes unit tests and integration tests that build and run real
tiny ONNX models through ONNX Runtime, Pillow-generated resize golden cases,
pymatting matting goldens, and structural ONNX FP16 converter tests, so the
inference path is exercised without downloading the multi-gigabyte production
checkpoints. Tests isolate environment variables and temporary model
directories. See [BENCHMARKS.md](BENCHMARKS.md) for committed golden-test
scope, offline real-model parity, resize/matting measurements, and historical
load-test and container benchmark results (raw reports are not committed).

Run formatting and lint checks locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --lib --bins --locked -- -D warnings -A clippy::pedantic
cargo clippy --workspace --all-targets --locked
```

### 1,000,000-request load test

A real HTTP load generator lives in `crates/rembg-loadtest`, and the full
procedure is documented in [docs/LOAD_TESTING.md](docs/LOAD_TESTING.md). In
short:

1. Build release binaries with `cargo build --release --workspace --locked`.
2. Pre-download the model you want to benchmark with `rembg d <model>`.
3. Start the server with `rembg s` and the desired `--max-sessions` and
   `--threads` settings.
4. Run the load generator against the server (see
   [docs/LOAD_TESTING.md](docs/LOAD_TESTING.md) for the exact command line,
   tuning, and reporting instructions).

A historical pre-fix 500,000-request tiny-model stability soak with real ONNX
inference (500,000/500,000 successes, 0 failures, 358.9 req/s) and a post-fix
5,000-request run (5,000/5,000 successes, 0 failures) are documented in
[BENCHMARKS.md](BENCHMARKS.md); the two runs are not directly comparable. Raw
reports are not committed. These runs verify HTTP/pipeline stability rather
than production model throughput. A 1,000,000-request run uses the same script
with its default parameters and has not been run yet.

### Continuous integration

The Rust CI workflow is `.github/workflows/ci.yml`. It runs formatting,
Clippy (warnings denied for library and binary targets), an MSRV check on Rust
1.92.0, the test matrix on Ubuntu, Windows, and macOS 15 (arm64), a Windows
DirectML feature compile check, a RustSec security audit, a real-model
`u2netp` parity job, a release build, and a Docker build with a CLI
`rembg --version` smoke test plus an HTTP API smoke test using the checked-in
tiny ONNX model. Tagged releases are built by `.github/workflows/release.yml`
for Linux, Windows, and macOS arm64 with SHA-256 checksums and an SPDX JSON
SBOM; artifact signing/provenance is not configured yet.

## Project structure

```text
.
├── crates/
│   ├── rembg-core/       Core library: sessions, models, downloads, image ops, matting, SAM, ViTMatte, remote APIs
│   ├── rembg-server/     Axum HTTP server: /api/remove, docs, OpenAPI, UI, SSRF protection, session cache
│   ├── rembg-cli/        `rembg` binary: i, p, b, s, d, m subcommands
│   └── rembg-loadtest/   HTTP load generator for large-scale verification
├── docs/
│   ├── ARCHITECTURE.md   Workspace architecture and module map
│   └── LOAD_TESTING.md   Load test procedure and reporting
├── examples/             Sample input images and expected cutouts
├── Dockerfile            CPU Docker image
├── Dockerfile_nvidia_cuda_cudnn_gpu
├── docker-compose.yml    CPU service with an optional commented GPU service
├── Cargo.toml            Workspace manifest
├── BENCHMARKS.md         Measured parity, load-test and container benchmark results
├── LICENSE.txt           MIT license
├── README.md             This file
└── USAGE.md              Rust library usage examples
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the crate and module map.

## Python to Rust migration and compatibility

This repository is a complete Rust port of the Python `rembg` project. The
Rust implementation keeps the observable contracts of the Python tool:

- **CLI.** The same subcommands (`i`, `p`, `b`, `s`, `d`, `m`) and flags,
  including the default `bria-rmbg` model, `-x` extras, `-bgc` background
  color, watch mode, usage-cost confirmation, and `--version`/`-V`.
- **HTTP API.** The same `/api/remove` GET and POST endpoints, `/api` docs,
  `/openapi.json`, `/healthz`, `/` UI, query/form parameters, CORS behavior,
  upload limit,
  SSRF protections, remote-model opt-in, and bounded session cache. The server
  is implemented with Axum instead of FastAPI/Gradio, and the UI is built into
  the server without a Python runtime.
- **Model registry and storage.** The same 24 registered model names, model
  URLs, checksums, per-model layout, legacy `~/.u2net` fallback, environment
  variables (`REMBG_HOME`, `XDG_DATA_HOME`, `U2NET_HOME`,
  `REMBG_DEFAULT_MODEL`, `MODEL_CHECKSUM_DISABLED`, `OMP_NUM_THREADS`, cloud
  API variables, and CA bundle variables), and `rembg m` migration behavior.
- **Library API.** Python's `remove()` and `new_session()` map to
  `rembg_core::remove_image`, `remove_bytes`, `remove_to_png`, and
  `new_session`. Options are passed with `RemoveOptions`, `SessionOptions`,
  and `PredictOptions` instead of keyword arguments. Images are
  `image::DynamicImage` values instead of PIL images; `remove_bytes` and
  `remove_to_png` produce PNG bytes.
- **Matting.** Closed-form alpha matting, multilevel foreground estimation,
  mask post-processing, ViTMatte refinement, and SAM prompting are implemented
  natively in Rust without NumPy, SciPy, pymatting, or Pillow. Resampling and
  luma conversion match Pillow's fixed-point math; input normalization uses
  Python's f64 literals and 16-bit inputs use their high byte like Python.
  Measured `u2netp` parity on the four checked-in fixtures is exact (0 diff
  for alpha and RGB against Python), and a 16-bit RGB PNG reproducer also
  matched Python exactly after the high-byte conversion fix. Other models and
  execution providers may still differ slightly.
- **FP16 conversion.** `birefnet-general-fp16` converts the float32 model to
  float16 on first use with the pure-Rust ONNX converter, so the Python
  `onnx`/`onnxconverter-common` extras are not needed.
- **Images and orientation.** `remove_bytes` and `image_ops::load_image_file`
  apply EXIF orientation automatically. When using `remove_image` with a
  `DynamicImage` loaded elsewhere (for example `image::open`), apply EXIF
  orientation yourself or load with `image_ops::load_image_file` if
  orientation matters.
- **Extras and errors.** Unknown extras keys, malformed extras, invalid
  `bgc`, and unknown model names are rejected with explicit errors before model
  loading. Invalid `sam_model` and `vitmatte_model` names are also rejected
  with explicit errors, but validation may happen during session build or when
  ViTMatte runs rather than at initial argument parsing.

To migrate an existing Python setup, keep your model directory (`REMBG_HOME` or
legacy `~/.u2net`) and run `rembg m --dry-run` before migrating files. Replace
`pip install "rembg[cpu,cli]"` with a Cargo build or
`cargo install --path crates/rembg-cli --locked`, and replace Python API calls
with the Rust examples in [USAGE.md](USAGE.md).

## License

Copyright (c) 2020-present [Daniel Gatis](https://github.com/danielgatis).

Licensed under the [MIT License](./LICENSE.txt).

Model weights carry their own licenses, independent of rembg's MIT license. In
particular, `bria-rmbg` (RMBG-2.0) requires a paid agreement for commercial use
under the BRIA license, and `ben3` includes Meta's DINOv3 encoder and is subject
to the DINOv3 License. Check the linked upstream source for every model before
commercial use.
