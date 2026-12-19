# Using rembg as a Rust library

This guide mirrors the original `rembg` usage examples using the Rust
`rembg-core` crate. Add the dependencies to your `Cargo.toml`:

```toml
[dependencies]
image = "0.25"
rembg-core = { path = "crates/rembg-core" }
serde_json = "1.0"
```

The examples below return `Result<(), Box<dyn std::error::Error>>` so they can
be pasted into a binary's `main` function.

## Load the image

Use the `image` crate for a `DynamicImage`:

```rust
use image::DynamicImage;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input_path = "input.png";
    let output_path = "output.png";

    let input: DynamicImage = image::open(input_path)?;

    println!("Loaded {}x{} image", input.width(), input.height());
    let _ = output_path;
    Ok(())
}
```

`image::open` decodes the image without applying EXIF orientation. To match
`remove_bytes` and the CLI, load with `rembg_core::image_ops::load_image_file`,
which applies EXIF orientation automatically:

```rust
use std::path::Path;
use rembg_core::image_ops::load_image_file;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = load_image_file(Path::new("input.png"))?;
    println!("Loaded {}x{} image", input.width(), input.height());
    Ok(())
}
```

## Removing the background

### Without additional arguments

The default model is `bria-rmbg`. Create a session with that model and pass
default `RemoveOptions`:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input_path = "input.png";
    let output_path = "output.png";

    let input = rembg_core::image_ops::load_image_file(std::path::Path::new(input_path))?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;
    let output = remove_image(&input, session.as_ref(), &RemoveOptions::default())?;

    output.save(output_path)?;
    Ok(())
}
```

### Input and output as bytes

`remove_bytes` decodes encoded image bytes, applies EXIF orientation, runs the
model and cutout pipeline, and returns PNG bytes:

```rust
use std::fs;
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let session = new_session("bria-rmbg", &SessionOptions::default())?;
    let input = fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    fs::write("output.png", output)?;
    Ok(())
}
```

To force PNG output from an already decoded image, use `remove_to_png`:

```rust
use rembg_core::{new_session, remove_to_png, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;
    let png = remove_to_png(&input, session.as_ref(), &RemoveOptions::default())?;
    std::fs::write("output.png", png)?;
    Ok(())
}
```

### With a specific model

Pass a registered model name to `new_session`:

```rust
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_name = "isnet-general-use";
    let session = new_session(model_name, &SessionOptions::default())?;
    let input = std::fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    std::fs::write("output.png", output)?;
    Ok(())
}
```

### Processing multiple image files

By default, creating a session loads the model, which is a large bottleneck
when processing many images. Create the session once and reuse it:

```rust
use std::fs;
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_name = "u2netp";
    let session = new_session(model_name, &SessionOptions::default())?;
    let options = RemoveOptions::default();

    for entry in fs::read_dir("path/to/folder")? {
        let path = entry?.path();
        if !path.is_file() || path.extension().and_then(|ext| ext.to_str()) != Some("png") {
            continue;
        }

        let output_path = path.with_extension("out.png");
        let input = fs::read(&path)?;
        let output = remove_bytes(&input, session.as_ref(), &options)?;
        fs::write(&output_path, output)?;
    }

    Ok(())
}
```

### With alpha matting

Alpha matting is a post-processing step that can improve soft edges:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        alpha_matting: true,
        alpha_matting_foreground_threshold: 270,
        alpha_matting_background_threshold: 20,
        alpha_matting_erode_size: 11,
        ..RemoveOptions::default()
    };

    let output = remove_image(&input, session.as_ref(), &options)?;
    output.save("output.png")?;
    Ok(())
}
```

### Only mask

If you only want the mask, set `only_mask`:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        only_mask: true,
        ..RemoveOptions::default()
    };

    let mask = remove_image(&input, session.as_ref(), &options)?;
    mask.save("mask.png")?;
    Ok(())
}
```

### With post processing

Set `post_process_mask` to smooth and threshold the mask:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        post_process_mask: true,
        ..RemoveOptions::default()
    };

    let output = remove_image(&input, session.as_ref(), &options)?;
    output.save("output.png")?;
    Ok(())
}
```

### Replacing the background color

Set `bgcolor` to composite the cutout over a solid RGBA color:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        bgcolor: Some([255, 255, 255, 255]),
        ..RemoveOptions::default()
    };

    let output = remove_image(&input, session.as_ref(), &options)?;
    output.save("output.png")?;
    Ok(())
}
```

### Decontaminating soft edges

Set `decontaminate` to remove background color fringing from semi-transparent
pixels without changing the alpha channel:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        decontaminate: true,
        ..RemoveOptions::default()
    };

    let output = remove_image(&input, session.as_ref(), &options)?;
    output.save("output.png")?;
    Ok(())
}
```

### ViTMatte edge refinement

Set `vitmatte` to refine the mask with ViTMatte. Optionally choose a checkpoint
with `vitmatte_model`:

```rust
use rembg_core::{new_session, remove_image, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;

    let options = RemoveOptions {
        vitmatte: true,
        vitmatte_model: Some("base-distinctions-646".to_owned()),
        ..RemoveOptions::default()
    };

    let output = remove_image(&input, session.as_ref(), &options)?;
    output.save("output.png")?;
    Ok(())
}
```

`vitmatte` takes precedence over `alpha_matting`. Available checkpoints are
`small-distinctions-646` (default), `small-composition-1k`,
`base-distinctions-646`, and `base-composition-1k`.

To apply the mask as alpha without decontaminating the foreground color, set
`putalpha: true` in `RemoveOptions` or pass `"putalpha": true` through extras.

## Prompting SAM

Pass `sam_prompt` through `PredictOptions` for a single prediction. To try
several prompts on the same image, create a `SamSession` and call
`prepare_image` once, then reuse the returned `PreparedSamImage` with different
prompts. `PreparedSamImage::predict` returns one grayscale mask per call.
Omitting the prompt uses a foreground point at the center of the image.

Points use `[x, y]` pixel coordinates and label `1` for foreground or `0` for
background. Rectangles use `{"type": "rectangle", "data": [x1, y1, x2, y2]}`.
`remove_bytes` and `load_image_file` apply EXIF orientation automatically, so
coordinates match the loaded image.

```rust
use std::path::Path;
use rembg_core::sam::SamSession;
use rembg_core::{new_session, remove_image, PredictOptions, RemoveOptions, SessionOptions};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let photo = rembg_core::image_ops::load_image_file(Path::new("examples/plants-1.jpg"))?;
    let first_prompt = json!([
        {"type": "point", "data": [724, 740], "label": 1}
    ]);
    let second_prompt = json!([
        {"type": "point", "data": [724, 740], "label": 1},
        {"type": "point", "data": [450, 700], "label": 0}
    ]);

    // One-shot prediction through the generic session API.
    let session = new_session("sam", &SessionOptions::default())?;
    let options = RemoveOptions {
        only_mask: true,
        predict: PredictOptions {
            sam_prompt: Some(first_prompt.clone()),
            ..PredictOptions::default()
        },
        ..RemoveOptions::default()
    };
    let one_shot_mask = remove_image(&photo, session.as_ref(), &options)?;
    one_shot_mask.save("one-shot-mask.png")?;

    // Reuse the encoder embedding for several prompts.
    let sam = SamSession::new(&SessionOptions::default())?;
    let prepared = sam.prepare_image(&photo)?;
    let first_mask = prepared.predict(Some(&first_prompt))?;
    let second_mask = prepared.predict(Some(&second_prompt))?;
    first_mask[0].save("first-mask.png")?;
    second_mask[0].save("second-mask.png")?;

    Ok(())
}
```

Select another SAM checkpoint or the quantized variant with `SessionOptions`:

```rust
use rembg_core::SessionOptions;

fn main() {
    let options = SessionOptions {
        sam_model: Some("sam_vit_b_01ec64".to_owned()),
        sam_quant: true,
        ..SessionOptions::default()
    };

    let _ = options;
}
```

## withoutBG cloud API

[Get 50 free credits with signup](https://withoutbg.com/signup?ref=rembg&utm_medium=readme&utm_content=python).
[Sample results](https://withoutbg.com/pro-model-api/results?ref=rembg&utm_medium=readme&utm_content=python).

Pass `api_key` through `SessionOptions`, or set `WITHOUTBG_API_KEY` and omit
`api_key`:

```rust
use std::fs;
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = SessionOptions {
        api_key: Some("sk_...".to_owned()),
        ..SessionOptions::default()
    };
    let session = new_session("withoutbg", &options)?;
    let input = fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    fs::write("output.png", output)?;
    Ok(())
}
```

Images are sent to withoutBG's servers and must be at most 20 MB after PNG
encoding.

## Atlas Cloud API

Pass `api_key` through `SessionOptions`, or set `ATLASCLOUD_API_KEY` and omit
`api_key`. Choose a model with `model` or `ATLASCLOUD_MODEL`; the default is
`midjourney/v8.2/remove-background`. Atlas Cloud requests are asynchronous and
can take over a minute per image.

```rust
use std::fs;
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = SessionOptions {
        api_key: Some("apikey-...".to_owned()),
        model: Some("midjourney/v8.1/remove-background".to_owned()),
        timeout: Some(60.0),
        poll_timeout: Some(180.0),
        ..SessionOptions::default()
    };
    let session = new_session("atlascloud", &options)?;
    let input = fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    fs::write("output.png", output)?;
    Ok(())
}
```

Images are sent to Atlas Cloud's servers and must be at most 20 MB after PNG
encoding.

## Custom model files

Use `u2net_custom`, `dis_custom`, or `ben_custom` with `model_path` in
`SessionOptions`. The path must resolve inside `$REMBG_HOME` or the legacy
`~/.u2net` home directory:

```rust
use std::fs;
use std::path::PathBuf;
use rembg_core::{new_session, remove_bytes, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = SessionOptions {
        model_path: Some(PathBuf::from("~/.rembg/models/u2net/u2net.onnx")),
        ..SessionOptions::default()
    };
    let session = new_session("u2net_custom", &options)?;
    let input = fs::read("input.png")?;
    let output = remove_bytes(&input, session.as_ref(), &RemoveOptions::default())?;
    fs::write("output.png", output)?;
    Ok(())
}
```

To replace a standard model file with your own version, set
`MODEL_CHECKSUM_DISABLED=1` and place the file in that model's directory with
the expected filename. Rembg will use the existing file without re-downloading.

## Parsing extras and bgcolor

The CLI and HTTP server use `parse_extras` and `parse_bgcolor` to validate
untrusted input. You can use the same helpers in your own application:

```rust
use rembg_core::{parse_bgcolor, parse_extras, RemoveOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parsed = parse_extras(Some(
        r#"{"vitmatte_model": "base-distinctions-646", "putalpha": true}"#,
    ))?;
    let options = RemoveOptions {
        bgcolor: parse_bgcolor(Some("255,255,255,255"))?,
        putalpha: parsed.putalpha,
        predict: parsed.predict,
        ..RemoveOptions::default()
    };

    let _ = parsed.session;
    let _ = options;
    Ok(())
}
```

Unknown extras keys, malformed JSON, and invalid colors are rejected with an
error before any model is loaded. `parse_bgcolor` accepts `r,g,b` or `r,g,b,a`
with values from `0` to `255`; a missing alpha means `255`.

## Session options

`SessionOptions` controls session construction:

```rust
use rembg_core::SessionOptions;

fn main() {
    let options = SessionOptions {
        model_path: None,
        providers: vec!["CPUExecutionProvider".to_owned()],
        sam_model: None,
        sam_quant: false,
        api_key: None,
        model: None,
        timeout: None,
        poll_timeout: None,
        threads: Some(4),
        session_replicas: None,
    };

    let _ = options;
}
```

`threads` sets the ONNX Runtime intra-op thread count; when unset,
`OMP_NUM_THREADS` is used if present. `session_replicas` (1..=8) optionally caps
lazy ONNX session replicas for a model; when unset, one session is used unless
an explicit thread count enables the CPU-capped automatic pool. Requested
execution providers require the matching `rembg-core` Cargo feature (`cuda`,
`rocm`, `directml`, or `openvino`).
`ort-sys` 2.0.0-rc.15 has no prebuilt ROCm archive, so `--features rocm`
requires supplying a compatible ONNX Runtime build (for example via
`ORT_LIB_PATH`). If an accelerator is requested but cannot be loaded, rembg logs
a warning and falls back to CPU.

## Save the image

For a decoded `DynamicImage`, save with the `image` crate:

```rust
use rembg_core::{new_session, remove_to_png, RemoveOptions, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = image::open("input.png")?;
    let session = new_session("bria-rmbg", &SessionOptions::default())?;
    let output = remove_to_png(&input, session.as_ref(), &RemoveOptions::default())?;
    std::fs::write("output.png", output)?;
    Ok(())
}
```

Or use `output.save("output.png")?` on a `DynamicImage` returned by
`remove_image`. `remove_bytes` and `remove_to_png` already return PNG-encoded
bytes.

## Related documentation

- [README.md](README.md) for CLI, HTTP API, models, environment variables, and
  Docker usage.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the workspace and module
  map.
