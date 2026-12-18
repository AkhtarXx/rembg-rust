# Load Testing rembg at 1,000,000 Requests

This document describes the end-to-end load-testing workstream for the Rust
`rembg` server. The goal is to verify that a real server process can handle
**1,000,000 real HTTP requests** without failures, crashes, leaked tasks, or
memory growth, while checking that every `200` response is a valid PNG.

> This document describes how to run the verification and how to interpret its
> report. It does **not** claim that a 1,000,000-request run has already been
> performed; the integration tests in `crates/rembg-loadtest/tests/loadtest.rs`
> exercise the load generator against a local HTTP server with small request
> counts.

## What Is Verified

The load generator (`rembg-loadtest`) and the runner script verify the real
server path end to end:

1. **Real HTTP transport**: every measured request is a real `POST` over TCP to
   `/api/remove` using HTTP/1.1 keep-alive. Nothing in the load generator
   mocks `reqwest`, the HTTP server, or the request pipeline.
2. **Real API contract**: each request is a prebuilt `multipart/form-data` body
   with a `model` form field, optional extra form fields, and a `file` part
   containing a real PNG image (the embedded 2x2 PNG by default, or `--image`).
   Query parameters such as `bgc` and `extras` are appended to the URL.
3. **Real server work**: the server parses multipart uploads, looks up/builds
   the session, decodes the image, runs preprocessing, executes a real ONNX
   Runtime session, post-processes the mask, encodes a PNG, and streams it
   back.
4. **Response validation**: unless `--no-verify-png` is passed, every `200`
   response must be longer than 8 bytes and start with the PNG signature
   (`89 50 4E 47 0D 0A 1A 0A`). Invalid payloads are counted as
   `invalid_png` failures.
5. **Accounting**: warmup requests (default 100) are sent first and excluded
   from all report totals. Every measured request is accounted for as either a
   success or exactly one failure category.
6. **Bounded resources**: the generator uses a fixed number of worker tasks
   (`--concurrency`), one shared `reqwest::Client` connection pool, one
   prebuilt request body (shared as `Bytes`), and a single latency vector per
   worker. For 1,000,000 requests the latency samples occupy roughly 8 MB.
   No task or connection is spawned per request.

## Why a Tiny Real ONNX Model?

Running 1,000,000 inferences with a production model such as `bria-rmbg` or
`u2net` would take far too long (and would mostly measure model FLOPs, not
server stability). Instead, the runner uses a **tiny but real ONNX model** via
the `u2net_custom` session and the `extras` query parameter:

```text
POST /api/remove?extras=%7B%22model_path%22%3A%22...%2Ftiny.onnx%22%7D
```

The model is a genuine ONNX file loaded by ONNX Runtime with the `u2net_custom`
contract:

- input: `float32` tensor shaped `[1, 3, 320, 320]`
- output: `float32` tensor shaped `[1, 1, 320, 320]` (a mask)

It is not a stub and not a mock: ONNX Runtime loads it, runs inference for
every request, and returns a real mask that goes through the normal
post-processing and PNG encoding. Because the graph is tiny, the load test
isolates HTTP handling, multipart parsing, session caching, image
decode/encode, and pipeline stability instead of being dominated by a large
model's inference time. It is **not** a throughput benchmark for production
models; those are much slower and should be measured separately with smaller
request counts.

The model must live inside the server's model directory (`REMBG_HOME`), which
is why the runner copies it to `$env:TEMP\rembg-loadtest-home\models\u2net_custom\tiny.onnx`
on Windows (or the equivalent `$REMBG_HOME/models/u2net_custom/tiny.onnx` on
Linux) and passes that path in `extras.model_path`.

If you need to create a tiny model for local testing and `onnx` is installed
(`pip install onnx numpy`), this produces a valid model whose output varies
spatially so mask normalization stays well-defined:

```python
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 320, 320])
out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 320, 320])

mean = helper.make_node("ReduceMean", ["input"], ["mean"], axes=[1], keepdims=1)
ramp = np.linspace(0.0, 1.0, 320 * 320, dtype=np.float32).reshape(1, 1, 320, 320)
ramp_init = numpy_helper.from_array(ramp, name="ramp")
add = helper.make_node("Add", ["mean", "ramp"], ["output"])

graph = helper.make_graph([mean, add], "tiny_u2net", [inp], [out], [ramp_init])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "tiny.onnx")
```

## Running the 1,000,000-Request Test (Windows)

Prerequisites: Rust toolchain (`cargo` on `PATH`), PowerShell 5.1 or newer, and
a tiny ONNX model file. The script looks for it in this order:

1. `-ModelPath <path>`
2. `$env:REMBG_TINY_MODEL`
3. `tests\fixtures\onnx\tiny_u2net.onnx` (shipped in the repository)

If none exists, the script exits with an error explaining how to provide one.

From the repository root:

```powershell
.\scripts\loadtest-1m.ps1 -ModelPath C:\path\to\tiny.onnx
```

The script:

1. Runs `cargo build --release -p rembg-cli -p rembg-loadtest` (respects
   `CARGO_TARGET_DIR`; use `-TargetDir` to override, `-SkipBuild` to reuse
   existing binaries).
2. Prepares `$env:TEMP\rembg-loadtest-home` and copies the tiny model to
   `...\models\u2net_custom\tiny.onnx`.
3. Sets `REMBG_HOME` to that directory (and clears `U2NET_HOME` for the child
   processes) so the run cannot touch your real model cache.
4. Starts
   `target\release\rembg.exe s --host 127.0.0.1 --port 7000 --no-ui --log_level warn`
   with stdout/stderr redirected to log files under `$env:TEMP\rembg-loadtest-home`.
5. Polls `http://127.0.0.1:7000/openapi.json` and `/api` until the server
   responds with HTTP 200.
6. URL-encodes `extras={"model_path":"..."}` with `[uri]::EscapeDataString`
   and runs `rembg-loadtest` with:

   ```text
   --url http://127.0.0.1:7000/api/remove
   --requests 1000000
   --concurrency 64
   --generate-image
   --model u2net_custom
   --query extras=<url-encoded JSON>
   --warmup 100
   --progress-every 100000
   --timeout-secs 120
   --output loadtest-1m-report.json
   ```

7. Stops the server in a `finally` block, parses `loadtest-1m-report.json`,
   prints a PASS/FAIL summary, and exits `0` only when all 1,000,000 requests
   succeeded with zero failures.

Useful parameters:

```powershell
.\scripts\loadtest-1m.ps1 `
  -ModelPath C:\path\to\tiny.onnx `
  -Requests 1000000 `
  -Concurrency 64 `
  -Port 7000 `
  -Warmup 100 `
  -ProgressEvery 100000 `
  -TimeoutSecs 120 `
  -ReportPath .\loadtest-1m-report.json
```

Server logs are left at `$env:TEMP\rembg-loadtest-home\server.stdout.log` and
`server.stderr.log` for troubleshooting.

## Running on Linux

The PowerShell runner is Windows-specific (it invokes `rembg.exe`). On Linux,
run the same two binaries directly. The load generator itself is
cross-platform:

```bash
cargo build --release -p rembg-cli -p rembg-loadtest

export REMBG_HOME="$HOME/.rembg-loadtest-home"
mkdir -p "$REMBG_HOME/models/u2net_custom"
cp /path/to/tiny.onnx "$REMBG_HOME/models/u2net_custom/tiny.onnx"

./target/release/rembg s --host 127.0.0.1 --port 7000 --no-ui --log_level warn &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

# Wait for readiness (/openapi.json or /api).
until curl -fsS http://127.0.0.1:7000/openapi.json >/dev/null 2>&1 || \
      curl -fsS http://127.0.0.1:7000/api >/dev/null 2>&1; do
  sleep 0.25
done

EXTRA_ENC=$(MODEL_PATH="$REMBG_HOME/models/u2net_custom/tiny.onnx" python3 -c \
  'import json, os, urllib.parse; print(urllib.parse.quote(json.dumps({"model_path": os.environ["MODEL_PATH"]}), safe=""))')

./target/release/rembg-loadtest \
  --url http://127.0.0.1:7000/api/remove \
  --requests 1000000 \
  --concurrency 64 \
  --generate-image \
  --model u2net_custom \
  --query "extras=$EXTRA_ENC" \
  --warmup 100 \
  --progress-every 100000 \
  --timeout-secs 120 \
  --output loadtest-1m-report.json
```

`--query` values are appended to the URL **as-is**; URL-encode values that
contain JSON, spaces, or other reserved characters (as shown above and in the
PowerShell script). `--field` values are sent as multipart form fields, e.g.
`--field om=true --field a=false`.

## Load Generator CLI Reference

```text
rembg-loadtest [OPTIONS]

  --url <URL>               default http://127.0.0.1:7000/api/remove
  --requests <N>            default 1000000
  --concurrency <N>         default 64 (clamped to >= 1)
  --image <PATH>            PNG/JPEG fixture to upload
  --generate-image          use the embedded 2x2 red PNG
  --model <NAME>            default bria-rmbg (multipart `model` field)
  --field <KEY=VALUE>       extra multipart form field (repeatable)
  --query <KEY=VALUE>       extra query parameter (repeatable, sent as-is)
  --timeout-secs <N>        default 120
  --progress-every <N>      default 100000 (0 disables; printed to stderr)
  --verify-png              default true; `--no-verify-png` disables
  --output <PATH>           also write the JSON report to a file
  --warmup <N>              default 100 (excluded from totals)
```

If neither `--image` nor `--generate-image` is given, the embedded 2x2 PNG is
used. The file part's `Content-Type` is `image/png` or `image/jpeg` based on
the file's magic bytes (falling back to its extension). Progress and human
readable status go to **stderr**; **stdout** contains only the JSON report at
the end. `Ctrl-C` requests a graceful stop after in-flight requests finish and
still prints a partial report (which fails because `completed < requested`).

## Report Schema

The JSON report printed to stdout (and written to `--output`) has this shape.
Values below are illustrative only:

```json
{
  "requested": 1000000,
  "completed": 1000000,
  "successes": 1000000,
  "failures": {},
  "elapsed_secs": 123.456,
  "requests_per_sec": 8100.5,
  "bytes_received": 73000000,
  "latency_ms": {
    "mean": 7.8,
    "p50": 7.1,
    "p95": 12.4,
    "p99": 18.9,
    "max": 120.0
  }
}
```

- `requested`: measured requests requested (warmup excluded).
- `completed`: measured requests that finished (success or failure).
- `successes`: `200` responses whose body passed PNG validation (or any `200`
  when `--no-verify-png` is set).
- `failures`: object keyed by failure category; only non-zero categories are
  present, so a clean run has `{}`:
  - `transport`: connection refused/reset, timeout, DNS/TLS error, or other
    error before response headers arrived.
  - `status_<code>`: HTTP response with a non-`200` status (for example
    `status_500` or `status_400`).
  - `invalid_png`: `200` response whose body was missing the 8-byte PNG
    signature or was 8 bytes or shorter.
  - `other`: error reading the response body after headers arrived.
- `elapsed_secs`: wall-clock time for the measured loop only (excludes
  warmup and client/report setup), rounded to milliseconds.
- `requests_per_sec`: `completed / elapsed_secs`, rounded to 3 decimals.
- `bytes_received`: total response body bytes received for all completed HTTP
  responses.
- `latency_ms`: per-request end-to-end latency from just before sending until
  the full response body was read, over all completed measured requests
  (including failed ones). Percentiles use the nearest-rank method over the
  sorted microsecond samples.

Exit codes:

- `0`: `completed == requested`, `successes == requested`, zero failures, and
  report written successfully (if `--output` was given).
- `1`: at least one request failed, `completed != requested` (for example
  `Ctrl-C`), or the report file could not be written. The JSON report is
  still printed to stdout.
- `2`: configuration/setup error (bad URL, unreadable image, invalid
  `--field`/`--query`, client build failure, etc.).

## Acceptance Criteria for the 1M Verification

A 1,000,000-request run is accepted only when **all** of the following hold:

- Process exit code is `0`.
- `requested == 1000000` and `completed == 1000000`.
- `successes == 1000000` and `failures` is `{}` (zero transport errors, zero
  non-200 responses, zero invalid PNG bodies).
- PNG verification was enabled (do not pass `--no-verify-png`).
- `bytes_received > 0` and `requests_per_sec > 0`.
- The server process stayed up for the whole run and was stopped cleanly by
  the runner afterward.

The integration tests (`cargo test -p rembg-loadtest`) verify the same binary
end to end against a local keep-alive HTTP server for small request counts
(success, HTTP 500, invalid PNG / `--no-verify-png`, custom fields/query/image
and report file, embedded default image). They are fast smoke tests and do
not replace the 1,000,000-request run.

## Interpreting Results

- **Any `transport` failures**: inspect server logs and OS limits (ephemeral
  ports, file descriptors, firewall). With keep-alive, 64 concurrent workers
  should need only tens of connections; a large connection count or resets
  point to server/network instability.
- **`status_5xx` failures**: server-side panics, model/session errors, or
  timeouts. Check `server.stderr.log` and server stdout logs.
- **`status_4xx` failures**: request construction or server validation
  mismatch (for example malformed `extras` JSON because a query value was not
  URL-encoded, or an invalid `--field` value).
- **`invalid_png` failures**: the server returned `200` with a non-PNG body
  (truncated response, proxy error page, or wrong content). This fails
  acceptance even though the HTTP status was `200`.
- **Latency**: p50/p95/p99 describe the full request including image decode,
  inference, mask post-processing, and PNG encode. A long tail can indicate
  lock contention, GC/allocator pressure, or ONNX Runtime thread contention.
  Because the tiny model is fast, HTTP/multipart/image work and concurrency
  overhead dominate; production models will have much higher latency.

## Expected Runtime and Throughput

Runtime is hardware- and configuration-dependent. The release build is
strongly recommended (debug builds are much slower). With the tiny ONNX model
and loopback HTTP, a modern multi-core CPU can generally sustain on the order
of hundreds to several thousand requests per second at moderate concurrency;
at roughly 500–5,000 req/s, 1,000,000 requests takes about 3–35 minutes. Treat
this range as a rough planning estimate, not a benchmark or guarantee.
Throughput with production models (for example `u2netp`, `u2net`, or
`bria-rmbg`) will be dramatically lower because model inference dominates; use
smaller `--requests` counts when measuring those models.
