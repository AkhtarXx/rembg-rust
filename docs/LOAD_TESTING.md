# Load Testing rembg at 1,000,000 Requests

This document describes the end-to-end load-testing workstream for the Rust
`rembg` server. The goal is to verify that a real server process can handle
**1,000,000 real HTTP requests** without failures, crashes, leaked tasks, or
memory growth, while checking that every `200` response starts with the PNG
signature (a fast signature check, not a full PNG decode).

> This document describes how to run the verification and how to interpret its
> report. It does **not** claim that a 1,000,000-request run has already been
> performed; the measured 500,000-request tiny-model run is documented in
> [BENCHMARKS.md](../BENCHMARKS.md), and the integration tests in
> `crates/rembg-loadtest/tests/loadtest.rs` exercise the load generator against
> a local HTTP server with small request counts.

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
   `invalid_png` failures. This is a signature-only check; it does not decode
   the PNG or validate chunks, CRCs, dimensions, or pixels.
5. **Accounting**: warmup requests (default 100) are sent first and excluded
   from all report totals. A warmup transport error or non-200 response counts
   as a warmup failure: the measured run still executes and prints its report,
   but the process exits non-zero unless `--allow-warmup-errors` is passed.
   Every measured request is accounted for as either a success or exactly one
   failure category.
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
is why the runner copies it into an isolated temporary home such as
`%TEMP%\rembg-loadtest-<guid>\models\u2net_custom\tiny.onnx` on Windows (or
the equivalent `$REMBG_HOME/models/u2net_custom/tiny.onnx` on Linux) and
passes that path in `extras.model_path`.

The repository ships this tiny model at `tests/fixtures/onnx/tiny_u2net.onnx`,
so no external tooling is needed to reproduce the load test.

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

1. Runs `cargo build --release -p rembg-cli -p rembg-loadtest --locked`
   (respects `CARGO_TARGET_DIR`; use `-TargetDir` to override, `-SkipBuild` to
   reuse existing binaries).
2. Prepares an isolated temporary `REMBG_HOME` (default
   `%TEMP%\rembg-loadtest-<guid>`; override with `-HomeDir`) and copies the
   tiny model to `...\models\u2net_custom\tiny.onnx`.
3. Sets `REMBG_HOME` to that directory (and clears `U2NET_HOME` for the child
   processes) so the run cannot touch your real model cache.
4. Starts
   `target\release\rembg.exe s --host 127.0.0.1 --port 7000 --no-ui --max-sessions 4 --log_level warn`
   with stdout/stderr redirected to log files under that temporary home.
5. Polls `http://127.0.0.1:7000/healthz` until the server responds with HTTP
   200.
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

7. Checks that the server process is still alive after the run, stops it in a
   `finally` block, parses `loadtest-1m-report.json`, verifies
   `report.requested`, `report.completed`, and `report.successes` all equal the
   requested count with zero failures, prints a PASS/FAIL summary, and exits
   `0` only when the run passed.

The measured 500,000-request run in [BENCHMARKS.md](../BENCHMARKS.md) was
invoked with `-Requests 500000`; the script default remains 1,000,000. The
script scopes `$ErrorActionPreference` around native `cargo` and
`rembg-loadtest` invocations and checks `$LASTEXITCODE` explicitly, so stderr
progress output can be redirected with `2>&1` under Windows PowerShell 5.1
without terminating the run.

Useful parameters:

```powershell
.\scripts\loadtest-1m.ps1 `
  -ModelPath C:\path\to\tiny.onnx `
  -Requests 500000 `
  -Concurrency 64 `
  -Port 7000 `
  -Warmup 100 `
  -ProgressEvery 100000 `
  -TimeoutSecs 120 `
  -ReportPath .\loadtest-1m-report.json `
  -HomeDir C:\temp\rembg-loadtest-home
```

Server logs are left at `<HomeDir>\server.stdout.log` and
`<HomeDir>\server.stderr.log` (the script prints the chosen temporary home
path) for troubleshooting.

## Running on Linux

The PowerShell runner is Windows-specific (it invokes `rembg.exe`). On Linux,
run the same two binaries directly. The load generator itself is
cross-platform:

```bash
cargo build --release -p rembg-cli -p rembg-loadtest --locked

export REMBG_HOME="$HOME/.rembg-loadtest-home"
mkdir -p "$REMBG_HOME/models/u2net_custom"
cp /path/to/tiny.onnx "$REMBG_HOME/models/u2net_custom/tiny.onnx"

./target/release/rembg s --host 127.0.0.1 --port 7000 --no-ui --max-sessions 4 --log_level warn &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

# Wait for readiness.
until curl -fsS http://127.0.0.1:7000/healthz >/dev/null 2>&1; do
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
  --verify-png              default true; checks the 8-byte PNG signature only
                            (`--no-verify-png` disables the check)
  --output <PATH>           also write the JSON report to a file
  --warmup <N>              default 100 (excluded from totals)
  --allow-warmup-errors     exit 0 even if warmup requests failed (default false)
```

If neither `--image` nor `--generate-image` is given, the embedded 2x2 PNG is
used. The file part's `Content-Type` is `image/png` or `image/jpeg` based on
the file's magic bytes (falling back to its extension). Progress and human
readable status go to **stderr**; **stdout** contains only the JSON report at
the end. `Ctrl-C` requests a graceful stop after in-flight requests finish and
still prints a partial report (which fails because `completed < requested`).
Warmup failures do not appear in the report totals; by default they make the
process exit with code `1` (pass `--allow-warmup-errors` to ignore them).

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
    signature or was 8 bytes or shorter (signature-only check, not a full
    decode).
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
- `1`: at least one measured request failed, a warmup request failed (unless
  `--allow-warmup-errors` was passed), `completed != requested` (for example
  `Ctrl-C`), or the report file could not be written. The JSON report is
  still printed to stdout.
- `2`: configuration/setup error (bad URL, unreadable image, invalid
  `--field`/`--query`, client build failure, etc.).

## Acceptance Criteria for the 1M Verification

A 1,000,000-request run is accepted only when **all** of the following hold:

- Process exit code is `0`.
- `requested == 1000000` and `completed == 1000000`.
- `successes == 1000000` and `failures` is `{}` (zero transport errors, zero
  non-200 responses, zero invalid PNG signatures).
- PNG signature verification was enabled (do not pass `--no-verify-png`).
- Warmup requests had zero transport errors and zero non-200 responses (do
  not rely on `--allow-warmup-errors` for acceptance).
- `bytes_received > 0` and `requests_per_sec > 0`.
- The server process stayed up for the whole run and was stopped cleanly by
  the runner afterward.

The integration tests (`cargo test -p rembg-loadtest --locked`) verify the
same binary end to end against a local keep-alive HTTP server for small
request counts (success, HTTP 500, invalid PNG / `--no-verify-png`, warmup
failure handling, custom fields/query/image and report file, embedded default
image). They are fast smoke tests and do not replace the 1,000,000-request
run.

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
- **`invalid_png` failures**: the server returned `200` with a body that was
  8 bytes or shorter or did not start with the PNG signature (truncated
  response, proxy error page, or wrong content). This is a signature-only
  check and does not decode the PNG; it still fails acceptance even though the
  HTTP status was `200`.
- **Latency**: p50/p95/p99 describe the full request including image decode,
  inference, mask post-processing, and PNG encode. A long tail can indicate
  lock contention, GC/allocator pressure, or ONNX Runtime thread contention.
  Because the tiny model is fast, HTTP/multipart/image work and concurrency
  overhead dominate; production models will have much higher latency.

## Expected Runtime and Throughput

Runtime is hardware- and configuration-dependent. The release build is
strongly recommended (debug builds are much slower). With the tiny ONNX model
and loopback HTTP, a modern multi-core CPU can generally sustain on the order
of hundreds to several thousand requests per second at moderate concurrency.
The measured 500,000-request run achieved 358.9 req/s (23.2 minutes); a
1,000,000-request run has not been run yet and at that rate would take roughly
46 minutes. At roughly 350–5,000 req/s, 1,000,000 requests takes about
3–48 minutes. Treat this range as a rough planning estimate, not a benchmark
or guarantee. Throughput with production models (for example `u2netp`,
`u2net`, or `bria-rmbg`) will be dramatically lower because model inference
dominates; use smaller `--requests` counts when measuring those models.
