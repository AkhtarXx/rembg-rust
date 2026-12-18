//! API documentation page, `OpenAPI` schema and browser UI handlers.

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Response};
use rembg_core::VERSION;
use serde_json::{Map, Value, json};

use crate::AppState;

const UI_TEMPLATE: &str = include_str!("ui.html");

const DOCS_TEMPLATE: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rembg API Documentation</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f5f6f8;
      --card: #ffffff;
      --text: #1c2430;
      --muted: #5b6675;
      --border: #d8dee7;
      --accent: #2563eb;
      --code: #eef2f7;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0f141b;
        --card: #171f2a;
        --text: #e8eef6;
        --muted: #9aa7b8;
        --border: #2b3748;
        --accent: #60a5fa;
        --code: #101a29;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .wrap { max-width: 960px; margin: 0 auto; padding: 1.5rem; }
    header { margin-bottom: 1.25rem; }
    h1 { margin: 0 0 0.25rem; font-size: 1.7rem; }
    h2 { margin: 1.4rem 0 0.6rem; font-size: 1.15rem; }
    h3 { margin: 1rem 0 0.4rem; font-size: 1rem; }
    p { margin: 0.4rem 0; }
    a { color: var(--accent); }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.15rem;
      margin: 0.9rem 0;
    }
    .method {
      display: inline-block;
      min-width: 3.2rem;
      text-align: center;
      padding: 0.1rem 0.4rem;
      border-radius: 5px;
      background: var(--accent);
      color: #fff;
      font-size: 0.78rem;
      font-weight: 700;
      margin-right: 0.4rem;
    }
    code, pre {
      font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
      background: var(--code);
      border-radius: 6px;
    }
    code { padding: 0.1rem 0.3rem; font-size: 0.88em; }
    pre { padding: 0.75rem; overflow-x: auto; font-size: 0.86rem; }
    pre code { padding: 0; background: transparent; }
    table { width: 100%; border-collapse: collapse; margin: 0.5rem 0; }
    th, td { text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid var(--border); vertical-align: top; font-size: 0.92rem; }
    th { color: var(--muted); font-weight: 600; }
    ul { margin: 0.4rem 0; padding-left: 1.3rem; }
    .muted { color: var(--muted); font-size: 0.9rem; }
    nav a { margin-right: 1rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Rembg API</h1>
      <p class="muted">Version __VERSION__ · Remove image backgrounds with local or remote models.</p>
      <nav>
        <a href="/openapi.json">OpenAPI schema (/openapi.json)</a>
        __UI_LINK__
      </nav>
    </header>

    <div class="card">
      <h2>Endpoints</h2>
      <p><span class="method">GET</span><code>/api/remove</code> — remove the background from an image fetched from a URL.</p>
      <p><span class="method">POST</span><code>/api/remove</code> — remove the background from an uploaded image (<code>multipart/form-data</code> field <code>file</code>).</p>
      <p><span class="method">GET</span><code>/api</code> — this documentation page.</p>
      <p><span class="method">GET</span><code>/openapi.json</code> — machine-readable OpenAPI 3.1 schema.</p>
      <p><span class="method">GET</span><code>/healthz</code> — liveness check returning <code>{"status":"ok","version":"..."}</code>.</p>
      __UI_ENDPOINT__
      <p class="muted">Successful responses return PNG bytes with <code>Content-Type: image/png</code> and <code>Cache-Control: no-store</code>.</p>
    </div>

    <div class="card">
      <h2>Parameters</h2>
      <p><code>GET</code> reads parameters from the query string. <code>POST</code> reads <code>model</code>, <code>a</code>, <code>af</code>, <code>ab</code>, <code>ae</code>, <code>om</code>, <code>ppm</code>, <code>dc</code> and <code>vm</code> from multipart form fields (falling back to the query string), while <code>bgc</code> and <code>extras</code> are read from the query string first and then the form.</p>
      <table>
        <thead><tr><th>Parameter</th><th>Default</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td><code>url</code></td><td>required for GET</td><td>Image URL; only <code>http</code> and <code>https</code> are allowed, and private/internal addresses are blocked.</td></tr>
          <tr><td><code>file</code></td><td>required for POST</td><td>Uploaded image file (multipart form field).</td></tr>
          <tr><td><code>model</code></td><td><code>__DEFAULT_MODEL__</code></td><td>Registered model name; exact match required. Allowed models are listed below.</td></tr>
          <tr><td><code>a</code></td><td><code>false</code></td><td>Enable alpha matting.</td></tr>
          <tr><td><code>af</code></td><td><code>240</code></td><td>Alpha matting foreground threshold, 0 to 255.</td></tr>
          <tr><td><code>ab</code></td><td><code>10</code></td><td>Alpha matting background threshold, 0 to 255.</td></tr>
          <tr><td><code>ae</code></td><td><code>10</code></td><td>Alpha matting erode structure size, 0 to 255.</td></tr>
          <tr><td><code>om</code></td><td><code>false</code></td><td>Output only the mask.</td></tr>
          <tr><td><code>ppm</code></td><td><code>false</code></td><td>Post-process the mask.</td></tr>
          <tr><td><code>dc</code></td><td><code>false</code></td><td>Decontaminate edges.</td></tr>
          <tr><td><code>vm</code></td><td><code>false</code></td><td>Refine edges with ViTMatte.</td></tr>
          <tr><td><code>bgc</code></td><td>none</td><td>Background color as <code>R,G,B</code> or <code>R,G,B,A</code>, each 0 to 255.</td></tr>
          <tr><td><code>extras</code></td><td>none</td><td>JSON object using the extras allowlist (session and prediction options).</td></tr>
        </tbody>
      </table>
      <p class="muted">Boolean values accept case-insensitive <code>true/1/on/yes/t/y</code> and <code>false/0/off/no/f/n/empty</code>. Invalid parameters, unknown models, invalid colors/extras and disallowed URLs return JSON <code>{"detail": "..."}</code> client errors. Oversized uploads return <code>413</code> with plain text <code>Image exceeds maximum size.</code></p>
    </div>

    <div class="card">
      <h2>Allowed models</h2>
      <ul>
        __MODEL_LIST__
      </ul>
      <p class="muted">The default model is <code>__DEFAULT_MODEL__</code>. Remote/cloud models may be disabled on this server.</p>
    </div>

    <div class="card">
      <h2>Examples</h2>
      <h3>Upload an image</h3>
      <pre><code>curl -s -F file=@input.jpg "http://localhost:7000/api/remove" -o output.png</code></pre>
      <h3>Upload with a model and background color</h3>
      <pre><code>curl -s -F file=@input.jpg -F model=u2net \
  "http://localhost:7000/api/remove?bgc=255,255,255,255" -o output.png</code></pre>
      <h3>Remove from a URL</h3>
      <pre><code>curl -s "http://localhost:7000/api/remove?url=https://example.com/input.jpg&amp;model=isnet-general-use&amp;dc=true" -o output.png</code></pre>
      <h3>Pass extras as URL-encoded JSON</h3>
      <pre><code>curl -s -G "http://localhost:7000/api/remove" \
  --data-urlencode "url=https://example.com/input.jpg" \
  --data-urlencode "vm=true" \
  --data-urlencode 'extras={"vitmatte_model": "base-distinctions-646"}' \
  -o output.png</code></pre>
      <h3>OpenAPI schema</h3>
      <pre><code>curl -s http://localhost:7000/openapi.json</code></pre>
    </div>
  </div>
</body>
</html>
"#;

/// `GET /api` — self-contained HTML API documentation.
pub async fn api_docs(State(state): State<AppState>) -> Html<String> {
    Html(render_api_docs(&state))
}

/// `GET /openapi.json` — `OpenAPI` 3.1 document reflecting the server config.
pub async fn openapi_json(State(state): State<AppState>) -> Json<Value> {
    Json(openapi_document(&state))
}

/// `GET /` — browser UI, or 404 when the UI is disabled.
pub async fn ui(State(state): State<AppState>) -> Response {
    if !state.config.enable_ui {
        return (StatusCode::NOT_FOUND, "Not Found").into_response();
    }
    Html(render_ui(&state)).into_response()
}

pub fn render_api_docs(state: &AppState) -> String {
    let model_items = state
        .allowed_models
        .iter()
        .map(|name| {
            let escaped = escape_html(name);
            format!("<li><code>{escaped}</code></li>")
        })
        .collect::<Vec<_>>()
        .join("\n        ");
    let default_model = escape_html(&state.default_model);
    let ui_link = if state.config.enable_ui {
        r#"<a href="/">Browser UI (/)</a>"#
    } else {
        ""
    };
    let ui_endpoint = if state.config.enable_ui {
        r#"<p><span class="method">GET</span><code>/</code> — browser UI for uploading an image.</p>"#
    } else {
        ""
    };

    DOCS_TEMPLATE
        .replace("__VERSION__", VERSION)
        .replace("__DEFAULT_MODEL__", &default_model)
        .replace("__MODEL_LIST__", &model_items)
        .replace("__UI_LINK__", ui_link)
        .replace("__UI_ENDPOINT__", ui_endpoint)
}

pub fn render_ui(state: &AppState) -> String {
    let options = state
        .allowed_models
        .iter()
        .map(|name| {
            let escaped = escape_html(name);
            let selected = if name == &state.default_model {
                " selected"
            } else {
                ""
            };
            format!(r#"<option value="{escaped}"{selected}>{escaped}</option>"#)
        })
        .collect::<Vec<_>>()
        .join("\n              ");

    UI_TEMPLATE
        .replace("__MODEL_OPTIONS__", &options)
        .replace("__DEFAULT_MODEL__", &escape_html(&state.default_model))
}

pub fn openapi_document(state: &AppState) -> Value {
    let models: &[String] = state.allowed_models.as_slice();
    let default_model = &state.default_model;

    let model_schema = json!({
        "type": "string",
        "enum": models,
        "default": default_model,
        "description": "Model to use when processing image"
    });

    let get_parameters = json!([
        query_parameter(
            "url",
            true,
            "URL of the image that has to be processed.",
            json!({ "type": "string" })
        ),
        query_parameter(
            "model",
            false,
            "Model to use when processing image",
            model_schema.clone()
        ),
        query_parameter(
            "a",
            false,
            "Enable Alpha Matting",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "af",
            false,
            "Alpha Matting (Foreground Threshold)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 240 })
        ),
        query_parameter(
            "ab",
            false,
            "Alpha Matting (Background Threshold)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 10 })
        ),
        query_parameter(
            "ae",
            false,
            "Alpha Matting (Erode Structure Size)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 10 })
        ),
        query_parameter(
            "om",
            false,
            "Only Mask",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "ppm",
            false,
            "Post Process Mask",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "dc",
            false,
            "Decontaminate Edges",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "vm",
            false,
            "Refine Edges with ViTMatte",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "bgc",
            false,
            "Background Color",
            json!({ "type": "string" })
        ),
        query_parameter(
            "extras",
            false,
            "Extra parameters as JSON",
            json!({ "type": "string" })
        )
    ]);

    let post_parameters = json!([
        query_parameter(
            "model",
            false,
            "Model to use when processing image",
            model_schema.clone()
        ),
        query_parameter(
            "a",
            false,
            "Enable Alpha Matting",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "af",
            false,
            "Alpha Matting (Foreground Threshold)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 240 })
        ),
        query_parameter(
            "ab",
            false,
            "Alpha Matting (Background Threshold)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 10 })
        ),
        query_parameter(
            "ae",
            false,
            "Alpha Matting (Erode Structure Size)",
            json!({ "type": "integer", "minimum": 0, "maximum": 255, "default": 10 })
        ),
        query_parameter(
            "om",
            false,
            "Only Mask",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "ppm",
            false,
            "Post Process Mask",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "dc",
            false,
            "Decontaminate Edges",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "vm",
            false,
            "Refine Edges with ViTMatte",
            json!({ "type": "boolean", "default": false })
        ),
        query_parameter(
            "bgc",
            false,
            "Background Color",
            json!({ "type": "string" })
        ),
        query_parameter(
            "extras",
            false,
            "Extra parameters as JSON",
            json!({ "type": "string" })
        )
    ]);

    let mut form_properties = Map::new();
    form_properties.insert(
        "file".to_owned(),
        json!({
            "type": "string",
            "format": "binary",
            "description": "Image file (byte stream) that has to be processed."
        }),
    );
    form_properties.insert("model".to_owned(), model_schema);
    form_properties.insert(
        "a".to_owned(),
        json!({ "type": "boolean", "default": false, "description": "Enable Alpha Matting" }),
    );
    form_properties.insert(
        "af".to_owned(),
        json!({
            "type": "integer",
            "minimum": 0,
            "maximum": 255,
            "default": 240,
            "description": "Alpha Matting (Foreground Threshold)"
        }),
    );
    form_properties.insert(
        "ab".to_owned(),
        json!({
            "type": "integer",
            "minimum": 0,
            "maximum": 255,
            "default": 10,
            "description": "Alpha Matting (Background Threshold)"
        }),
    );
    form_properties.insert(
        "ae".to_owned(),
        json!({
            "type": "integer",
            "minimum": 0,
            "maximum": 255,
            "default": 10,
            "description": "Alpha Matting (Erode Structure Size)"
        }),
    );
    form_properties.insert(
        "om".to_owned(),
        json!({ "type": "boolean", "default": false, "description": "Only Mask" }),
    );
    form_properties.insert(
        "ppm".to_owned(),
        json!({ "type": "boolean", "default": false, "description": "Post Process Mask" }),
    );
    form_properties.insert(
        "dc".to_owned(),
        json!({ "type": "boolean", "default": false, "description": "Decontaminate Edges" }),
    );
    form_properties.insert(
        "vm".to_owned(),
        json!({ "type": "boolean", "default": false, "description": "Refine Edges with ViTMatte" }),
    );

    json!({
        "openapi": "3.1.0",
        "info": {
            "title": "Rembg",
            "description": "Rembg is a tool to remove images background. That is it.",
            "version": VERSION,
            "contact": {
                "name": "Daniel Gatis",
                "url": "https://github.com/danielgatis",
                "email": "danielgatis@gmail.com"
            },
            "license": {
                "name": "MIT License",
                "url": "https://github.com/danielgatis/rembg/blob/main/LICENSE.txt"
            }
        },
        "tags": [
            {
                "name": "Background Removal",
                "description": "Endpoints that perform background removal with different image sources.",
                "externalDocs": {
                    "description": "GitHub Source",
                    "url": "https://github.com/danielgatis/rembg"
                }
            }
        ],
        "paths": {
            "/api/remove": {
                "get": {
                    "tags": ["Background Removal"],
                    "summary": "Remove from URL",
                    "description": "Removes the background from an image obtained by retrieving an URL.",
                    "parameters": get_parameters,
                    "responses": openapi_responses()
                },
                "post": {
                    "tags": ["Background Removal"],
                    "summary": "Remove from Stream",
                    "description": "Removes the background from an image sent within the request itself.",
                    "parameters": post_parameters,
                    "requestBody": {
                        "required": true,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "required": ["file"],
                                    "properties": Value::Object(form_properties)
                                }
                            }
                        }
                    },
                    "responses": openapi_responses()
                }
            }
        }
    })
}

fn query_parameter(
    name: &str,
    required: bool,
    description: &str,
    schema: impl Into<Value>,
) -> Value {
    let schema = schema.into();
    json!({
        "name": name,
        "in": "query",
        "required": required,
        "description": description,
        "schema": schema
    })
}

fn openapi_responses() -> Value {
    json!({
        "200": {
            "description": "Successful Response",
            "content": {
                "image/png": {
                    "schema": { "type": "string", "format": "binary" }
                }
            }
        },
        "400": error_response("Bad Request"),
        "413": {
            "description": "Payload Too Large",
            "content": {
                "text/plain": {
                    "schema": { "type": "string" }
                }
            }
        },
        "422": error_response("Unprocessable Entity"),
        "500": error_response("Internal Server Error")
    })
}

fn error_response(description: &str) -> Value {
    json!({
        "description": description,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "detail": { "type": "string" }
                    }
                }
            }
        }
    })
}

fn escape_html(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for character in raw.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            '\'' => escaped.push_str("&#39;"),
            _ => escaped.push(character),
        }
    }
    escaped
}
