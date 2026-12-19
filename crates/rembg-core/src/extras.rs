//! Parsing for CLI/server `extras` JSON and `bgc` color strings.

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::{Map, Value};

use crate::error::{RembgError, Result};
use crate::onnx::MAX_SESSION_REPLICAS;
use crate::session::{PredictOptions, SessionOptions};

/// Keys that select or configure a session and therefore belong in its cache key.
pub const SESSION_EXTRAS: &[&str] = &[
    "model_path",
    "sam_model",
    "sam_quant",
    "api_key",
    "model",
    "timeout",
    "poll_timeout",
];

/// Keys that only steer one prediction and must not build a new session.
pub const PREDICT_EXTRAS: &[&str] = &[
    "sam_prompt",
    "cc",
    "cloth_category",
    "vitmatte_model",
    "putalpha",
];

/// Accepted runtime tuning extras. Kept out of the legacy allowed-list error
/// text so existing callers that assert the historical list remain stable.
///
/// The HTTP server accepts this key for compatibility but ignores the client
/// value in favour of `ServerConfig::session_replicas`.
const TUNING_EXTRAS: &[&str] = &["session_replicas"];

/// Result of parsing an extras object.
#[derive(Clone, Default)]
pub struct ParsedExtras {
    pub session: SessionOptions,
    pub predict: PredictOptions,
    pub putalpha: bool,
    /// Raw keys retained for diagnostics/cache keys.
    pub raw: Map<String, Value>,
}

impl std::fmt::Debug for ParsedExtras {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_raw = self.raw.keys().map(|key| {
            if key == "api_key" {
                (key.clone(), Value::String("<redacted>".into()))
            } else {
                (key.clone(), self.raw[key].clone())
            }
        });
        formatter
            .debug_struct("ParsedExtras")
            .field("session", &self.session)
            .field("predict", &self.predict)
            .field("putalpha", &self.putalpha)
            .field("raw", &redacted_raw.collect::<Map<String, Value>>())
            .finish()
    }
}

fn allowed_keys() -> BTreeSet<&'static str> {
    SESSION_EXTRAS
        .iter()
        .chain(TUNING_EXTRAS.iter())
        .chain(PREDICT_EXTRAS.iter())
        .copied()
        .collect()
}

fn as_string(key: &str, value: &Value) -> Result<String> {
    value
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| RembgError::Extras(format!("extras.{key} must be a string.")))
}

fn as_f64(key: &str, value: &Value) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| RembgError::Extras(format!("extras.{key} must be a number.")))
}

fn as_bool(key: &str, value: &Value) -> Result<bool> {
    value
        .as_bool()
        .ok_or_else(|| RembgError::Extras(format!("extras.{key} must be a boolean.")))
}

/// Parse the JSON extras string accepted by the CLI and HTTP API.
///
/// `None` or an empty string yields empty options. Malformed JSON, non-object
/// values, unknown keys and values of the wrong type are rejected with a clear
/// message before any model is loaded.
pub fn parse_extras(raw: Option<&str>) -> Result<ParsedExtras> {
    let Some(raw) = raw.filter(|s| !s.is_empty()) else {
        return Ok(ParsedExtras::default());
    };

    let value: Value = serde_json::from_str(raw)
        .map_err(|_| RembgError::Extras("extras must be valid JSON.".into()))?;
    let Value::Object(map) = value else {
        return Err(RembgError::Extras("extras must be a JSON object.".into()));
    };

    let allowed = allowed_keys();
    let unknown: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|key| !allowed.contains(key))
        .collect();
    if !unknown.is_empty() {
        let mut unknown_sorted = unknown;
        unknown_sorted.sort_unstable();
        let allowed_list: BTreeSet<&str> = SESSION_EXTRAS
            .iter()
            .chain(PREDICT_EXTRAS.iter())
            .copied()
            .collect();
        return Err(RembgError::Extras(format!(
            "Unsupported extras: {}. Allowed: {}.",
            unknown_sorted.join(", "),
            allowed_list.into_iter().collect::<Vec<_>>().join(", ")
        )));
    }

    let mut parsed = ParsedExtras {
        raw: map.clone(),
        ..ParsedExtras::default()
    };

    for (key, value) in &map {
        match key.as_str() {
            "model_path" => parsed.session.model_path = Some(PathBuf::from(as_string(key, value)?)),
            "sam_model" => parsed.session.sam_model = Some(as_string(key, value)?),
            "sam_quant" => parsed.session.sam_quant = as_bool(key, value)?,
            "api_key" => parsed.session.api_key = Some(as_string(key, value)?),
            "model" => parsed.session.model = Some(as_string(key, value)?),
            "timeout" => parsed.session.timeout = Some(as_f64(key, value)?),
            "poll_timeout" => parsed.session.poll_timeout = Some(as_f64(key, value)?),
            "session_replicas" => {
                let replicas = value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .filter(|&value| value >= 1)
                    .ok_or_else(|| {
                        RembgError::Extras(
                            "extras.session_replicas must be a positive integer.".into(),
                        )
                    })?;
                if replicas > MAX_SESSION_REPLICAS {
                    return Err(RembgError::Extras(format!(
                        "extras.session_replicas must be between 1 and {MAX_SESSION_REPLICAS}."
                    )));
                }
                parsed.session.session_replicas = Some(replicas);
            }
            "sam_prompt" => {
                if !value.is_array() {
                    return Err(RembgError::Extras(
                        "extras.sam_prompt must be an array.".into(),
                    ));
                }
                parsed.predict.sam_prompt = Some(value.clone());
            }
            "cc" => parsed.predict.cc = Some(as_string(key, value)?),
            "cloth_category" => parsed.predict.cloth_category = Some(as_string(key, value)?),
            "vitmatte_model" => parsed.predict.vitmatte_model = Some(as_string(key, value)?),
            "putalpha" => parsed.putalpha = as_bool(key, value)?,
            _ => unreachable!("unknown keys were rejected above"),
        }
    }

    Ok(parsed)
}

/// Parse `r,g,b` or `r,g,b,a` into RGBA. A missing alpha means opaque (255).
pub fn parse_bgcolor(raw: Option<&str>) -> Result<Option<[u8; 4]>> {
    let Some(raw) = raw.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };

    let parts: std::result::Result<Vec<i64>, _> =
        raw.split(',').map(|p| p.trim().parse::<i64>()).collect();
    let parts = parts.map_err(|_| {
        RembgError::InvalidInput(
            "bgc must be comma separated integers, e.g. 255,255,255,255.".into(),
        )
    })?;

    if !(parts.len() == 3 || parts.len() == 4) || parts.iter().any(|&c| !(0..=255).contains(&c)) {
        return Err(RembgError::InvalidInput(
            "bgc must have 3 or 4 values between 0 and 255.".into(),
        ));
    }

    let alpha = parts.get(3).copied().unwrap_or(255) as u8;
    Ok(Some([
        parts[0] as u8,
        parts[1] as u8,
        parts[2] as u8,
        alpha,
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_replicas_is_parsed_and_validated() {
        let parsed = parse_extras(Some(r#"{"session_replicas": 2}"#)).expect("parse replicas");
        assert_eq!(parsed.session.session_replicas, Some(2));

        let max = format!(r#"{{"session_replicas": {MAX_SESSION_REPLICAS}}}"#);
        let parsed = parse_extras(Some(&max)).expect("parse max replicas");
        assert_eq!(parsed.session.session_replicas, Some(MAX_SESSION_REPLICAS));

        for bad in [
            r#"{"session_replicas": 0}"#.to_owned(),
            r#"{"session_replicas": -1}"#.to_owned(),
            r#"{"session_replicas": 1.5}"#.to_owned(),
            r#"{"session_replicas": "2"}"#.to_owned(),
            format!(r#"{{"session_replicas": {}}}"#, MAX_SESSION_REPLICAS + 1),
            r#"{"session_replicas": 1000}"#.to_owned(),
        ] {
            let error = parse_extras(Some(&bad)).expect_err("reject invalid replicas");
            assert!(
                error.to_string().contains("session_replicas"),
                "unexpected error for {bad}: {error}"
            );
        }
    }

    #[test]
    fn unsupported_extras_message_keeps_historical_allowed_list() {
        let error = parse_extras(Some(r#"{"providers": 1}"#)).expect_err("unknown key");
        let message = error.to_string();
        assert!(
            message.contains("Unsupported extras: providers."),
            "{message}"
        );
        assert!(
            !message.contains("session_replicas"),
            "unexpected allowed list change: {message}"
        );
    }
}
