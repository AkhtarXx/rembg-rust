//! `rembg s` — run the HTTP server.
//!
//! Self-contained so it can be wired into `commands/mod.rs` and `main.rs`
//! independently. `main` should register `SArgs` as the `s` subcommand and
//! call [`run`], printing `Error: {message}` to stderr and exiting with
//! `code` when it returns `Err(CliFailure)`.
//!
//! Note that `-h` is `--host` (matching the Python CLI), so the automatic
//! clap help flag is disabled and `--help` is provided explicitly.

use std::io::Write;

use clap::Args;
use rembg_core::onnx::MAX_SESSION_REPLICAS;
use rembg_server::ServerConfig;
use tracing_subscriber::EnvFilter;

/// Failure returned by [`run`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliFailure {
    pub code: i32,
    pub message: String,
}

impl CliFailure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for CliFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliFailure {}

fn parse_max_sessions(raw: &str) -> Result<usize, String> {
    let value: usize = raw
        .parse()
        .map_err(|_| "must be a positive integer".to_string())?;
    if value < 1 {
        return Err("must be at least 1".to_string());
    }
    Ok(value)
}

fn parse_threads(raw: &str) -> Result<usize, String> {
    let value: usize = raw
        .parse()
        .map_err(|_| "must be a positive integer".to_string())?;
    if value < 1 {
        return Err("must be at least 1".to_string());
    }
    Ok(value)
}

fn parse_session_replicas(raw: &str) -> Result<usize, String> {
    let value: usize = raw
        .parse()
        .map_err(|_| "must be a positive integer".to_string())?;
    if value < 1 {
        return Err("must be at least 1".to_string());
    }
    if value > MAX_SESSION_REPLICAS {
        return Err(format!("must be at most {MAX_SESSION_REPLICAS}"));
    }
    Ok(value)
}

/// Options parsed by `clap` for the `s` subcommand.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
#[command(disable_help_flag = true)]
pub struct SArgs {
    /// port
    #[arg(short = 'p', long = "port", default_value_t = 7000)]
    pub port: u16,

    /// host
    #[arg(short = 'h', long = "host", default_value = "0.0.0.0")]
    pub host: String,

    /// log level
    #[arg(
        short = 'l',
        long = "log_level",
        visible_alias = "log-level",
        default_value = "info"
    )]
    pub log_level: String,

    /// number of inference worker threads
    #[arg(short = 't', long = "threads", value_parser = parse_threads)]
    pub threads: Option<usize>,

    /// maximum number of ONNX session replicas per loaded model (default: automatic)
    #[arg(long = "session-replicas", value_parser = parse_session_replicas)]
    pub session_replicas: Option<usize>,

    /// disable the browser UI (reduces idle CPU usage)
    #[arg(long = "no-ui")]
    pub no_ui: bool,

    /// also serve cloud models (e.g. atlascloud, withoutbg); requests without
    /// their own `api_key` are billed to this server's API key environment variables
    #[arg(long = "allow-remote-models")]
    pub allow_remote_models: bool,

    /// maximum number of models kept loaded in memory
    #[arg(
        long = "max-sessions",
        default_value_t = 8,
        value_parser = parse_max_sessions
    )]
    pub max_sessions: usize,

    /// print help
    #[arg(long = "help", action = clap::ArgAction::Help)]
    pub help: Option<bool>,
}

/// Alias matching the naming convention used by the other subcommands.
pub type SCommand = SArgs;

impl SArgs {
    /// Convenience wrapper for `main` wiring; equivalent to [`run`].
    pub fn run(&self) -> Result<(), CliFailure> {
        run(self.clone())
    }
}

/// Build the server configuration from parsed CLI arguments.
pub fn server_config(args: &SArgs) -> ServerConfig {
    ServerConfig {
        allow_remote_models: args.allow_remote_models,
        max_sessions: args.max_sessions,
        threads: args.threads,
        session_replicas: args.session_replicas,
        enable_ui: !args.no_ui,
        ..ServerConfig::default()
    }
}

/// Map a CLI log level to a tracing filter directive.
///
/// Invalid levels fall back to `info`.
pub fn normalize_log_level(level: &str) -> &'static str {
    match level.trim().to_ascii_lowercase().as_str() {
        "error" | "critical" => "error",
        "warn" | "warning" => "warn",
        "info" => "info",
        "debug" => "debug",
        "trace" => "trace",
        _ => "info",
    }
}

fn init_tracing(log_level: &str) {
    let filter = EnvFilter::new(normalize_log_level(log_level));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

/// Run the `s` subcommand: configure logging, print the startup URLs and
/// serve until the process is stopped.
pub fn run(args: SArgs) -> Result<(), CliFailure> {
    if args.max_sessions < 1 {
        return Err(CliFailure::new(2, "--max-sessions must be at least 1."));
    }
    if args.threads.is_some_and(|threads| threads < 1) {
        return Err(CliFailure::new(2, "--threads must be at least 1."));
    }
    if let Some(replicas) = args.session_replicas {
        if replicas < 1 {
            return Err(CliFailure::new(2, "--session-replicas must be at least 1."));
        }
        if replicas > MAX_SESSION_REPLICAS {
            return Err(CliFailure::new(
                2,
                format!("--session-replicas must be at most {MAX_SESSION_REPLICAS}."),
            ));
        }
    }

    init_tracing(&args.log_level);

    let config = server_config(&args);
    let display_host = if args.host == "0.0.0.0" {
        "localhost"
    } else {
        args.host.as_str()
    };

    let mut stdout = std::io::stdout().lock();
    let _ = writeln!(
        stdout,
        "To access the API documentation, go to http://{display_host}:{}/api",
        args.port
    );
    if !args.no_ui {
        let _ = writeln!(
            stdout,
            "To access the UI, go to http://{display_host}:{}",
            args.port
        );
    }
    let _ = stdout.flush();
    drop(stdout);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| CliFailure::new(1, format!("failed to start async runtime: {error}")))?;

    runtime
        .block_on(async { rembg_server::serve(config, &args.host, args.port).await })
        .map_err(|error| {
            CliFailure::new(
                1,
                format!(
                    "failed to start server on {}:{}: {error}",
                    args.host, args.port
                ),
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(clap::Parser)]
    struct TestCli {
        #[command(subcommand)]
        command: TestCommand,
    }

    #[derive(clap::Subcommand)]
    enum TestCommand {
        S(SArgs),
    }

    fn parse_s(argv: &[&str]) -> Result<SArgs, clap::Error> {
        let cli = <TestCli as clap::Parser>::try_parse_from(argv)?;
        let TestCommand::S(args) = cli.command;
        Ok(args)
    }

    fn default_args() -> SArgs {
        SArgs {
            port: 7000,
            host: "0.0.0.0".to_string(),
            log_level: "info".to_string(),
            threads: None,
            session_replicas: None,
            no_ui: false,
            allow_remote_models: false,
            max_sessions: 8,
            help: None,
        }
    }

    #[test]
    fn clap_parses_defaults() {
        let args = parse_s(&["rembg", "s"]).expect("parse defaults");
        assert_eq!(args.port, 7000);
        assert_eq!(args.host, "0.0.0.0");
        assert_eq!(args.log_level, "info");
        assert_eq!(args.threads, None);
        assert_eq!(args.session_replicas, None);
        assert!(!args.no_ui);
        assert!(!args.allow_remote_models);
        assert_eq!(args.max_sessions, 8);
    }

    #[test]
    fn clap_parses_flags_and_host_short_option() {
        let args = parse_s(&[
            "rembg",
            "s",
            "-h",
            "127.0.0.1",
            "-p",
            "8080",
            "-l",
            "debug",
            "-t",
            "4",
            "--session-replicas",
            "2",
            "--no-ui",
            "--allow-remote-models",
            "--max-sessions",
            "2",
        ])
        .expect("parse flags");
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 8080);
        assert_eq!(args.log_level, "debug");
        assert_eq!(args.threads, Some(4));
        assert_eq!(args.session_replicas, Some(2));
        assert!(args.no_ui);
        assert!(args.allow_remote_models);
        assert_eq!(args.max_sessions, 2);

        let long = parse_s(&[
            "rembg",
            "s",
            "--host",
            "localhost",
            "--port",
            "9000",
            "--log_level",
            "warn",
            "--threads",
            "8",
            "--max-sessions",
            "1",
        ])
        .expect("parse long flags");
        assert_eq!(long.host, "localhost");
        assert_eq!(long.port, 9000);
        assert_eq!(long.log_level, "warn");
        assert_eq!(long.threads, Some(8));
        assert_eq!(long.max_sessions, 1);

        let alias = parse_s(&["rembg", "s", "--log-level", "error"]).expect("parse alias");
        assert_eq!(alias.log_level, "error");
    }

    #[test]
    fn help_long_flag_works_and_h_is_not_help() {
        let help_error = parse_s(&["rembg", "s", "--help"]).expect_err("--help should exit help");
        assert_eq!(help_error.kind(), clap::error::ErrorKind::DisplayHelp);
        let rendered = help_error.to_string();
        assert!(rendered.contains("--host"), "{rendered}");
        assert!(rendered.contains("--max-sessions"), "{rendered}");

        let missing_value = parse_s(&["rembg", "s", "-h"]).expect_err("-h needs a host value");
        assert_ne!(missing_value.kind(), clap::error::ErrorKind::DisplayHelp);
    }

    #[test]
    fn max_sessions_must_be_at_least_one() {
        let error = parse_s(&["rembg", "s", "--max-sessions", "0"]).expect_err("zero rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        let error = parse_s(&["rembg", "s", "--max-sessions", "abc"]).expect_err("text rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        let error = parse_s(&["rembg", "s", "--port", "70000"]).expect_err("port rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    }

    #[test]
    fn threads_must_be_at_least_one() {
        for raw in ["0", "abc"] {
            let error = parse_s(&["rembg", "s", "--threads", raw]).expect_err("threads rejected");
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        }
    }

    #[test]
    fn session_replicas_must_be_at_least_one() {
        for raw in ["0", "abc"] {
            let error = parse_s(&["rembg", "s", "--session-replicas", raw])
                .expect_err("session replicas rejected");
            assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
        }
    }

    #[test]
    fn session_replicas_must_not_exceed_cap() {
        let raw = (MAX_SESSION_REPLICAS + 1).to_string();
        let error = parse_s(&["rembg", "s", "--session-replicas", &raw])
            .expect_err("session replicas above cap rejected");
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);

        let max = MAX_SESSION_REPLICAS.to_string();
        let args = parse_s(&["rembg", "s", "--session-replicas", &max]).expect("max accepted");
        assert_eq!(args.session_replicas, Some(MAX_SESSION_REPLICAS));
    }

    #[test]
    fn server_config_maps_flags() {
        let defaults = server_config(&default_args());
        assert!(!defaults.allow_remote_models);
        assert_eq!(defaults.max_sessions, 8);
        assert_eq!(defaults.threads, None);
        assert_eq!(defaults.session_replicas, None);
        assert!(defaults.enable_ui);
        assert_eq!(
            defaults.max_image_bytes,
            ServerConfig::default().max_image_bytes
        );
        assert_eq!(
            defaults.max_form_overhead_bytes,
            ServerConfig::default().max_form_overhead_bytes
        );

        let mut args = default_args();
        args.allow_remote_models = true;
        args.max_sessions = 3;
        args.threads = Some(6);
        args.session_replicas = Some(2);
        args.no_ui = true;
        let config = server_config(&args);
        assert!(config.allow_remote_models);
        assert_eq!(config.max_sessions, 3);
        assert_eq!(config.threads, Some(6));
        assert_eq!(config.session_replicas, Some(2));
        assert!(!config.enable_ui);
    }

    #[test]
    fn log_level_normalization() {
        assert_eq!(normalize_log_level("error"), "error");
        assert_eq!(normalize_log_level("ERROR"), "error");
        assert_eq!(normalize_log_level("critical"), "error");
        assert_eq!(normalize_log_level("warn"), "warn");
        assert_eq!(normalize_log_level("warning"), "warn");
        assert_eq!(normalize_log_level("info"), "info");
        assert_eq!(normalize_log_level("debug"), "debug");
        assert_eq!(normalize_log_level("trace"), "trace");
        assert_eq!(normalize_log_level("bogus"), "info");
        assert_eq!(normalize_log_level(""), "info");
    }

    #[test]
    fn run_rejects_zero_max_sessions_before_starting_server() {
        let mut args = default_args();
        args.max_sessions = 0;
        let failure = run(args).expect_err("zero max sessions rejected");
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("max-sessions"));
    }

    #[test]
    fn run_rejects_zero_threads_before_starting_server() {
        let mut args = default_args();
        args.threads = Some(0);
        let failure = run(args).expect_err("zero threads rejected");
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("threads"));
    }

    #[test]
    fn run_rejects_zero_session_replicas_before_starting_server() {
        let mut args = default_args();
        args.session_replicas = Some(0);
        let failure = run(args).expect_err("zero session replicas rejected");
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("session-replicas"));
    }

    #[test]
    fn run_rejects_excessive_session_replicas_before_starting_server() {
        let mut args = default_args();
        args.session_replicas = Some(MAX_SESSION_REPLICAS + 1);
        let failure = run(args).expect_err("excessive session replicas rejected");
        assert_eq!(failure.code, 2);
        assert!(failure.message.contains("session-replicas"));
    }
}
