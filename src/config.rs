use std::env;
use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use thiserror::Error;

/// Default upstream RTSP URL served by the Raspberry Pi 4B edge node via MediaMTX.
pub const DEFAULT_INPUT_RTSP_URL: &str = "rtsp://mastcam.local:8554/cam-hd";
/// Default local MediaMTX RTSP publish URL for processed frames.
pub const DEFAULT_OUTPUT_RTSP_URL: &str = "rtsp://127.0.0.1:8554/cam-hd-processed";
/// Default UDP bind address for incoming IMU JSON telemetry packets.
pub const DEFAULT_TELEMETRY_UDP_ADDR: &str = "0.0.0.0:5005";

const DEFAULT_RTSP_LATENCY_MS: u32 = 100;
const DEFAULT_FRAME_TIMEOUT_MS: u64 = 5_000;
const DEFAULT_RECONNECT_INITIAL_MS: u64 = 1_000;
const DEFAULT_RECONNECT_MAX_MS: u64 = 30_000;
const DEFAULT_TARGET_BITRATE_KBPS: u32 = 4_000;
const DEFAULT_METRICS_LOG_INTERVAL_SECS: u64 = 5;
const DEFAULT_YOLO_CONF_THRESHOLD: f32 = 0.35;
const DEFAULT_YOLO_IOU_THRESHOLD: f32 = 0.45;
const DEFAULT_YOLO_INPUT_SIZE: u32 = 640;
const DEFAULT_YOLO_MAX_AGE_MS: u64 = 750;
const DEFAULT_YOLO_INTRA_THREADS: usize = 2;
const DEFAULT_YOLO_CLASSES: &str = "person,boat";

/// Errors returned while loading or validating runtime configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid VIDEO_BACKEND value '{0}': expected 'cpu' or 'vaapi'")]
    VideoBackend(String),

    #[error("invalid socket address in {var} ('{value}'): {source}")]
    SocketAddr {
        var: &'static str,
        value: String,
        #[source]
        source: std::net::AddrParseError,
    },

    #[error("invalid integer in {var} ('{value}'): {source}")]
    Integer {
        var: &'static str,
        value: String,
        #[source]
        source: std::num::ParseIntError,
    },

    #[error("invalid floating-point number in {var} ('{value}'): {source}")]
    Float {
        var: &'static str,
        value: String,
        #[source]
        source: std::num::ParseFloatError,
    },

    #[error("invalid RTSP URL in {var} ('{value}'): must start with rtsp:// or rtsps://")]
    RtspUrl { var: &'static str, value: String },
}

/// Hardware acceleration backend used for H.264 decode and encode stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VideoBackend {
    /// Software decoding (`avdec_h264`) and encoding (`x264enc`).
    #[default]
    Cpu,
    /// Intel Quick Sync / VA-API hardware decoding (`vah264dec`) and encoding (`vah264enc`).
    Vaapi,
}

impl VideoBackend {
    /// Returns the short uppercase label displayed in HUD and logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Vaapi => "VAAPI",
        }
    }
}

impl fmt::Display for VideoBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VideoBackend {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "vaapi" => Ok(Self::Vaapi),
            other => Err(ConfigError::VideoBackend(other.to_owned())),
        }
    }
}

/// Optional ONNX object detection settings (enabled when `YOLO_MODEL_PATH` is set).
#[derive(Debug, Clone)]
pub struct DetectorConfig {
    pub model_path: PathBuf,
    pub labels_path: Option<PathBuf>,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub input_size: u32,
    pub max_detection_age: Duration,
    pub intra_threads: usize,
    /// Allowed class filter (lowercase names or numeric IDs). Empty means allow all classes.
    pub class_filter: Vec<String>,
}

/// Application-wide configuration loaded from environment variables.
#[derive(Debug, Clone)]
pub struct Config {
    pub input_rtsp_url: String,
    pub output_rtsp_url: String,
    pub video_backend: VideoBackend,
    pub telemetry_udp_addr: SocketAddr,
    pub rtsp_latency_ms: u32,
    pub frame_timeout: Duration,
    pub reconnect_initial: Duration,
    pub reconnect_max: Duration,
    pub target_bitrate_kbps: u32,
    pub metrics_log_interval: Duration,
    pub hud_font_path: Option<PathBuf>,
    pub detector: Option<DetectorConfig>,
}

impl Config {
    /// Loads configuration from process environment variables, falling back to safe defaults.
    pub fn from_env() -> Result<Self, ConfigError> {
        let input_rtsp_url = env_or_default("INPUT_RTSP_URL", DEFAULT_INPUT_RTSP_URL);
        validate_rtsp_url("INPUT_RTSP_URL", &input_rtsp_url)?;

        let output_rtsp_url = env_or_default("OUTPUT_RTSP_URL", DEFAULT_OUTPUT_RTSP_URL);
        validate_rtsp_url("OUTPUT_RTSP_URL", &output_rtsp_url)?;

        let video_backend = match env::var("VIDEO_BACKEND") {
            Ok(val) if !val.trim().is_empty() => VideoBackend::from_str(&val)?,
            _ => VideoBackend::Cpu,
        };

        let telemetry_raw = env_or_default("TELEMETRY_UDP_ADDR", DEFAULT_TELEMETRY_UDP_ADDR);
        let telemetry_udp_addr =
            telemetry_raw
                .parse::<SocketAddr>()
                .map_err(|source| ConfigError::SocketAddr {
                    var: "TELEMETRY_UDP_ADDR",
                    value: telemetry_raw,
                    source,
                })?;

        let rtsp_latency_ms = parse_env_u32("RTSP_LATENCY_MS", DEFAULT_RTSP_LATENCY_MS)?;
        let frame_timeout_ms = parse_env_u64("FRAME_TIMEOUT_MS", DEFAULT_FRAME_TIMEOUT_MS)?;
        let reconnect_initial_ms =
            parse_env_u64("RECONNECT_INITIAL_MS", DEFAULT_RECONNECT_INITIAL_MS)?;
        let reconnect_max_ms = parse_env_u64("RECONNECT_MAX_MS", DEFAULT_RECONNECT_MAX_MS)?;
        let target_bitrate_kbps =
            parse_env_u32("TARGET_BITRATE_KBPS", DEFAULT_TARGET_BITRATE_KBPS)?;
        let metrics_log_interval_secs = parse_env_u64(
            "METRICS_LOG_INTERVAL_SECS",
            DEFAULT_METRICS_LOG_INTERVAL_SECS,
        )?;

        let hud_font_path = optional_env_path("HUD_FONT_PATH");

        let detector = match optional_env_path("YOLO_MODEL_PATH") {
            Some(model_path) => {
                let conf_threshold =
                    parse_env_f32("YOLO_CONF_THRESHOLD", DEFAULT_YOLO_CONF_THRESHOLD)?
                        .clamp(0.05, 0.95);
                let iou_threshold =
                    parse_env_f32("YOLO_IOU_THRESHOLD", DEFAULT_YOLO_IOU_THRESHOLD)?
                        .clamp(0.10, 0.95);
                let input_size =
                    parse_env_u32("YOLO_INPUT_SIZE", DEFAULT_YOLO_INPUT_SIZE)?.clamp(160, 1280);
                let max_age_ms =
                    parse_env_u64("YOLO_MAX_DETECTION_AGE_MS", DEFAULT_YOLO_MAX_AGE_MS)?.max(100);
                let intra_threads =
                    parse_env_u32("YOLO_INTRA_THREADS", DEFAULT_YOLO_INTRA_THREADS as u32)?
                        .clamp(1, 16) as usize;
                let labels_path = optional_env_path("YOLO_LABELS_PATH");
                let classes_raw = env_or_default("YOLO_CLASSES", DEFAULT_YOLO_CLASSES);
                let class_filter = parse_class_filter(&classes_raw);

                Some(DetectorConfig {
                    model_path,
                    labels_path,
                    conf_threshold,
                    iou_threshold,
                    input_size,
                    max_detection_age: Duration::from_millis(max_age_ms),
                    intra_threads,
                    class_filter,
                })
            }
            None => None,
        };

        let reconnect_initial = Duration::from_millis(reconnect_initial_ms.max(250));
        let reconnect_max = Duration::from_millis(reconnect_max_ms).max(reconnect_initial);

        Ok(Self {
            input_rtsp_url,
            output_rtsp_url,
            video_backend,
            telemetry_udp_addr,
            rtsp_latency_ms,
            frame_timeout: Duration::from_millis(frame_timeout_ms.max(1_000)),
            reconnect_initial,
            reconnect_max,
            target_bitrate_kbps: target_bitrate_kbps.max(250),
            metrics_log_interval: Duration::from_secs(metrics_log_interval_secs.max(1)),
            hud_font_path,
            detector,
        })
    }
}

fn env_or_default(var: &str, default: &str) -> String {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => val.trim().to_owned(),
        _ => default.to_owned(),
    }
}

fn validate_rtsp_url(var: &'static str, value: &str) -> Result<(), ConfigError> {
    if value.starts_with("rtsp://") || value.starts_with("rtsps://") {
        Ok(())
    } else {
        Err(ConfigError::RtspUrl {
            var,
            value: value.to_owned(),
        })
    }
}

fn parse_env_u32(var: &'static str, default: u32) -> Result<u32, ConfigError> {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => {
            val.trim()
                .parse::<u32>()
                .map_err(|source| ConfigError::Integer {
                    var,
                    value: val,
                    source,
                })
        }
        _ => Ok(default),
    }
}

fn optional_env_path(var: &str) -> Option<PathBuf> {
    env::var(var)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn parse_class_filter(raw: &str) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
        return Vec::new();
    }
    trimmed
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_env_f32(var: &'static str, default: f32) -> Result<f32, ConfigError> {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => {
            val.trim()
                .parse::<f32>()
                .map_err(|source| ConfigError::Float {
                    var,
                    value: val,
                    source,
                })
        }
        _ => Ok(default),
    }
}

fn parse_env_u64(var: &'static str, default: u64) -> Result<u64, ConfigError> {
    match env::var(var) {
        Ok(val) if !val.trim().is_empty() => {
            val.trim()
                .parse::<u64>()
                .map_err(|source| ConfigError::Integer {
                    var,
                    value: val,
                    source,
                })
        }
        _ => Ok(default),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_video_backend_case_insensitively() {
        assert_eq!(VideoBackend::from_str("cpu").unwrap(), VideoBackend::Cpu);
        assert_eq!(VideoBackend::from_str("CPU").unwrap(), VideoBackend::Cpu);
        assert_eq!(
            VideoBackend::from_str("vaapi").unwrap(),
            VideoBackend::Vaapi
        );
        assert_eq!(
            VideoBackend::from_str(" VaApi ").unwrap(),
            VideoBackend::Vaapi
        );
        assert!(VideoBackend::from_str("nvenc").is_err());
    }

    #[test]
    fn validates_rtsp_urls() {
        assert!(validate_rtsp_url("INPUT_RTSP_URL", "rtsp://mastcam.local:8554/cam-hd").is_ok());
        assert!(validate_rtsp_url("INPUT_RTSP_URL", "rtsps://mastcam.local:8322/cam-hd").is_ok());
        assert!(validate_rtsp_url("INPUT_RTSP_URL", "http://example.com").is_err());
    }
}
