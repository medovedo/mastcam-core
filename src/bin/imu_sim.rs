use std::env;
use std::f32::consts::TAU;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::Serialize;
use tokio::net::UdpSocket;
use tracing::info;
use tracing_subscriber::{EnvFilter, fmt};

const DEFAULT_TARGET_ADDR: &str = "127.0.0.1:5005";
const DEFAULT_RATE_HZ: f64 = 20.0;

#[derive(Debug, Serialize)]
struct TelemetryPacket {
    roll_deg: f32,
    pitch_deg: f32,
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    fmt().with_env_filter(filter).compact().init();

    let target_addr = env::args()
        .nth(1)
        .or_else(|| env::var("TELEMETRY_TARGET_ADDR").ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_TARGET_ADDR.to_owned());

    let rate_hz: f64 = env::var("IMU_RATE_HZ")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_RATE_HZ);

    let socket = UdpSocket::bind("0.0.0.0:0")
        .await
        .context("failed to bind local ephemeral UDP socket")?;
    socket
        .connect(&target_addr)
        .await
        .with_context(|| format!("failed to connect UDP socket to {target_addr}"))?;

    info!(
        target = %target_addr,
        rate_hz,
        "Starting IMU telemetry simulator (Ctrl+C to stop)"
    );

    let period = Duration::from_secs_f64(1.0 / rate_hz);
    let mut interval = tokio::time::interval(period);
    let start = Instant::now();
    let mut last_log = Instant::now();
    let mut packets_sent: u64 = 0;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!(packets_sent, "Stopping IMU simulator");
                break;
            }
            _ = interval.tick() => {
                let t = start.elapsed().as_secs_f32();

                // Simulate smooth marine swell:
                // Roll swings roughly +/- 15 degrees; pitch swings roughly +/- 6 degrees.
                let roll_deg = 12.0 * (TAU * 0.16 * t).sin() + 3.0 * (TAU * 0.41 * t).cos();
                let pitch_deg = 4.5 * (TAU * 0.23 * t + 0.7).sin() + 1.5 * (TAU * 0.52 * t).sin();

                let packet = TelemetryPacket {
                    roll_deg: (roll_deg * 100.0).round() / 100.0,
                    pitch_deg: (pitch_deg * 100.0).round() / 100.0,
                };

                let payload = serde_json::to_vec(&packet)
                    .context("failed to serialize telemetry packet")?;
                socket
                    .send(&payload)
                    .await
                    .context("failed to send UDP telemetry packet")?;

                packets_sent = packets_sent.saturating_add(1);

                if last_log.elapsed() >= Duration::from_secs(2) {
                    info!(
                        packets_sent,
                        roll_deg = format_args!("{:+.2}", packet.roll_deg),
                        pitch_deg = format_args!("{:+.2}", packet.pitch_deg),
                        "Sent simulated IMU telemetry"
                    );
                    last_log = Instant::now();
                }
            }
        }
    }

    Ok(())
}
