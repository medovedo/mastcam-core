use std::net::SocketAddr;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tokio::net::UdpSocket;
use tokio::sync::watch;
use tracing::{debug, info, warn};

/// Maximum UDP datagram size accepted for JSON telemetry packets.
const MAX_UDP_PACKET_BYTES: usize = 2048;

/// JSON payload expected over UDP from the vessel IMU / attitude sensor.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct TelemetryPacket {
    pub roll_deg: f32,
    pub pitch_deg: f32,
}

impl TelemetryPacket {
    /// Returns true if both angular measurements are finite numbers.
    pub fn is_valid(&self) -> bool {
        self.roll_deg.is_finite() && self.pitch_deg.is_finite()
    }
}

/// Shared vessel attitude state read by the video processing worker.
#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetryState {
    pub roll_deg: f32,
    pub pitch_deg: f32,
    pub last_updated: Option<Instant>,
    pub packets_received: u64,
}

impl TelemetryState {
    /// Returns true when no packet has ever been received or the latest packet is older than `max_age`.
    pub fn is_stale(&self, max_age: Duration) -> bool {
        match self.last_updated {
            Some(ts) => ts.elapsed() > max_age,
            None => true,
        }
    }

    /// Returns true if at least one telemetry packet has been received.
    pub fn has_signal(&self) -> bool {
        self.last_updated.is_some()
    }
}

/// Thread-safe telemetry state shared between the Tokio UDP task and the GStreamer worker thread.
///
/// Uses `std::sync::RwLock` because locks are only held for nanoseconds while copying
/// small `Copy` structs and are never held across `.await` boundaries.
pub type SharedTelemetry = Arc<RwLock<TelemetryState>>;

/// Creates a newly initialized `SharedTelemetry` instance.
pub fn new_shared_telemetry() -> SharedTelemetry {
    Arc::new(RwLock::new(TelemetryState::default()))
}

/// Reads a consistent snapshot of the current telemetry state.
pub fn read_snapshot(shared: &SharedTelemetry) -> TelemetryState {
    match shared.read() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Updates the shared telemetry state with a validated incoming packet.
pub fn update_telemetry(shared: &SharedTelemetry, packet: TelemetryPacket) {
    let mut guard = match shared.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.roll_deg = packet.roll_deg;
    guard.pitch_deg = packet.pitch_deg;
    guard.last_updated = Some(Instant::now());
    guard.packets_received = guard.packets_received.saturating_add(1);
}

/// Runs the async UDP telemetry listener until a shutdown signal is received.
pub async fn run_udp_listener(
    bind_addr: SocketAddr,
    shared: SharedTelemetry,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let socket = UdpSocket::bind(bind_addr)
        .await
        .with_context(|| format!("failed to bind telemetry UDP socket on {bind_addr}"))?;

    info!(addr = %bind_addr, "Telemetry UDP listener started");

    let mut buf = vec![0u8; MAX_UDP_PACKET_BYTES];

    loop {
        tokio::select! {
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    info!("Telemetry UDP listener stopping due to shutdown signal");
                    break;
                }
            }
            recv_res = socket.recv_from(&mut buf) => {
                match recv_res {
                    Ok((len, peer)) => {
                        let payload = &buf[..len];
                        match serde_json::from_slice::<TelemetryPacket>(payload) {
                            Ok(packet) if packet.is_valid() => {
                                update_telemetry(&shared, packet);
                                debug!(
                                    peer = %peer,
                                    roll_deg = packet.roll_deg,
                                    pitch_deg = packet.pitch_deg,
                                    "Updated telemetry state"
                                );
                            }
                            Ok(packet) => {
                                warn!(
                                    peer = %peer,
                                    roll_deg = packet.roll_deg,
                                    pitch_deg = packet.pitch_deg,
                                    "Ignored telemetry packet with non-finite values"
                                );
                            }
                            Err(err) => {
                                warn!(
                                    peer = %peer,
                                    bytes = len,
                                    error = %err,
                                    "Failed to parse telemetry JSON packet"
                                );
                            }
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "Error receiving telemetry UDP datagram");
                    }
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_telemetry_packet() {
        let json = br#"{"roll_deg": -12.5, "pitch_deg": 3.25}"#;
        let packet: TelemetryPacket = serde_json::from_slice(json).unwrap();
        assert!(packet.is_valid());
        assert_eq!(packet.roll_deg, -12.5);
        assert_eq!(packet.pitch_deg, 3.25);
    }

    #[test]
    fn updates_and_reads_shared_state() {
        let shared = new_shared_telemetry();
        assert!(!read_snapshot(&shared).has_signal());
        assert!(read_snapshot(&shared).is_stale(Duration::from_secs(3)));

        update_telemetry(
            &shared,
            TelemetryPacket {
                roll_deg: 7.5,
                pitch_deg: -2.0,
            },
        );

        let snap = read_snapshot(&shared);
        assert!(snap.has_signal());
        assert!(!snap.is_stale(Duration::from_secs(3)));
        assert_eq!(snap.roll_deg, 7.5);
        assert_eq!(snap.pitch_deg, -2.0);
        assert_eq!(snap.packets_received, 1);
    }
}
