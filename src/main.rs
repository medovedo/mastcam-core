mod config;
mod detector;
mod pipeline;
mod processor;
mod telemetry;

use anyhow::{Context, Result};
use gstreamer as gst;
use tokio::sync::watch;
use tracing::{error, info};
use tracing_subscriber::{EnvFilter, fmt};

use crate::config::Config;
use crate::detector::YoloDetectorProcessor;
use crate::processor::{HorizonOverlayProcessor, ProcessorChain};

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();

    let config = Config::from_env().context("failed to load configuration from environment")?;
    gst::init().context("failed to initialize GStreamer runtime")?;

    let gst_version = gst::version_string();
    info!(
        version = env!("CARGO_PKG_VERSION"),
        gstreamer = %gst_version,
        input_rtsp_url = %config.input_rtsp_url,
        output_rtsp_url = %config.output_rtsp_url,
        backend = %config.video_backend,
        telemetry_udp_addr = %config.telemetry_udp_addr,
        "Starting mastcam-core"
    );

    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    // Spawn OS signal watcher for graceful shutdown on SIGINT / SIGTERM.
    let signal_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        wait_for_shutdown_signal().await;
        info!("Shutdown signal received; stopping services");
        let _ = signal_tx.send(true);
    });

    let shared_telemetry = telemetry::new_shared_telemetry();

    // Start async UDP telemetry listener.
    let telemetry_addr = config.telemetry_udp_addr;
    let telemetry_state = shared_telemetry.clone();
    let telemetry_shutdown = shutdown_rx.clone();
    let telemetry_handle = tokio::spawn(async move {
        if let Err(err) =
            telemetry::run_udp_listener(telemetry_addr, telemetry_state, telemetry_shutdown).await
        {
            error!(error = %err, "Telemetry UDP listener terminated with error");
        }
    });

    // Assemble modular frame processing chain.
    // Object detection runs before the horizon HUD so navigation text renders on top of boxes.
    let mut chain = ProcessorChain::new();
    if let Some(ref det_cfg) = config.detector {
        let detector = YoloDetectorProcessor::new(
            det_cfg,
            config.video_backend,
            config.hud_font_path.as_deref(),
        )
        .context("failed to initialize YOLO ONNX object detector")?;
        chain.add(detector);
    }
    chain.add(HorizonOverlayProcessor::new(config.hud_font_path.as_deref()));

    // Run blocking GStreamer frame loop on a dedicated worker thread.
    let pipeline_config = config.clone();
    let pipeline_telemetry = shared_telemetry.clone();
    let pipeline_shutdown = shutdown_rx.clone();
    let pipeline_handle = tokio::task::spawn_blocking(move || {
        pipeline::run_resilient_pipeline(
            pipeline_config,
            pipeline_telemetry,
            Box::new(chain),
            pipeline_shutdown,
        )
    });

    // Wait for the video worker to exit, then ensure telemetry listener stops cleanly.
    match pipeline_handle.await {
        Ok(Ok(())) => info!("Video pipeline worker exited cleanly"),
        Ok(Err(err)) => error!(error = %err, "Video pipeline worker exited with error"),
        Err(join_err) => error!(error = %join_err, "Video pipeline worker task panicked"),
    }

    let _ = shutdown_tx.send(true);
    if let Err(join_err) = telemetry_handle.await {
        error!(error = %join_err, "Telemetry task panicked during shutdown");
    }

    info!("mastcam-core shutdown complete");
    Ok(())
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("mastcam_core=info,warn"));

    fmt()
        .with_env_filter(filter)
        .with_target(true)
        .with_thread_ids(false)
        .compact()
        .init();
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};

        let mut sigterm = match signal(SignalKind::terminate()) {
            Ok(sig) => Some(sig),
            Err(err) => {
                error!(error = %err, "Failed to install SIGTERM handler");
                None
            }
        };

        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("Received SIGINT (Ctrl+C)");
            }
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                info!("Received SIGTERM");
            }
        }
    }

    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        info!("Received Ctrl+C");
    }
}
