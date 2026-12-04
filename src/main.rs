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

use crate::config::{Config, OutputTarget};
use crate::detector::YoloDetectorProcessor;
use crate::processor::{HorizonOverlayProcessor, ProcessorChain};

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();

    let config = Config::from_env().context("failed to load configuration from environment")?;
    gst::init().context("failed to initialize GStreamer runtime")?;

    let gst_version = gst::version_string();
    let is_file_output = matches!(config.output, OutputTarget::VideoDir(_));
    info!(
        version = env!("CARGO_PKG_VERSION"),
        gstreamer = %gst_version,
        input = %config.input.describe(),
        output = %config.output.describe(),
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

    // Start async UDP telemetry listener for live streaming sessions (skip in offline file mode).
    let telemetry_handle = if !is_file_output {
        let telemetry_addr = config.telemetry_udp_addr;
        let telemetry_state = shared_telemetry.clone();
        let telemetry_shutdown = shutdown_rx.clone();
        Some(tokio::spawn(async move {
            if let Err(err) =
                telemetry::run_udp_listener(telemetry_addr, telemetry_state, telemetry_shutdown)
                    .await
            {
                error!(error = %err, "Telemetry UDP listener terminated with error");
            }
        }))
    } else {
        None
    };

    // Assemble modular frame processing chain.
    // Object detection runs before the horizon HUD so navigation text renders on top of boxes.
    let mut chain = ProcessorChain::new();
    if let Some(ref det_cfg) = config.detector {
        let detector = YoloDetectorProcessor::new(
            det_cfg,
            config.video_backend,
            config.hud_font_path.as_deref(),
            is_file_output,
        )
        .context("failed to initialize YOLO ONNX object detector")?;
        chain.add(detector);
    }
    if config.horizon_overlay {
        chain.add(HorizonOverlayProcessor::new(
            config.hud_font_path.as_deref(),
        ));
    }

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
    let mut worker_error: Option<anyhow::Error> = None;
    match pipeline_handle.await {
        Ok(Ok(())) => info!("Video pipeline worker exited cleanly"),
        Ok(Err(err)) => {
            error!(error = %err, "Video pipeline worker exited with error");
            worker_error = Some(err);
        }
        Err(join_err) => {
            error!(error = %join_err, "Video pipeline worker task panicked");
            worker_error = Some(join_err.into());
        }
    }

    let _ = shutdown_tx.send(true);
    if let Some(handle) = telemetry_handle
        && let Err(join_err) = handle.await
    {
        error!(error = %join_err, "Telemetry task panicked during shutdown");
    }

    info!("mastcam-core shutdown complete");
    if let Some(err) = worker_error {
        return Err(err);
    }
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
