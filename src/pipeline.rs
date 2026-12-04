use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use gstreamer_video::prelude::*;
use image::RgbaImage;
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

use crate::config::{Config, VideoBackend};
use crate::processor::{FrameContext, FrameProcessor, PipelineStats};
use crate::telemetry::{SharedTelemetry, read_snapshot};

/// Poll slice used for `appsink::try_pull_sample` so shutdown and bus events stay responsive.
const SAMPLE_POLL_MS: u64 = 200;
/// Minimum continuous frame count before exponential reconnect backoff resets.
const HEALTHY_SESSION_FRAMES: u64 = 30;

/// Negotiated stream geometry from the upstream RTSP decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StreamFormat {
    width: u32,
    height: u32,
    fps_num: i32,
    fps_den: i32,
}

/// Active GStreamer ingest pipeline pulling RGBA frames via `appsink`.
struct IngestPipeline {
    pipeline: gst::Pipeline,
    appsink: gst_app::AppSink,
}

impl Drop for IngestPipeline {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

/// Active GStreamer egress pipeline pushing processed RGBA frames via `appsrc` to MediaMTX.
struct EgressPipeline {
    pipeline: gst::Pipeline,
    appsrc: gst_app::AppSrc,
    format: StreamFormat,
}

impl EgressPipeline {
    fn send_eos(&self) {
        let _ = self.appsrc.end_of_stream();
    }
}

impl Drop for EgressPipeline {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

/// Runs the resilient RTSP ingest -> frame processing -> RTSP publish loop.
///
/// Automatically reconnects with exponential backoff whenever the upstream Raspberry Pi
/// RTSP stream drops, stalls, or fails to negotiate, and exits cleanly when `shutdown` fires.
pub fn run_resilient_pipeline(
    config: Config,
    telemetry: SharedTelemetry,
    mut processor: Box<dyn FrameProcessor>,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let mut backoff = config.reconnect_initial;
    let mut attempt: u64 = 0;

    while !*shutdown.borrow() {
        attempt = attempt.saturating_add(1);
        info!(
            attempt,
            input_url = %config.input_rtsp_url,
            output_url = %config.output_rtsp_url,
            backend = %config.video_backend,
            "Starting video pipeline session"
        );

        let session_start = Instant::now();
        match run_single_session(&config, &telemetry, processor.as_mut(), &shutdown) {
            Ok(SessionExit::Shutdown) => {
                info!("Video pipeline exited cleanly after shutdown signal");
                break;
            }
            Ok(SessionExit::StreamEnded { frames }) => {
                if frames >= HEALTHY_SESSION_FRAMES
                    || session_start.elapsed() >= Duration::from_secs(5)
                {
                    backoff = config.reconnect_initial;
                }
                warn!(
                    frames,
                    retry_in_ms = backoff.as_millis() as u64,
                    "Upstream stream ended; scheduling reconnect"
                );
            }
            Err(err) => {
                if session_start.elapsed() >= Duration::from_secs(10) {
                    backoff = config.reconnect_initial;
                }
                error!(
                    error = %err,
                    retry_in_ms = backoff.as_millis() as u64,
                    "Video pipeline session failed; scheduling reconnect"
                );
            }
        }

        if sleep_with_shutdown(backoff, &shutdown) {
            info!("Shutdown signal received during reconnect backoff");
            break;
        }

        backoff = (backoff * 2).min(config.reconnect_max);
    }

    Ok(())
}

enum SessionExit {
    Shutdown,
    StreamEnded { frames: u64 },
}

fn run_single_session(
    config: &Config,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<SessionExit> {
    let ingest = build_ingest_pipeline(config)?;
    ingest
        .pipeline
        .set_state(gst::State::Playing)
        .context("failed to set ingest pipeline to Playing")?;

    let mut egress: Option<EgressPipeline> = None;
    let mut last_frame_at = Instant::now();
    let session_start = Instant::now();
    let mut first_pts_ns: Option<u64> = None;
    let mut last_pts_ns: u64 = 0;
    let mut frame_index: u64 = 0;

    // Periodic metrics window
    let mut window_start = Instant::now();
    let mut window_frames: u64 = 0;
    let mut window_latency_sum_ms: f64 = 0.0;
    let mut window_latency_max_ms: f64 = 0.0;
    let mut current_fps: f64 = 0.0;
    let mut avg_latency_ms: f64 = 0.0;
    let mut last_latency_ms: f64 = 0.0;

    let mut frame_buf: Vec<u8> = Vec::new();

    loop {
        if *shutdown.borrow() {
            if let Some(ref eg) = egress {
                eg.send_eos();
            }
            return Ok(SessionExit::Shutdown);
        }

        // Check ingest bus for asynchronous errors or EOS.
        if let Some(bus_event) = poll_pipeline_bus(&ingest.pipeline, "ingest")? {
            match bus_event {
                BusStatus::Eos => {
                    return Ok(SessionExit::StreamEnded {
                        frames: frame_index,
                    });
                }
            }
        }

        // Check egress bus if the output pipeline has started.
        if let Some(ref eg) = egress
            && let Some(BusStatus::Eos) = poll_pipeline_bus(&eg.pipeline, "egress")?
        {
            return Err(anyhow!("egress RTSP publish pipeline received EOS"));
        }

        let Some(sample) = ingest
            .appsink
            .try_pull_sample(gst::ClockTime::from_mseconds(SAMPLE_POLL_MS))
        else {
            if last_frame_at.elapsed() >= config.frame_timeout {
                return Err(anyhow!(
                    "no frames received from upstream for {} ms (stream stalled)",
                    config.frame_timeout.as_millis()
                ));
            }
            continue;
        };

        last_frame_at = Instant::now();

        let caps = sample
            .caps()
            .ok_or_else(|| anyhow!("appsink sample is missing caps"))?;
        let video_info = gst_video::VideoInfo::from_caps(caps)
            .context("failed to parse VideoInfo from appsink caps")?;

        let stream_format = extract_stream_format(&video_info);

        // Lazily initialize (or rebuild) the egress pipeline to match negotiated caps.
        let needs_rebuild = egress
            .as_ref()
            .is_none_or(|eg| eg.format != stream_format);
        if needs_rebuild {
            if let Some(old_egress) = egress.take() {
                warn!(
                    old_width = old_egress.format.width,
                    old_height = old_egress.format.height,
                    new_width = stream_format.width,
                    new_height = stream_format.height,
                    "Upstream stream format changed; recreating egress pipeline"
                );
                old_egress.send_eos();
                drop(old_egress);
            }

            let new_egress = build_egress_pipeline(config, stream_format)?;
            new_egress
                .pipeline
                .set_state(gst::State::Playing)
                .context("failed to set egress pipeline to Playing")?;
            info!(
                width = stream_format.width,
                height = stream_format.height,
                fps_num = stream_format.fps_num,
                fps_den = stream_format.fps_den,
                backend = %config.video_backend,
                output_url = %config.output_rtsp_url,
                "Egress RTSP publish pipeline started"
            );
            egress = Some(new_egress);
        }

        let buffer = sample
            .buffer()
            .ok_or_else(|| anyhow!("appsink sample is missing buffer"))?;

        let raw_pts_ns = buffer.pts().map(gst::ClockTime::nseconds);
        let mapped_frame = gst_video::VideoFrameRef::from_buffer_ref_readable(buffer, &video_info)
            .map_err(|_| anyhow!("failed to map incoming GStreamer video buffer"))?;

        let width = video_info.width();
        let height = video_info.height();
        let row_bytes = (width as usize) * 4;
        let tight_len = row_bytes * (height as usize);
        frame_buf.resize(tight_len, 0);

        let src_data = mapped_frame
            .plane_data(0)
            .context("missing RGBA plane data in mapped video frame")?;
        let stride = mapped_frame.plane_stride()[0] as usize;

        if stride == row_bytes && src_data.len() >= tight_len {
            frame_buf.copy_from_slice(&src_data[..tight_len]);
        } else {
            // Strip per-row alignment padding (common with VA-API / hardware decoders).
            for y in 0..(height as usize) {
                let src_start = y * stride;
                let dst_start = y * row_bytes;
                frame_buf[dst_start..dst_start + row_bytes]
                    .copy_from_slice(&src_data[src_start..src_start + row_bytes]);
            }
        }
        drop(mapped_frame);

        let mut rgba = RgbaImage::from_raw(width, height, std::mem::take(&mut frame_buf))
            .ok_or_else(|| anyhow!("failed to construct RgbaImage from frame buffer"))?;

        let telemetry_snapshot = read_snapshot(telemetry);
        let ctx = FrameContext {
            width,
            height,
            pts_ns: raw_pts_ns,
            frame_index,
            telemetry: telemetry_snapshot,
            stats: PipelineStats {
                fps: current_fps,
                last_latency_ms,
                avg_latency_ms,
                backend: config.video_backend,
            },
        };

        let proc_start = Instant::now();
        processor.process(&mut rgba, &ctx)?;
        let proc_ms = proc_start.elapsed().as_secs_f64() * 1_000.0;

        frame_index = frame_index.saturating_add(1);
        window_frames = window_frames.saturating_add(1);
        last_latency_ms = proc_ms;
        window_latency_sum_ms += proc_ms;
        if proc_ms > window_latency_max_ms {
            window_latency_max_ms = proc_ms;
        }

        // Convert processed RGBA image back into a tightly packed GStreamer buffer.
        frame_buf = rgba.into_raw();
        let mut out_buffer = gst::Buffer::with_size(frame_buf.len())
            .context("failed to allocate output GStreamer buffer")?;
        {
            let out_buf_ref = out_buffer
                .get_mut()
                .ok_or_else(|| anyhow!("failed to obtain mutable output buffer"))?;

            let out_pts_ns = compute_monotonic_pts(
                raw_pts_ns,
                &mut first_pts_ns,
                &mut last_pts_ns,
                session_start,
            );
            out_buf_ref.set_pts(gst::ClockTime::from_nseconds(out_pts_ns));

            if let Some(dur) = buffer.duration() {
                out_buf_ref.set_duration(dur);
            } else if stream_format.fps_num > 0 && stream_format.fps_den > 0 {
                let frame_ns = (1_000_000_000_u64 * stream_format.fps_den as u64)
                    / (stream_format.fps_num as u64);
                out_buf_ref.set_duration(gst::ClockTime::from_nseconds(frame_ns));
            }

            let mut out_map = out_buf_ref
                .map_writable()
                .context("failed to map output GStreamer buffer writable")?;
            out_map.copy_from_slice(&frame_buf);
        }

        if let Some(ref eg) = egress
            && let Err(flow_err) = eg.appsrc.push_buffer(out_buffer)
        {
            return Err(anyhow!("appsrc push_buffer failed: {flow_err:?}"));
        }

        // Emit periodic structured metrics logs.
        let elapsed = window_start.elapsed();
        if elapsed >= config.metrics_log_interval {
            let secs = elapsed.as_secs_f64();
            current_fps = window_frames as f64 / secs;
            avg_latency_ms = if window_frames > 0 {
                window_latency_sum_ms / window_frames as f64
            } else {
                0.0
            };

            info!(
                fps = format_args!("{current_fps:.1}"),
                avg_proc_ms = format_args!("{avg_latency_ms:.2}"),
                max_proc_ms = format_args!("{window_latency_max_ms:.2}"),
                frames_total = frame_index,
                roll_deg = format_args!("{:.1}", telemetry_snapshot.roll_deg),
                pitch_deg = format_args!("{:.1}", telemetry_snapshot.pitch_deg),
                backend = %config.video_backend,
                "Pipeline performance metrics"
            );

            window_start = Instant::now();
            window_frames = 0;
            window_latency_sum_ms = 0.0;
            window_latency_max_ms = 0.0;
        }
    }
}

fn build_ingest_pipeline(config: &Config) -> Result<IngestPipeline> {
    let pipeline = gst::Pipeline::with_name("mastcam-ingest");

    let rtspsrc = make_element("rtspsrc", "rtsp_source")?;
    rtspsrc.set_property("location", &config.input_rtsp_url);
    rtspsrc.set_property("latency", config.rtsp_latency_ms);
    rtspsrc.set_property("drop-on-latency", true);
    // Prefer TCP interleaved transport for reliable traversal of Wi-Fi and Docker host networking.
    rtspsrc.set_property_from_str("protocols", "tcp");

    let depay = make_element("rtph264depay", "h264_depay")?;
    let parse = make_element("h264parse", "h264_parse")?;
    let decoder = build_h264_decoder(config.video_backend)?;
    let convert = make_element("videoconvert", "ingest_convert")?;
    let capsfilter = make_element("capsfilter", "rgba_caps")?;
    let rgba_caps = gst::Caps::builder("video/x-raw")
        .field("format", "RGBA")
        .build();
    capsfilter.set_property("caps", &rgba_caps);

    let appsink = gst_app::AppSink::builder()
        .name("frame_sink")
        .sync(false)
        .max_buffers(2)
        .drop(true)
        .build();
    appsink.set_property("emit-signals", false);

    pipeline.add_many([
        &rtspsrc,
        &depay,
        &parse,
        &decoder,
        &convert,
        &capsfilter,
        appsink.upcast_ref(),
    ])?;

    gst::Element::link_many([
        &depay,
        &parse,
        &decoder,
        &convert,
        &capsfilter,
        appsink.upcast_ref(),
    ])
    .context("failed to link ingest pipeline elements")?;

    // Link dynamic RTP video pad from rtspsrc to rtph264depay once SDP negotiation completes.
    let depay_weak = depay.downgrade();
    rtspsrc.connect_pad_added(move |_src, new_pad| {
        let Some(depay_elem) = depay_weak.upgrade() else {
            return;
        };

        let Some(sink_pad) = depay_elem.static_pad("sink") else {
            return;
        };
        if sink_pad.is_linked() {
            debug!(pad = %new_pad.name(), "Ingest depay sink pad already linked; ignoring extra pad");
            return;
        }

        let Some(caps) = new_pad.current_caps().or_else(|| Some(new_pad.query_caps(None))) else {
            return;
        };
        let Some(structure) = caps.structure(0) else {
            return;
        };

        let is_video_rtp = structure.name().as_str() == "application/x-rtp"
            && structure
                .get::<&str>("media")
                .is_ok_and(|media| media == "video");

        if !is_video_rtp {
            debug!(pad = %new_pad.name(), caps = %caps, "Ignoring non-video RTSP pad");
            return;
        }

        match new_pad.link(&sink_pad) {
            Ok(_) => info!(pad = %new_pad.name(), "Linked RTSP video RTP pad to rtph264depay"),
            Err(err) => error!(pad = %new_pad.name(), error = ?err, "Failed to link RTSP video pad"),
        }
    });

    Ok(IngestPipeline { pipeline, appsink })
}

fn build_egress_pipeline(config: &Config, format: StreamFormat) -> Result<EgressPipeline> {
    let pipeline = gst::Pipeline::with_name("mastcam-egress");

    let src_caps = gst::Caps::builder("video/x-raw")
        .field("format", "RGBA")
        .field("width", format.width as i32)
        .field("height", format.height as i32)
        .field("framerate", gst::Fraction::new(format.fps_num, format.fps_den))
        .build();

    let appsrc = gst_app::AppSrc::builder()
        .name("frame_src")
        .caps(&src_caps)
        .is_live(true)
        .format(gst::Format::Time)
        .block(false)
        .do_timestamp(false)
        .stream_type(gst_app::AppStreamType::Stream)
        .build();

    let convert = make_element("videoconvert", "egress_convert")?;
    let enc_capsfilter = make_element("capsfilter", "enc_input_caps")?;
    let encoder_pixel_format = match config.video_backend {
        VideoBackend::Cpu => "I420",
        VideoBackend::Vaapi => "NV12",
    };
    let enc_input_caps = gst::Caps::builder("video/x-raw")
        .field("format", encoder_pixel_format)
        .build();
    enc_capsfilter.set_property("caps", &enc_input_caps);

    let encoder = build_h264_encoder(config.video_backend, config.target_bitrate_kbps)?;

    // Emit SPS/PPS with every IDR keyframe so WebRTC viewers on MediaMTX lock on immediately.
    let parse = make_element("h264parse", "egress_h264_parse")?;
    parse.set_property("config-interval", -1_i32);

    let rtsp_sink = make_element("rtspclientsink", "rtsp_publish_sink")?;
    rtsp_sink.set_property("location", &config.output_rtsp_url);
    rtsp_sink.set_property_from_str("protocols", "tcp");
    if rtsp_sink.has_property("latency", None) {
        rtsp_sink.set_property("latency", 0_u32);
    }

    pipeline.add_many([
        appsrc.upcast_ref(),
        &convert,
        &enc_capsfilter,
        &encoder,
        &parse,
        &rtsp_sink,
    ])?;

    gst::Element::link_many([
        appsrc.upcast_ref(),
        &convert,
        &enc_capsfilter,
        &encoder,
        &parse,
        &rtsp_sink,
    ])
    .context("failed to link egress pipeline elements")?;

    Ok(EgressPipeline {
        pipeline,
        appsrc,
        format,
    })
}

fn build_h264_decoder(backend: VideoBackend) -> Result<gst::Element> {
    match backend {
        VideoBackend::Cpu => make_element("avdec_h264", "h264_decoder"),
        VideoBackend::Vaapi => make_element("vah264dec", "h264_decoder").with_context(|| {
            "VA-API decoder 'vah264dec' unavailable; ensure gstreamer1.0-plugins-bad and Intel VA-API drivers are installed"
        }),
    }
}

fn build_h264_encoder(backend: VideoBackend, bitrate_kbps: u32) -> Result<gst::Element> {
    match backend {
        VideoBackend::Cpu => {
            let enc = make_element("x264enc", "h264_encoder")?;
            enc.set_property_from_str("tune", "zerolatency");
            enc.set_property_from_str("speed-preset", "ultrafast");
            enc.set_property("key-int-max", 30_u32);
            enc.set_property("bitrate", bitrate_kbps);
            Ok(enc)
        }
        VideoBackend::Vaapi => {
            // Intel Gen12+ low-power iGPUs (e.g., N150) may expose either `vah264enc` or `vah264lpenc`.
            let factory_name = if gst::ElementFactory::find("vah264enc").is_some() {
                "vah264enc"
            } else if gst::ElementFactory::find("vah264lpenc").is_some() {
                info!(
                    "Element 'vah264enc' not exposed by hardware; using Intel low-power 'vah264lpenc'"
                );
                "vah264lpenc"
            } else {
                return Err(anyhow!(
                    "neither 'vah264enc' nor 'vah264lpenc' is available; verify /dev/dri passthrough and Intel VA-API drivers"
                ));
            };

            let enc = make_element(factory_name, "h264_encoder")?;
            if enc.has_property("key-int-max", None) {
                enc.set_property("key-int-max", 30_u32);
            }
            if enc.has_property("bitrate", None) {
                enc.set_property("bitrate", bitrate_kbps);
            }
            Ok(enc)
        }
    }
}

fn make_element(factory: &str, name: &str) -> Result<gst::Element> {
    gst::ElementFactory::make(factory)
        .name(name)
        .build()
        .with_context(|| format!("failed to create GStreamer element '{factory}' (name: '{name}')"))
}

enum BusStatus {
    Eos,
}

fn poll_pipeline_bus(pipeline: &gst::Pipeline, label: &str) -> Result<Option<BusStatus>> {
    let Some(bus) = pipeline.bus() else {
        return Ok(None);
    };

    while let Some(msg) = bus.pop() {
        use gst::MessageView;
        match msg.view() {
            MessageView::Error(err) => {
                let src = err
                    .src()
                    .map(|s| s.path_string().to_string())
                    .unwrap_or_else(|| "unknown".to_owned());
                return Err(anyhow!(
                    "{label} pipeline error from {src}: {} (debug: {:?})",
                    err.error(),
                    err.debug()
                ));
            }
            MessageView::Eos(_) => {
                warn!(pipeline = label, "Received EOS on GStreamer bus");
                return Ok(Some(BusStatus::Eos));
            }
            MessageView::Warning(w) => {
                let src = w
                    .src()
                    .map(|s| s.path_string().to_string())
                    .unwrap_or_else(|| "unknown".to_owned());
                warn!(pipeline = label, source = %src, warning = %w.error(), "GStreamer warning");
            }
            _ => {}
        }
    }

    Ok(None)
}

fn extract_stream_format(info: &gst_video::VideoInfo) -> StreamFormat {
    let fps = info.fps();
    let (fps_num, fps_den) = if fps.numer() > 0 && fps.denom() > 0 {
        (fps.numer(), fps.denom())
    } else {
        // Default to 30 fps when upstream RTSP caps omit an explicit framerate.
        (30, 1)
    };

    StreamFormat {
        width: info.width(),
        height: info.height(),
        fps_num,
        fps_den,
    }
}

fn compute_monotonic_pts(
    raw_pts_ns: Option<u64>,
    first_pts_ns: &mut Option<u64>,
    last_pts_ns: &mut u64,
    session_start: Instant,
) -> u64 {
    let candidate = match raw_pts_ns {
        Some(pts) => {
            let base = *first_pts_ns.get_or_insert(pts);
            pts.saturating_sub(base)
        }
        None => session_start.elapsed().as_nanos() as u64,
    };

    let monotonic = if candidate <= *last_pts_ns && *last_pts_ns > 0 {
        last_pts_ns.saturating_add(1_000_000) // +1 ms guard against non-monotonic timestamps
    } else {
        candidate
    };
    *last_pts_ns = monotonic;
    monotonic
}

/// Sleeps for `duration` while checking `shutdown` every 100 ms. Returns `true` if interrupted.
fn sleep_with_shutdown(duration: Duration, shutdown: &watch::Receiver<bool>) -> bool {
    let deadline = Instant::now() + duration;
    while Instant::now() < deadline {
        if *shutdown.borrow() {
            return true;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        thread::sleep(remaining.min(Duration::from_millis(100)));
    }
    *shutdown.borrow()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_pts_handles_zero_and_backwards_jumps() {
        let start = Instant::now();
        let mut first = None;
        let mut last = 0;

        let p0 = compute_monotonic_pts(Some(1_000_000_000), &mut first, &mut last, start);
        let p1 = compute_monotonic_pts(Some(1_033_333_333), &mut first, &mut last, start);
        let p2 = compute_monotonic_pts(Some(1_010_000_000), &mut first, &mut last, start);

        assert_eq!(p0, 0);
        assert_eq!(p1, 33_333_333);
        assert!(p2 > p1, "PTS must remain strictly monotonic");
    }
}
