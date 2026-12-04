use std::fs;
use std::path::{Path, PathBuf};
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

use crate::config::{Config, InputSource, OutputTarget, VideoBackend};
use crate::processor::{FrameContext, FrameProcessor, PipelineStats};
use crate::telemetry::{SharedTelemetry, read_snapshot};

/// Poll slice used for `appsink::try_pull_sample` so shutdown and bus events stay responsive.
const SAMPLE_POLL_MS: u64 = 200;
/// Minimum continuous frame count before exponential reconnect backoff resets.
const HEALTHY_SESSION_FRAMES: u64 = 30;
/// Maximum time to wait for `mp4mux` / `filesink` to finalize after sending EOS.
const EGRESS_EOS_TIMEOUT_SECS: u64 = 30;
/// Supported video file extensions when scanning a directory.
const VIDEO_EXTENSIONS: &[&str] = &["avi", "mp4", "mkv", "mov", "m4v", "webm", "ts"];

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

    fn finish_and_wait_eos(&self) -> Result<()> {
        self.send_eos();
        let Some(bus) = self.pipeline.bus() else {
            return Ok(());
        };
        let types = [gst::MessageType::Eos, gst::MessageType::Error];
        match bus.timed_pop_filtered(gst::ClockTime::from_seconds(EGRESS_EOS_TIMEOUT_SECS), &types) {
            Some(msg) => {
                use gst::MessageView;
                match msg.view() {
                    MessageView::Eos(_) => Ok(()),
                    MessageView::Error(err) => Err(anyhow!(
                        "egress pipeline error while finalizing: {} (debug: {:?})",
                        err.error(),
                        err.debug()
                    )),
                    _ => Ok(()),
                }
            }
            None => Err(anyhow!(
                "timed out after {}s waiting for egress pipeline EOS",
                EGRESS_EOS_TIMEOUT_SECS
            )),
        }
    }
}

impl Drop for EgressPipeline {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

/// Runs the video pipeline according to the configured input source:
/// - `InputSource::Rtsp`: resilient live RTSP ingest -> processing -> RTSP publish loop with backoff.
/// - `InputSource::VideoPath`: iterates through a local video file or directory, tagging objects
///   and writing either tagged MP4 files (`OUTPUT_VIDEO_DIR`) or a live RTSP stream (`OUTPUT_RTSP_URL`).
pub fn run_resilient_pipeline(
    config: Config,
    telemetry: SharedTelemetry,
    mut processor: Box<dyn FrameProcessor>,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    match &config.input {
        InputSource::Rtsp(input_url) => {
            let output_url = match &config.output {
                OutputTarget::Rtsp(url) => url.clone(),
                OutputTarget::VideoDir(_) => {
                    return Err(anyhow!(
                        "OUTPUT_VIDEO_DIR is only supported with INPUT_VIDEO_PATH"
                    ));
                }
            };
            run_rtsp_loop(
                &config,
                input_url,
                &output_url,
                &telemetry,
                processor.as_mut(),
                &shutdown,
            )
        }
        InputSource::VideoPath {
            path,
            loop_playlist,
            realtime,
            limit,
        } => run_video_playlist(
            &config,
            path,
            *loop_playlist,
            *realtime,
            *limit,
            &telemetry,
            processor.as_mut(),
            &shutdown,
        ),
    }
}

fn run_rtsp_loop(
    config: &Config,
    input_url: &str,
    output_url: &str,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<()> {
    let mut backoff = config.reconnect_initial;
    let mut attempt: u64 = 0;

    while !*shutdown.borrow() {
        attempt = attempt.saturating_add(1);
        info!(
            attempt,
            input_url,
            output_url,
            backend = %config.video_backend,
            "Starting video pipeline session"
        );

        let session_start = Instant::now();
        match run_single_rtsp_session(
            config,
            input_url,
            output_url,
            telemetry,
            processor,
            shutdown,
        ) {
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

        if sleep_with_shutdown(backoff, shutdown) {
            info!("Shutdown signal received during reconnect backoff");
            break;
        }

        backoff = (backoff * 2).min(config.reconnect_max);
    }

    Ok(())
}

/// Discovers a single video file or all supported videos in a directory (sorted by filename).
pub fn discover_video_files(path: &Path, limit: Option<usize>) -> Result<Vec<PathBuf>> {
    if !path.exists() {
        return Err(anyhow!(
            "INPUT_VIDEO_PATH '{}' does not exist",
            path.display()
        ));
    }

    let mut files = if path.is_file() {
        vec![path.to_path_buf()]
    } else if path.is_dir() {
        let mut collected = Vec::new();
        for entry in fs::read_dir(path)
            .with_context(|| format!("failed to read video directory '{}'", path.display()))?
        {
            let entry = entry?;
            let entry_path = entry.path();
            if entry_path.is_file() && is_supported_video_file(&entry_path) {
                collected.push(entry_path);
            }
        }
        collected.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        collected
    } else {
        return Err(anyhow!(
            "INPUT_VIDEO_PATH '{}' is neither a file nor a directory",
            path.display()
        ));
    };

    if files.is_empty() {
        return Err(anyhow!(
            "no supported video files ({}) found in '{}'",
            VIDEO_EXTENSIONS.join(", "),
            path.display()
        ));
    }

    if let Some(max_count) = limit {
        files.truncate(max_count);
    }

    Ok(files)
}

fn is_supported_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            let lower = ext.to_ascii_lowercase();
            VIDEO_EXTENSIONS.iter().any(|allowed| *allowed == lower)
        })
}

#[allow(clippy::too_many_arguments)]
fn run_video_playlist(
    config: &Config,
    input_path: &Path,
    loop_playlist: bool,
    realtime: bool,
    limit: Option<usize>,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<()> {
    let videos = discover_video_files(input_path, limit)?;
    let total_videos = videos.len();

    if let OutputTarget::VideoDir(ref out_dir) = config.output {
        fs::create_dir_all(out_dir).with_context(|| {
            format!(
                "failed to create OUTPUT_VIDEO_DIR '{}'",
                out_dir.display()
            )
        })?;
    }

    info!(
        input = %input_path.display(),
        video_count = total_videos,
        output = %config.output.describe(),
        loop_playlist,
        realtime,
        backend = %config.video_backend,
        "Starting local video playlist processing"
    );

    // For RTSP output, keep a single egress pipeline across consecutive videos of matching format
    // so MediaMTX / WebRTC viewers see an uninterrupted playlist.
    let mut shared_rtsp_egress: Option<EgressPipeline> = None;
    let mut continuous_pts_ns: u64 = 0;
    let mut pass: u64 = 0;
    let mut total_frames_all: u64 = 0;
    let batch_start = Instant::now();

    loop {
        pass = pass.saturating_add(1);
        for (idx, video_path) in videos.iter().enumerate() {
            if *shutdown.borrow() {
                if let Some(ref eg) = shared_rtsp_egress {
                    eg.send_eos();
                }
                return Ok(());
            }

            let file_name = video_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("video");

            info!(
                pass,
                index = idx + 1,
                total = total_videos,
                file = file_name,
                "Processing video"
            );

            processor.reset();

            let exit = match &config.output {
                OutputTarget::VideoDir(out_dir) => {
                    let stem = video_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("video");
                    let out_file = out_dir.join(format!("{stem}_tagged.mp4"));
                    let mut file_egress: Option<EgressPipeline> = None;
                    let mut file_pts_ns: u64 = 0;

                    let res = run_single_video_file(
                        config,
                        video_path,
                        file_name,
                        realtime,
                        EgressMode::File(&out_file),
                        &mut file_egress,
                        &mut file_pts_ns,
                        telemetry,
                        processor,
                        shutdown,
                    )?;

                    if let Some(eg) = file_egress.take() {
                        eg.finish_and_wait_eos().with_context(|| {
                            format!("failed to finalize tagged MP4 '{}'", out_file.display())
                        })?;
                        info!(output = %out_file.display(), "Saved tagged MP4 video");
                    }

                    processor.finish_source(file_name, Some(out_dir))?;
                    res
                }
                OutputTarget::Rtsp(output_url) => {
                    let res = run_single_video_file(
                        config,
                        video_path,
                        file_name,
                        realtime,
                        EgressMode::Rtsp(output_url),
                        &mut shared_rtsp_egress,
                        &mut continuous_pts_ns,
                        telemetry,
                        processor,
                        shutdown,
                    )?;
                    processor.finish_source(file_name, None)?;
                    res
                }
            };

            match exit {
                SessionExit::Shutdown => {
                    if let Some(ref eg) = shared_rtsp_egress {
                        eg.send_eos();
                    }
                    info!("Video playlist stopped cleanly after shutdown signal");
                    return Ok(());
                }
                SessionExit::StreamEnded { frames } => {
                    total_frames_all = total_frames_all.saturating_add(frames);
                }
            }
        }

        if !loop_playlist {
            let elapsed_secs = batch_start.elapsed().as_secs_f64();
            let avg_fps = if elapsed_secs > 0.0 {
                total_frames_all as f64 / elapsed_secs
            } else {
                0.0
            };
            info!(
                videos = total_videos,
                total_frames = total_frames_all,
                elapsed_secs = format_args!("{elapsed_secs:.1}"),
                avg_fps = format_args!("{avg_fps:.1}"),
                output = %config.output.describe(),
                "Finished processing all videos in playlist"
            );
            break;
        }
    }

    if let Some(ref eg) = shared_rtsp_egress {
        eg.send_eos();
    }
    Ok(())
}

enum EgressMode<'a> {
    Rtsp(&'a str),
    File(&'a Path),
}

enum SessionExit {
    Shutdown,
    StreamEnded { frames: u64 },
}

#[allow(clippy::too_many_arguments)]
fn run_single_video_file(
    config: &Config,
    video_path: &Path,
    source_name: &str,
    realtime: bool,
    egress_mode: EgressMode<'_>,
    egress: &mut Option<EgressPipeline>,
    continuous_pts_ns: &mut u64,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<SessionExit> {
    let ingest = build_file_ingest_pipeline(video_path, realtime)?;
    ingest
        .pipeline
        .set_state(gst::State::Playing)
        .with_context(|| {
            format!(
                "failed to start file ingest pipeline for '{}'",
                video_path.display()
            )
        })?;

    pump_frames(
        config,
        &ingest,
        Some(source_name),
        egress_mode,
        egress,
        continuous_pts_ns,
        telemetry,
        processor,
        shutdown,
    )
}

fn run_single_rtsp_session(
    config: &Config,
    input_url: &str,
    output_url: &str,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<SessionExit> {
    let ingest = build_rtsp_ingest_pipeline(config, input_url)?;
    ingest
        .pipeline
        .set_state(gst::State::Playing)
        .context("failed to set ingest pipeline to Playing")?;

    let mut egress: Option<EgressPipeline> = None;
    let mut continuous_pts_ns: u64 = 0;

    let res = pump_frames(
        config,
        &ingest,
        None,
        EgressMode::Rtsp(output_url),
        &mut egress,
        &mut continuous_pts_ns,
        telemetry,
        processor,
        shutdown,
    );

    if matches!(res, Ok(SessionExit::Shutdown))
        && let Some(ref eg) = egress
    {
        eg.send_eos();
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn pump_frames(
    config: &Config,
    ingest: &IngestPipeline,
    source_name: Option<&str>,
    egress_mode: EgressMode<'_>,
    egress: &mut Option<EgressPipeline>,
    continuous_pts_ns: &mut u64,
    telemetry: &SharedTelemetry,
    processor: &mut dyn FrameProcessor,
    shutdown: &watch::Receiver<bool>,
) -> Result<SessionExit> {
    let mut last_frame_at = Instant::now();
    let session_start = Instant::now();
    let mut first_pts_ns: Option<u64> = None;
    let pts_base_offset_ns = *continuous_pts_ns;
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
        if let Some(ref eg) = *egress
            && let Some(BusStatus::Eos) = poll_pipeline_bus(&eg.pipeline, "egress")?
        {
            return Err(anyhow!("egress pipeline received unexpected EOS"));
        }

        let Some(sample) = ingest
            .appsink
            .try_pull_sample(gst::ClockTime::from_mseconds(SAMPLE_POLL_MS))
        else {
            if ingest.appsink.is_eos() {
                return Ok(SessionExit::StreamEnded {
                    frames: frame_index,
                });
            }
            if source_name.is_none() && last_frame_at.elapsed() >= config.frame_timeout {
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

            let new_egress = match egress_mode {
                EgressMode::Rtsp(output_url) => {
                    build_rtsp_egress_pipeline(config, output_url, stream_format)?
                }
                EgressMode::File(output_path) => {
                    build_file_egress_pipeline(config, output_path, stream_format)?
                }
            };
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
                "Egress video pipeline started"
            );
            *egress = Some(new_egress);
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
            source_name,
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

            let frame_duration_ns = if let Some(dur) = buffer.duration() {
                dur.nseconds()
            } else if stream_format.fps_num > 0 && stream_format.fps_den > 0 {
                (1_000_000_000_u64 * stream_format.fps_den as u64) / (stream_format.fps_num as u64)
            } else {
                33_333_333
            };

            let out_pts_ns = match egress_mode {
                EgressMode::File(_) => {
                    let pts = (frame_index - 1).saturating_mul(frame_duration_ns);
                    *continuous_pts_ns = pts.saturating_add(frame_duration_ns);
                    pts
                }
                EgressMode::Rtsp(_) => {
                    let relative_pts = compute_monotonic_pts(
                        raw_pts_ns,
                        &mut first_pts_ns,
                        &mut 0,
                        session_start,
                    );
                    let candidate = pts_base_offset_ns.saturating_add(relative_pts);
                    let monotonic = if candidate <= *continuous_pts_ns && *continuous_pts_ns > 0 {
                        continuous_pts_ns.saturating_add(frame_duration_ns.max(1_000_000))
                    } else {
                        candidate
                    };
                    *continuous_pts_ns = monotonic;
                    monotonic
                }
            };
            out_buf_ref.set_pts(gst::ClockTime::from_nseconds(out_pts_ns));
            out_buf_ref.set_duration(gst::ClockTime::from_nseconds(frame_duration_ns));

            let mut out_map = out_buf_ref
                .map_writable()
                .context("failed to map output GStreamer buffer writable")?;
            out_map.copy_from_slice(&frame_buf);
        }

        if let Some(ref eg) = *egress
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
                source = source_name.unwrap_or("rtsp"),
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

fn build_file_ingest_pipeline(video_path: &Path, realtime: bool) -> Result<IngestPipeline> {
    let pipeline = gst::Pipeline::with_name("mastcam-file-ingest");

    let filesrc = make_element("filesrc", "file_source")?;
    let location = video_path
        .to_str()
        .ok_or_else(|| anyhow!("video path '{}' is not valid UTF-8", video_path.display()))?;
    filesrc.set_property("location", location);

    let decodebin = make_element("decodebin", "video_decodebin")?;
    let convert = make_element("videoconvert", "ingest_convert")?;
    let capsfilter = make_element("capsfilter", "rgba_caps")?;
    let rgba_caps = gst::Caps::builder("video/x-raw")
        .field("format", "RGBA")
        .build();
    capsfilter.set_property("caps", &rgba_caps);

    let appsink = gst_app::AppSink::builder()
        .name("frame_sink")
        .sync(realtime)
        .max_buffers(4)
        .drop(false)
        .build();
    appsink.set_property("emit-signals", false);

    pipeline.add_many([
        &filesrc,
        &decodebin,
        &convert,
        &capsfilter,
        appsink.upcast_ref(),
    ])?;

    filesrc
        .link(&decodebin)
        .context("failed to link filesrc to decodebin")?;
    gst::Element::link_many([&convert, &capsfilter, appsink.upcast_ref()])
        .context("failed to link file ingest tail elements")?;

    // Dynamically link decodebin's decoded video pad to videoconvert.
    let convert_weak = convert.downgrade();
    decodebin.connect_pad_added(move |_src, new_pad| {
        let Some(convert_elem) = convert_weak.upgrade() else {
            return;
        };
        let Some(sink_pad) = convert_elem.static_pad("sink") else {
            return;
        };
        if sink_pad.is_linked() {
            debug!(pad = %new_pad.name(), "File ingest convert sink pad already linked; ignoring extra pad");
            return;
        }

        let Some(caps) = new_pad.current_caps().or_else(|| Some(new_pad.query_caps(None))) else {
            return;
        };
        let Some(structure) = caps.structure(0) else {
            return;
        };
        if !structure.name().as_str().starts_with("video/") {
            debug!(pad = %new_pad.name(), caps = %caps, "Ignoring non-video pad from decodebin");
            return;
        }

        match new_pad.link(&sink_pad) {
            Ok(_) => debug!(pad = %new_pad.name(), "Linked decodebin video pad to videoconvert"),
            Err(err) => error!(pad = %new_pad.name(), error = ?err, "Failed to link decodebin video pad"),
        }
    });

    Ok(IngestPipeline { pipeline, appsink })
}

fn build_rtsp_ingest_pipeline(config: &Config, input_url: &str) -> Result<IngestPipeline> {
    let pipeline = gst::Pipeline::with_name("mastcam-ingest");

    let rtspsrc = make_element("rtspsrc", "rtsp_source")?;
    rtspsrc.set_property("location", input_url);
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

fn build_rtsp_egress_pipeline(
    config: &Config,
    output_url: &str,
    format: StreamFormat,
) -> Result<EgressPipeline> {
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

    let encoder = build_h264_encoder(config.video_backend, config.target_bitrate_kbps, true)?;

    // Emit SPS/PPS with every IDR keyframe so WebRTC viewers on MediaMTX lock on immediately.
    let parse = make_element("h264parse", "egress_h264_parse")?;
    parse.set_property("config-interval", -1_i32);

    let rtsp_sink = make_element("rtspclientsink", "rtsp_publish_sink")?;
    rtsp_sink.set_property("location", output_url);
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

fn build_file_egress_pipeline(
    config: &Config,
    output_path: &Path,
    format: StreamFormat,
) -> Result<EgressPipeline> {
    let pipeline = gst::Pipeline::with_name("mastcam-file-egress");

    let src_caps = gst::Caps::builder("video/x-raw")
        .field("format", "RGBA")
        .field("width", format.width as i32)
        .field("height", format.height as i32)
        .field("framerate", gst::Fraction::new(format.fps_num, format.fps_den))
        .build();

    let appsrc = gst_app::AppSrc::builder()
        .name("frame_src")
        .caps(&src_caps)
        .is_live(false)
        .format(gst::Format::Time)
        .block(true)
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

    let encoder = build_h264_encoder(config.video_backend, config.target_bitrate_kbps, false)?;
    let parse = make_element("h264parse", "egress_h264_parse")?;
    let mux = make_element("mp4mux", "egress_mp4mux")?;
    let filesink = make_element("filesink", "egress_filesink")?;
    let location = output_path
        .to_str()
        .ok_or_else(|| anyhow!("output path '{}' is not valid UTF-8", output_path.display()))?;
    filesink.set_property("location", location);

    pipeline.add_many([
        appsrc.upcast_ref(),
        &convert,
        &enc_capsfilter,
        &encoder,
        &parse,
        &mux,
        &filesink,
    ])?;

    gst::Element::link_many([
        appsrc.upcast_ref(),
        &convert,
        &enc_capsfilter,
        &encoder,
        &parse,
        &mux,
        &filesink,
    ])
    .context("failed to link file egress pipeline elements")?;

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

fn build_h264_encoder(
    backend: VideoBackend,
    bitrate_kbps: u32,
    low_latency: bool,
) -> Result<gst::Element> {
    match backend {
        VideoBackend::Cpu => {
            let enc = make_element("x264enc", "h264_encoder")?;
            if low_latency {
                enc.set_property_from_str("tune", "zerolatency");
                enc.set_property_from_str("speed-preset", "ultrafast");
                enc.set_property("key-int-max", 30_u32);
            } else {
                enc.set_property_from_str("speed-preset", "veryfast");
                enc.set_property("key-int-max", 60_u32);
            }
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
                enc.set_property("key-int-max", if low_latency { 30_u32 } else { 60_u32 });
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

    #[test]
    fn recognizes_supported_video_extensions() {
        assert!(is_supported_video_file(Path::new("MVI_1448_VIS_Haze.avi")));
        assert!(is_supported_video_file(Path::new("clip.MP4")));
        assert!(is_supported_video_file(Path::new("dock.mkv")));
        assert!(!is_supported_video_file(Path::new("notes.txt")));
        assert!(!is_supported_video_file(Path::new("labels.json")));
    }
}
