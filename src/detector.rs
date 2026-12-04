use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ab_glyph::{FontVec, PxScale};
use anyhow::{Context, Result, anyhow};
use image::{Rgba, RgbaImage};
use imageproc::drawing::{draw_hollow_rect_mut, draw_text_mut};
use imageproc::rect::Rect;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use serde::Serialize;
use tracing::{debug, info, warn};

use crate::config::{DetectorConfig, VideoBackend};
use crate::processor::{
    FrameContext, FrameProcessor, blend_filled_rect, draw_bitmap_text, load_hud_font,
};

/// Bounding box detection mapped back to the original video frame coordinates.
#[derive(Debug, Clone, Serialize)]
pub struct Detection {
    pub class_id: usize,
    pub label: String,
    pub confidence: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// Serialized per-frame detection entry written to `<video>_detections.json` in batch mode.
#[derive(Debug, Clone, Serialize)]
struct FrameDetectionRecord {
    frame_index: u64,
    pts_ms: Option<u64>,
    inference_ms: f64,
    detections: Vec<Detection>,
}

/// Per-video summary written alongside tagged videos in batch mode.
#[derive(Debug, Clone, Serialize)]
struct VideoDetectionReport {
    source: String,
    frames_processed: u64,
    frames_with_detections: u64,
    total_detections: u64,
    avg_inference_ms: f64,
    class_counts: BTreeMap<String, u64>,
    frames: Vec<FrameDetectionRecord>,
}

#[derive(Debug, Default)]
struct SourceStats {
    frames_processed: u64,
    frames_with_detections: u64,
    total_detections: u64,
    inference_ms_sum: f64,
    inference_runs: u64,
    class_counts: BTreeMap<String, u64>,
    records: Vec<FrameDetectionRecord>,
}

impl SourceStats {
    fn clear(&mut self) {
        self.frames_processed = 0;
        self.frames_with_detections = 0;
        self.total_detections = 0;
        self.inference_ms_sum = 0.0;
        self.inference_runs = 0;
        self.class_counts.clear();
        self.records.clear();
    }

    fn record_frame(
        &mut self,
        ctx: &FrameContext<'_>,
        detections: &[Detection],
        inference_ms: Option<f64>,
        record_per_frame: bool,
    ) {
        self.frames_processed = self.frames_processed.saturating_add(1);
        if let Some(ms) = inference_ms {
            self.inference_ms_sum += ms;
            self.inference_runs = self.inference_runs.saturating_add(1);
        }
        if !detections.is_empty() {
            self.frames_with_detections = self.frames_with_detections.saturating_add(1);
            self.total_detections = self.total_detections.saturating_add(detections.len() as u64);
            for det in detections {
                *self.class_counts.entry(det.label.clone()).or_insert(0) += 1;
            }
            if record_per_frame {
                self.records.push(FrameDetectionRecord {
                    frame_index: ctx.frame_index,
                    pts_ms: ctx.pts_ns.map(|ns| ns / 1_000_000),
                    inference_ms: inference_ms.unwrap_or(0.0),
                    detections: detections.to_vec(),
                });
            }
        }
    }
}

#[derive(Debug, Clone)]
struct DetectionSnapshot {
    detections: Vec<Detection>,
    updated_at: Instant,
    inference_ms: f64,
}

struct InferenceJob {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
struct LetterboxParams {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    input_size: u32,
}

/// Label resolver supporting either a custom line-separated label file or
/// built-in marine-relevant COCO class names.
#[derive(Debug, Clone)]
enum LabelMap {
    Custom(Vec<String>),
    DefaultCocoMarine,
}

impl LabelMap {
    fn load(labels_path: Option<&Path>) -> Result<Self> {
        let Some(path) = labels_path else {
            return Ok(Self::DefaultCocoMarine);
        };

        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read YOLO labels file '{}'", path.display()))?;
        let labels: Vec<String> = raw
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(ToOwned::to_owned)
            .collect();

        if labels.is_empty() {
            return Err(anyhow!("YOLO labels file '{}' is empty", path.display()));
        }

        info!(
            labels_path = %path.display(),
            count = labels.len(),
            "Loaded custom YOLO class labels"
        );
        Ok(Self::Custom(labels))
    }

    fn resolve(&self, class_id: usize) -> String {
        match self {
            Self::Custom(labels) => labels
                .get(class_id)
                .cloned()
                .unwrap_or_else(|| format!("class_{class_id}")),
            Self::DefaultCocoMarine => default_marine_coco_name(class_id)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| format!("class_{class_id}")),
        }
    }
}

/// Maps common marine-relevant COCO class indices to human-readable names.
fn default_marine_coco_name(class_id: usize) -> Option<&'static str> {
    match class_id {
        0 => Some("person"),
        1 => Some("bicycle"),
        2 => Some("car"),
        4 => Some("airplane"),
        8 => Some("boat"),
        14 => Some("bird"),
        15 => Some("cat"),
        16 => Some("dog"),
        37 => Some("surfboard"),
        _ => None,
    }
}

enum InferenceEngine {
    /// Non-blocking background thread for live 30 FPS RTSP streams.
    Async {
        mailbox: Arc<(Mutex<Option<InferenceJob>>, Condvar)>,
        latest: Arc<RwLock<Option<DetectionSnapshot>>>,
        stop_flag: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        max_detection_age: Duration,
    },
    /// Deterministic per-frame inference for offline batch video tagging.
    Sync {
        session: Session,
        input_size: u32,
        config: DetectorConfig,
        labels: LabelMap,
        tensor_buf: Vec<f32>,
    },
}

/// YOLO ONNX object detector implementing `FrameProcessor`.
///
/// Supports both asynchronous background inference (keeping live RTSP smooth at 30 FPS)
/// and synchronous per-frame inference (exact zero-lag bounding boxes for batch video files).
pub struct YoloDetectorProcessor {
    engine: InferenceEngine,
    font: Option<FontVec>,
    record_per_frame: bool,
    stats: SourceStats,
}

impl YoloDetectorProcessor {
    /// Initializes an ONNX Runtime session in either sync or async inference mode.
    pub fn new(
        config: &DetectorConfig,
        video_backend: VideoBackend,
        hud_font_path: Option<&Path>,
        record_per_frame: bool,
    ) -> Result<Self> {
        let labels = LabelMap::load(config.labels_path.as_deref())?;
        let session = build_ort_session(config, video_backend)?;
        let input_size = detect_model_input_size(&session, config.input_size);

        info!(
            model = %config.model_path.display(),
            input_size,
            conf_threshold = config.conf_threshold,
            iou_threshold = config.iou_threshold,
            sync = config.sync_inference,
            classes = ?config.class_filter,
            "Initialized YOLO ONNX object detector"
        );

        let engine = if config.sync_inference {
            let tensor_buf = vec![0.0_f32; 3 * (input_size as usize) * (input_size as usize)];
            InferenceEngine::Sync {
                session,
                input_size,
                config: config.clone(),
                labels,
                tensor_buf,
            }
        } else {
            let mailbox: Arc<(Mutex<Option<InferenceJob>>, Condvar)> =
                Arc::new((Mutex::new(None), Condvar::new()));
            let latest: Arc<RwLock<Option<DetectionSnapshot>>> = Arc::new(RwLock::new(None));
            let stop_flag = Arc::new(AtomicBool::new(false));

            let worker_mailbox = Arc::clone(&mailbox);
            let worker_latest = Arc::clone(&latest);
            let worker_stop = Arc::clone(&stop_flag);
            let worker_cfg = config.clone();

            let worker = thread::Builder::new()
                .name("yolo-inference".to_owned())
                .spawn(move || {
                    run_inference_worker(
                        session,
                        input_size,
                        worker_cfg,
                        labels,
                        worker_mailbox,
                        worker_latest,
                        worker_stop,
                    );
                })
                .context("failed to spawn YOLO inference worker thread")?;

            InferenceEngine::Async {
                mailbox,
                latest,
                stop_flag,
                worker: Some(worker),
                max_detection_age: config.max_detection_age,
            }
        };

        Ok(Self {
            engine,
            font: load_hud_font(hud_font_path),
            record_per_frame,
            stats: SourceStats::default(),
        })
    }

    fn draw_detections(&self, frame: &mut RgbaImage, detections: &[Detection], inference_ms: f64) {
        let w = frame.width();
        let h = frame.height();
        let scale_px = (h as f32 * 0.021).clamp(13.0, 22.0);

        for det in detections {
            let x1 = det.x1.clamp(0.0, (w.saturating_sub(1)) as f32) as i32;
            let y1 = det.y1.clamp(0.0, (h.saturating_sub(1)) as f32) as i32;
            let x2 = det.x2.clamp(0.0, (w.saturating_sub(1)) as f32) as i32;
            let y2 = det.y2.clamp(0.0, (h.saturating_sub(1)) as f32) as i32;

            let bw = (x2 - x1).max(2) as u32;
            let bh = (y2 - y1).max(2) as u32;
            let color = class_color(&det.label);

            // Draw a 2-pixel border with dark outer halo for visibility over glare/waves.
            if x1 > 0 && y1 > 0 && (x1 as u32 + bw + 1) < w && (y1 as u32 + bh + 1) < h {
                draw_hollow_rect_mut(
                    frame,
                    Rect::at(x1 - 1, y1 - 1).of_size(bw + 2, bh + 2),
                    Rgba([0, 0, 0, 210]),
                );
            }
            draw_hollow_rect_mut(frame, Rect::at(x1, y1).of_size(bw, bh), color);
            if bw > 4 && bh > 4 {
                draw_hollow_rect_mut(
                    frame,
                    Rect::at(x1 + 1, y1 + 1).of_size(bw - 2, bh - 2),
                    color,
                );
            }

            let tag = format!("{} {:2.0}%", det.label.to_uppercase(), det.confidence * 100.0);
            let char_w = if self.font.is_some() {
                scale_px * 0.62
            } else {
                12.0
            };
            let pill_w = ((tag.len() as f32 * char_w).ceil() as u32 + 12).min(w);
            let pill_h = (scale_px * 1.25).ceil() as u32 + 6;
            let pill_x = (x1 as u32).min(w.saturating_sub(pill_w));
            let pill_y = if (y1 as u32) >= pill_h {
                (y1 as u32) - pill_h
            } else {
                y1 as u32
            };

            blend_filled_rect(frame, pill_x, pill_y, pill_w, pill_h, Rgba([10, 16, 24, 195]));
            draw_hollow_rect_mut(
                frame,
                Rect::at(pill_x as i32, pill_y as i32).of_size(pill_w, pill_h),
                color,
            );

            let tx = (pill_x + 6) as i32;
            let ty = (pill_y + 3) as i32;
            if let Some(font) = &self.font {
                let scale = PxScale::from(scale_px);
                draw_text_mut(frame, Rgba([0, 0, 0, 220]), tx + 1, ty + 1, scale, font, &tag);
                draw_text_mut(frame, color, tx, ty, scale, font, &tag);
            } else {
                let pixel_scale = if h >= 720 { 2 } else { 1 };
                draw_bitmap_text(frame, tx + 1, ty + 1, &tag, Rgba([0, 0, 0, 220]), pixel_scale);
                draw_bitmap_text(frame, tx, ty, &tag, color, pixel_scale);
            }
        }

        if !detections.is_empty() {
            debug!(
                detections = detections.len(),
                inference_ms = format_args!("{inference_ms:.1}"),
                "Rendered YOLO detection overlays"
            );
        }
    }
}

impl FrameProcessor for YoloDetectorProcessor {
    fn name(&self) -> &'static str {
        "yolo_detector"
    }

    fn process(&mut self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) -> Result<()> {
        let (detections, inference_ms) = match &mut self.engine {
            InferenceEngine::Sync {
                session,
                input_size,
                config,
                labels,
                tensor_buf,
            } => {
                let (dets, ms) = run_single_inference(
                    session,
                    frame.as_raw(),
                    frame.width(),
                    frame.height(),
                    *input_size,
                    config,
                    labels,
                    tensor_buf,
                );
                (dets, Some(ms))
            }
            InferenceEngine::Async {
                mailbox,
                latest,
                max_detection_age,
                ..
            } => {
                submit_frame_if_idle(mailbox, frame);
                match latest_detections(latest, *max_detection_age) {
                    Some(snap) => (snap.detections, Some(snap.inference_ms)),
                    None => (Vec::new(), None),
                }
            }
        };

        self.stats
            .record_frame(ctx, &detections, inference_ms, self.record_per_frame);

        if !detections.is_empty() {
            self.draw_detections(frame, &detections, inference_ms.unwrap_or(0.0));
        }

        Ok(())
    }

    fn reset(&mut self) {
        if let InferenceEngine::Async {
            mailbox, latest, ..
        } = &self.engine
        {
            let (lock, _) = &**mailbox;
            if let Ok(mut slot) = lock.lock() {
                *slot = None;
            }
            let mut guard = match latest.write() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = None;
        }
        self.stats.clear();
    }

    fn finish_source(&mut self, source_name: &str, output_dir: Option<&Path>) -> Result<()> {
        let avg_inference_ms = if self.stats.inference_runs > 0 {
            self.stats.inference_ms_sum / self.stats.inference_runs as f64
        } else {
            0.0
        };

        let counts_summary = if self.stats.class_counts.is_empty() {
            "none".to_owned()
        } else {
            self.stats
                .class_counts
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ")
        };

        info!(
            source = source_name,
            frames = self.stats.frames_processed,
            detected_frames = self.stats.frames_with_detections,
            total_tags = self.stats.total_detections,
            avg_infer_ms = format_args!("{avg_inference_ms:.1}"),
            classes = %counts_summary,
            "Completed object tagging for video"
        );

        if let Some(dir) = output_dir {
            let stem = Path::new(source_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(source_name);
            let json_path = dir.join(format!("{stem}_detections.json"));
            let report = VideoDetectionReport {
                source: source_name.to_owned(),
                frames_processed: self.stats.frames_processed,
                frames_with_detections: self.stats.frames_with_detections,
                total_detections: self.stats.total_detections,
                avg_inference_ms,
                class_counts: self.stats.class_counts.clone(),
                frames: std::mem::take(&mut self.stats.records),
            };
            let json = serde_json::to_string_pretty(&report)
                .context("failed to serialize video detection report")?;
            fs::write(&json_path, json).with_context(|| {
                format!(
                    "failed to write detection report '{}'",
                    json_path.display()
                )
            })?;
            info!(report = %json_path.display(), "Saved per-frame detection JSON");
        }

        self.reset();
        Ok(())
    }
}

impl Drop for YoloDetectorProcessor {
    fn drop(&mut self) {
        if let InferenceEngine::Async {
            mailbox,
            stop_flag,
            worker,
            ..
        } = &mut self.engine
        {
            stop_flag.store(true, Ordering::SeqCst);
            let (_, cvar) = &**mailbox;
            cvar.notify_all();
            if let Some(handle) = worker.take() {
                let _ = handle.join();
            }
        }
    }
}

fn submit_frame_if_idle(
    mailbox: &Arc<(Mutex<Option<InferenceJob>>, Condvar)>,
    frame: &RgbaImage,
) {
    let (lock, cvar) = &**mailbox;
    let Ok(mut slot) = lock.try_lock() else {
        return;
    };
    if slot.is_none() {
        *slot = Some(InferenceJob {
            rgba: frame.as_raw().clone(),
            width: frame.width(),
            height: frame.height(),
        });
        cvar.notify_one();
    }
}

fn latest_detections(
    latest: &Arc<RwLock<Option<DetectionSnapshot>>>,
    max_detection_age: Duration,
) -> Option<DetectionSnapshot> {
    let guard = match latest.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .as_ref()
        .filter(|snap| snap.updated_at.elapsed() <= max_detection_age)
        .cloned()
}

fn build_ort_session(config: &DetectorConfig, video_backend: VideoBackend) -> Result<Session> {
    let env = ort::init()
        .with_name("mastcam-yolo")
        .build()
        .map_err(|e| anyhow!("failed to initialize ONNX Runtime environment: {e}"))?;

    let mut providers = Vec::new();
    #[cfg(feature = "openvino")]
    {
        if video_backend == VideoBackend::Vaapi {
            info!("Registering OpenVINO execution provider (device: GPU) for Intel iGPU");
            providers.push(ep::OpenVINO::default().with_device_type("GPU").build());
        } else {
            info!("Registering OpenVINO execution provider (device: CPU)");
            providers.push(ep::OpenVINO::default().with_device_type("CPU").build());
        }
    }
    #[cfg(not(feature = "openvino"))]
    {
        if video_backend == VideoBackend::Vaapi {
            info!(
                "YOLO running on ONNX Runtime CPU provider (rebuild with `--features openvino` for Intel iGPU inference)"
            );
        }
    }
    providers.push(ep::CPU::default().build());

    let session = Session::builder(&env)
        .map_err(|e| anyhow!("failed to create ONNX Runtime session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("failed to configure ORT graph optimization level: {e}"))?
        .with_intra_threads(config.intra_threads)
        .map_err(|e| anyhow!("failed to configure ORT intra-op threads: {e}"))?
        .with_execution_providers(providers)
        .map_err(|e| anyhow!("failed to register ORT execution providers: {e}"))?
        .commit_from_file(&config.model_path)
        .map_err(|e| {
            anyhow!(
                "failed to load ONNX model '{}': {e}",
                config.model_path.display()
            )
        })?;

    Ok(session)
}

fn detect_model_input_size(session: &Session, fallback: u32) -> u32 {
    if let Some(input) = session.inputs().first()
        && let Some(shape) = input.dtype().tensor_shape()
        && shape.len() == 4
        && shape[2] > 0
        && shape[2] == shape[3]
    {
        return shape[2] as u32;
    }
    fallback
}

#[allow(clippy::too_many_arguments)]
fn run_single_inference(
    session: &mut Session,
    rgba: &[u8],
    width: u32,
    height: u32,
    input_size: u32,
    config: &DetectorConfig,
    labels: &LabelMap,
    tensor_buf: &mut [f32],
) -> (Vec<Detection>, f64) {
    let t0 = Instant::now();
    let lb = letterbox_rgba_to_nchw(rgba, width, height, input_size, tensor_buf);

    let tensor = match TensorRef::from_array_view((
        [1usize, 3, input_size as usize, input_size as usize],
        &*tensor_buf,
    )) {
        Ok(t) => t,
        Err(err) => {
            warn!(error = %err, "Failed to wrap YOLO input tensor");
            return (Vec::new(), t0.elapsed().as_secs_f64() * 1_000.0);
        }
    };

    let outputs = match session.run(ort::inputs![tensor]) {
        Ok(o) => o,
        Err(err) => {
            warn!(error = %err, "YOLO ONNX inference failed");
            return (Vec::new(), t0.elapsed().as_secs_f64() * 1_000.0);
        }
    };

    let Some((_, first_output)) = outputs.iter().next() else {
        return (Vec::new(), t0.elapsed().as_secs_f64() * 1_000.0);
    };

    let (shape, data) = match first_output.try_extract_tensor::<f32>() {
        Ok(pair) => pair,
        Err(err) => {
            warn!(error = %err, "Failed to extract float32 output tensor from YOLO model");
            return (Vec::new(), t0.elapsed().as_secs_f64() * 1_000.0);
        }
    };

    let detections = decode_yolo_output(
        shape,
        data,
        lb,
        width,
        height,
        config.conf_threshold,
        config.iou_threshold,
        &config.class_filter,
        labels,
    );
    let inference_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    (detections, inference_ms)
}

fn run_inference_worker(
    mut session: Session,
    input_size: u32,
    config: DetectorConfig,
    labels: LabelMap,
    mailbox: Arc<(Mutex<Option<InferenceJob>>, Condvar)>,
    latest: Arc<RwLock<Option<DetectionSnapshot>>>,
    stop_flag: Arc<AtomicBool>,
) {
    let mut tensor_buf = vec![0.0_f32; 3 * (input_size as usize) * (input_size as usize)];

    loop {
        let job = {
            let (lock, cvar) = &*mailbox;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            while guard.is_none() && !stop_flag.load(Ordering::SeqCst) {
                guard = match cvar.wait(guard) {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
            if stop_flag.load(Ordering::SeqCst) {
                break;
            }
            guard.take()
        };

        let Some(job) = job else {
            continue;
        };

        let (detections, inference_ms) = run_single_inference(
            &mut session,
            &job.rgba,
            job.width,
            job.height,
            input_size,
            &config,
            &labels,
            &mut tensor_buf,
        );

        let mut guard = match latest.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(DetectionSnapshot {
            detections,
            updated_at: Instant::now(),
            inference_ms,
        });
    }

    debug!("YOLO inference worker thread stopped");
}

/// Resizes an RGBA frame with aspect-preserving letterboxing into a planar NCHW float32 tensor.
fn letterbox_rgba_to_nchw(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    input_size: u32,
    dst: &mut [f32],
) -> LetterboxParams {
    let dst_s = input_size as usize;
    let plane = dst_s * dst_s;
    let pad_val = 114.0_f32 / 255.0_f32;
    dst.fill(pad_val);

    let scale = (input_size as f32 / src_w as f32).min(input_size as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as u32).clamp(1, input_size);
    let new_h = ((src_h as f32 * scale).round() as u32).clamp(1, input_size);
    let pad_x = (input_size - new_w) as f32 * 0.5;
    let pad_y = (input_size - new_h) as f32 * 0.5;

    let ox = pad_x.floor() as usize;
    let oy = pad_y.floor() as usize;
    let inv_scale = 1.0 / scale;
    let inv_255 = 1.0_f32 / 255.0_f32;
    let max_sx = src_w.saturating_sub(1) as usize;
    let max_sy = src_h.saturating_sub(1) as usize;

    for dy in 0..(new_h as usize) {
        let sy = ((dy as f32 + 0.5) * inv_scale - 0.5)
            .clamp(0.0, max_sy as f32) as usize;
        let out_row = (oy + dy) * dst_s + ox;
        let src_row = sy * (src_w as usize);

        for dx in 0..(new_w as usize) {
            let sx = ((dx as f32 + 0.5) * inv_scale - 0.5)
                .clamp(0.0, max_sx as f32) as usize;
            let src_idx = (src_row + sx) * 4;
            let dst_idx = out_row + dx;

            dst[dst_idx] = rgba[src_idx] as f32 * inv_255;
            dst[plane + dst_idx] = rgba[src_idx + 1] as f32 * inv_255;
            dst[2 * plane + dst_idx] = rgba[src_idx + 2] as f32 * inv_255;
        }
    }

    LetterboxParams {
        scale,
        pad_x,
        pad_y,
        input_size,
    }
}

/// Decodes either standard YOLOv8/YOLO11 `[1, 4+C, N]` tensors or NMS-baked `[1, N, 6]` tensors.
#[allow(clippy::too_many_arguments)]
fn decode_yolo_output(
    shape: &[i64],
    data: &[f32],
    lb: LetterboxParams,
    orig_w: u32,
    orig_h: u32,
    conf_threshold: f32,
    iou_threshold: f32,
    class_filter: &[String],
    labels: &LabelMap,
) -> Vec<Detection> {
    if shape.len() != 3 || shape[0] != 1 {
        warn!(shape = ?shape, "Unsupported YOLO output tensor shape; expected [1, D1, D2]");
        return Vec::new();
    }

    let d1 = shape[1] as usize;
    let d2 = shape[2] as usize;
    let mut candidates = Vec::new();

    if d2 == 6 && d1 >= 1 {
        // End-to-end / NMS-baked layout: [1, N, 6] => [x1, y1, x2, y2, score, class_id]
        for i in 0..d1 {
            let base = i * 6;
            let score = data[base + 4];
            if score < conf_threshold || !score.is_finite() {
                continue;
            }
            let class_id = data[base + 5].max(0.0) as usize;
            let label = labels.resolve(class_id);
            if !is_class_allowed(class_id, &label, class_filter) {
                continue;
            }
            let (x1, y1, x2, y2) = unmap_box(
                data[base],
                data[base + 1],
                data[base + 2],
                data[base + 3],
                lb,
                orig_w,
                orig_h,
            );
            if x2 > x1 && y2 > y1 {
                candidates.push(Detection {
                    class_id,
                    label,
                    confidence: score,
                    x1,
                    y1,
                    x2,
                    y2,
                });
            }
        }
        return candidates;
    }

    if d1 > 4 && d2 > 0 {
        // Standard Ultralytics YOLOv8 / YOLO11 layout: [1, 4 + num_classes, num_anchors]
        let num_classes = d1 - 4;
        let num_anchors = d2;

        for anchor in 0..num_anchors {
            let mut best_class = 0usize;
            let mut best_score = 0.0_f32;
            for c in 0..num_classes {
                let score = data[(4 + c) * num_anchors + anchor];
                if score > best_score {
                    best_score = score;
                    best_class = c;
                }
            }

            if best_score < conf_threshold || !best_score.is_finite() {
                continue;
            }

            let label = labels.resolve(best_class);
            if !is_class_allowed(best_class, &label, class_filter) {
                continue;
            }

            let cx = data[anchor];
            let cy = data[num_anchors + anchor];
            let bw = data[2 * num_anchors + anchor];
            let bh = data[3 * num_anchors + anchor];

            let (x1, y1, x2, y2) = unmap_box(
                cx - bw * 0.5,
                cy - bh * 0.5,
                cx + bw * 0.5,
                cy + bh * 0.5,
                lb,
                orig_w,
                orig_h,
            );

            if x2 > x1 && y2 > y1 {
                candidates.push(Detection {
                    class_id: best_class,
                    label,
                    confidence: best_score,
                    x1,
                    y1,
                    x2,
                    y2,
                });
            }
        }

        return apply_nms(candidates, iou_threshold);
    }

    warn!(shape = ?shape, "Unrecognized YOLO output tensor layout");
    Vec::new()
}

fn unmap_box(
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    lb: LetterboxParams,
    orig_w: u32,
    orig_h: u32,
) -> (f32, f32, f32, f32) {
    let max_x = orig_w as f32;
    let max_y = orig_h as f32;
    // Handle normalized [0..1] box coordinates if a model exports them normalized.
    let mult = if x2 <= 1.5 && y2 <= 1.5 && x1 >= -0.5 && y1 >= -0.5 {
        lb.input_size as f32
    } else {
        1.0
    };

    let ox1 = ((x1 * mult - lb.pad_x) / lb.scale).clamp(0.0, max_x);
    let oy1 = ((y1 * mult - lb.pad_y) / lb.scale).clamp(0.0, max_y);
    let ox2 = ((x2 * mult - lb.pad_x) / lb.scale).clamp(0.0, max_x);
    let oy2 = ((y2 * mult - lb.pad_y) / lb.scale).clamp(0.0, max_y);
    (ox1, oy1, ox2, oy2)
}

fn is_class_allowed(class_id: usize, label: &str, filter: &[String]) -> bool {
    if filter.is_empty() {
        return true;
    }
    let id_str = class_id.to_string();
    let label_lc = label.to_ascii_lowercase();
    filter.iter().any(|entry| entry == &label_lc || entry == &id_str)
}

fn apply_nms(mut detections: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::with_capacity(detections.len().min(64));

    for det in detections {
        let suppressed = kept
            .iter()
            .any(|k| k.class_id == det.class_id && compute_iou(k, &det) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }

    kept
}

fn compute_iou(a: &Detection, b: &Detection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);

    let inter_w = (ix2 - ix1).max(0.0);
    let inter_h = (iy2 - iy1).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn class_color(label: &str) -> Rgba<u8> {
    match label.to_ascii_lowercase().as_str() {
        "person" | "swimmer" | "human" | "mob" => Rgba([255, 76, 64, 255]),
        "boat" | "ship" | "vessel" | "sailboat" | "yacht" | "kayak" => Rgba([0, 224, 255, 255]),
        _ => Rgba([255, 215, 48, 255]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_unmap_round_trips_16_by_9() {
        let mut dst = vec![0.0_f32; 3 * 640 * 640];
        let rgba = vec![128u8; 1280 * 720 * 4];
        let lb = letterbox_rgba_to_nchw(&rgba, 1280, 720, 640, &mut dst);

        assert!((lb.scale - 0.5).abs() < 1e-5);
        assert!((lb.pad_x - 0.0).abs() < 1e-5);
        assert!((lb.pad_y - 140.0).abs() < 1e-5);

        // Box covering the full 1280x720 image in letterboxed 640x640 coordinates:
        let (x1, y1, x2, y2) = unmap_box(0.0, 140.0, 640.0, 500.0, lb, 1280, 720);
        assert!((x1 - 0.0).abs() < 1e-3);
        assert!((y1 - 0.0).abs() < 1e-3);
        assert!((x2 - 1280.0).abs() < 1e-3);
        assert!((y2 - 720.0).abs() < 1e-3);
    }

    #[test]
    fn decodes_yolov8_layout_and_applies_class_filter_and_nms() {
        // Shape [1, 14, 3]: 4 box coords + 10 classes, 3 anchors
        let shape = [1_i64, 14, 3];
        let num_anchors = 3;
        let mut data = vec![0.0_f32; 14 * num_anchors];

        // Anchor 0: boat (class 8), high conf 0.90 at (320, 320, 100, 60)
        data[0] = 320.0;
        data[num_anchors] = 320.0;
        data[2 * num_anchors] = 100.0;
        data[3 * num_anchors] = 60.0;
        data[(4 + 8) * num_anchors] = 0.90;

        // Anchor 1: overlapping boat (class 8), lower conf 0.70 -> suppressed by NMS
        data[1] = 322.0;
        data[num_anchors + 1] = 321.0;
        data[2 * num_anchors + 1] = 98.0;
        data[3 * num_anchors + 1] = 58.0;
        data[(4 + 8) * num_anchors + 1] = 0.70;

        // Anchor 2: car (class 2), high conf 0.95 -> filtered out by marine class filter
        data[2] = 100.0;
        data[num_anchors + 2] = 200.0;
        data[2 * num_anchors + 2] = 50.0;
        data[3 * num_anchors + 2] = 50.0;
        data[(4 + 2) * num_anchors + 2] = 0.95;

        let lb = LetterboxParams {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            input_size: 640,
        };
        let filter = vec!["person".to_owned(), "boat".to_owned()];

        let dets = decode_yolo_output(
            &shape,
            &data,
            lb,
            640,
            640,
            0.35,
            0.45,
            &filter,
            &LabelMap::DefaultCocoMarine,
        );

        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].label, "boat");
        assert!((dets[0].confidence - 0.90).abs() < 1e-5);
    }

    #[test]
    fn decodes_end_to_end_nms_layout() {
        let shape = [1_i64, 2, 6];
        let data = vec![
            100.0, 120.0, 220.0, 280.0, 0.88, 0.0, // person
            10.0, 10.0, 50.0, 50.0, 0.15, 8.0, // below threshold
        ];
        let lb = LetterboxParams {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
            input_size: 640,
        };
        let filter = vec!["person".to_owned(), "boat".to_owned()];

        let dets = decode_yolo_output(
            &shape,
            &data,
            lb,
            640,
            640,
            0.35,
            0.45,
            &filter,
            &LabelMap::DefaultCocoMarine,
        );

        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].label, "person");
        assert_eq!(dets[0].class_id, 0);
    }
}
