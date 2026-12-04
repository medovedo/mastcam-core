use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ab_glyph::{FontVec, PxScale};
use anyhow::Result;
use chrono::Utc;
use image::{Rgba, RgbaImage};
use imageproc::drawing::{draw_hollow_rect_mut, draw_line_segment_mut, draw_text_mut};
use imageproc::rect::Rect;
use tracing::{info, warn};

use crate::config::VideoBackend;
use crate::telemetry::TelemetryState;

/// Default vertical field of view used to map pitch degrees to vertical pixel shifts.
const DEFAULT_VERTICAL_FOV_DEG: f32 = 60.0;
/// Maximum age before IMU telemetry is flagged as stale on the HUD.
const TELEMETRY_STALE_AFTER: Duration = Duration::from_secs(3);

/// Standard Ubuntu font locations searched when `HUD_FONT_PATH` is not configured.
const SYSTEM_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-B.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
];

/// Rolling pipeline statistics passed into every frame processor invocation.
#[derive(Debug, Clone, Copy)]
pub struct PipelineStats {
    pub fps: f64,
    pub last_latency_ms: f64,
    pub avg_latency_ms: f64,
    pub backend: VideoBackend,
}

/// Per-frame metadata provided to `FrameProcessor` implementations.
#[derive(Debug, Clone, Copy)]
pub struct FrameContext<'a> {
    pub width: u32,
    pub height: u32,
    /// Presentation timestamp in nanoseconds (for future temporal tracking / sensor fusion).
    pub pts_ns: Option<u64>,
    /// Monotonic frame counter for the current stream or video file.
    pub frame_index: u64,
    /// Optional human-readable source name (e.g. current local video filename).
    pub source_name: Option<&'a str>,
    pub telemetry: TelemetryState,
    pub stats: PipelineStats,
}

/// Extensible interface for modular frame processing stages.
///
/// Future stages (such as ONNX/OpenVINO object detection via `ort` or thermal image fusion)
/// implement this trait and can be composed inside `ProcessorChain` without modifying
/// the GStreamer pipeline.
pub trait FrameProcessor: Send {
    /// Human-readable processor name for logging and diagnostics.
    fn name(&self) -> &'static str;

    /// Processes an RGBA video frame in place.
    fn process(&mut self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) -> Result<()>;

    /// Resets transient per-source state (e.g. cached bounding boxes) before starting a new video.
    fn reset(&mut self) {}

    /// Called when an input video file finishes; processors may log summaries or write metadata.
    fn finish_source(&mut self, _source_name: &str, _output_dir: Option<&Path>) -> Result<()> {
        Ok(())
    }
}

/// Executes an ordered sequence of `FrameProcessor` stages on each incoming frame.
pub struct ProcessorChain {
    processors: Vec<Box<dyn FrameProcessor>>,
}

impl ProcessorChain {
    /// Creates an empty processor chain.
    pub fn new() -> Self {
        Self {
            processors: Vec::new(),
        }
    }

    /// Appends a frame processor stage to the end of the chain.
    pub fn add<P: FrameProcessor + 'static>(&mut self, processor: P) -> &mut Self {
        info!(processor = processor.name(), "Registered frame processor");
        self.processors.push(Box::new(processor));
        self
    }
}

impl Default for ProcessorChain {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameProcessor for ProcessorChain {
    fn name(&self) -> &'static str {
        "processor_chain"
    }

    fn process(&mut self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) -> Result<()> {
        for processor in &mut self.processors {
            processor.process(frame, ctx)?;
        }
        Ok(())
    }

    fn reset(&mut self) {
        for processor in &mut self.processors {
            processor.reset();
        }
    }

    fn finish_source(&mut self, source_name: &str, output_dir: Option<&Path>) -> Result<()> {
        for processor in &mut self.processors {
            processor.finish_source(source_name, output_dir)?;
        }
        Ok(())
    }
}

/// Phase 1 navigation overlay renderer.
///
/// Renders:
/// - A roll-tilted, pitch-shifted marine artificial horizon with pitch ladder and bow boresight.
/// - A high-contrast UTC timestamp, FPS/latency, backend, and attitude HUD in the top-left corner.
pub struct HorizonOverlayProcessor {
    font: Option<FontVec>,
    vertical_fov_deg: f32,
}

impl HorizonOverlayProcessor {
    /// Constructs the horizon overlay processor, loading a TrueType HUD font if available.
    pub fn new(custom_font_path: Option<&Path>) -> Self {
        let font = load_hud_font(custom_font_path);
        if font.is_none() {
            warn!(
                "No TrueType HUD font found; falling back to built-in crisp bitmap renderer. \
                 Install 'fonts-dejavu-core' or set HUD_FONT_PATH for TrueType text."
            );
        }

        Self {
            font,
            vertical_fov_deg: DEFAULT_VERTICAL_FOV_DEG,
        }
    }

    fn draw_artificial_horizon(&self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) {
        let w = ctx.width as f32;
        let h = ctx.height as f32;
        let cx = w * 0.5;
        let cy = h * 0.5;

        let roll_deg = ctx.telemetry.roll_deg.clamp(-85.0, 85.0);
        let pitch_deg = ctx.telemetry.pitch_deg.clamp(-45.0, 45.0);

        // Positive pitch (bow up) shifts the true horizon downward in the camera view.
        // Positive roll (starboard down) tilts the true horizon counter-clockwise.
        let px_per_deg = h / self.vertical_fov_deg;
        let roll_rad = -roll_deg.to_radians();
        let cos_r = roll_rad.cos();
        let sin_r = roll_rad.sin();

        // Unit vectors in horizon-aligned coordinates:
        // along_x points right along the horizon; down_y points perpendicular downward.
        let along_x = (cos_r, sin_r);
        let down_y = (-sin_r, cos_r);

        let pitch_offset_px = pitch_deg * px_per_deg;
        let horizon_cx = cx + down_y.0 * pitch_offset_px;
        let horizon_cy = cy + down_y.1 * pitch_offset_px;

        let stale = ctx.telemetry.is_stale(TELEMETRY_STALE_AFTER);
        let horizon_color = if stale {
            Rgba([255, 196, 64, 255]) // Amber when IMU is missing or stale
        } else {
            Rgba([48, 255, 180, 255]) // High-visibility marine cyan-green
        };
        let shadow_color = Rgba([0, 0, 0, 220]);

        // Main horizon line split around a center gap so the boresight stays uncluttered.
        let half_span = w * 0.34;
        let center_gap = (w * 0.03).max(18.0);
        for side in [-1.0_f32, 1.0_f32] {
            let p0 = (
                horizon_cx + along_x.0 * (side * center_gap),
                horizon_cy + along_x.1 * (side * center_gap),
            );
            let p1 = (
                horizon_cx + along_x.0 * (side * half_span),
                horizon_cy + along_x.1 * (side * half_span),
            );
            draw_thick_line(frame, p0, p1, 3, shadow_color);
            draw_thick_line(frame, p0, p1, 2, horizon_color);
        }

        // Pitch ladder ticks at +/- 5, 10, 15 degrees.
        for deg in [-15_i32, -10, -5, 5, 10, 15] {
            let tick_offset = (pitch_deg - deg as f32) * px_per_deg;
            let tick_cx = cx + down_y.0 * tick_offset;
            let tick_cy = cy + down_y.1 * tick_offset;

            let tick_half = if deg % 10 == 0 {
                w * 0.085
            } else {
                w * 0.05
            };
            let p0 = (
                tick_cx - along_x.0 * tick_half,
                tick_cy - along_x.1 * tick_half,
            );
            let p1 = (
                tick_cx + along_x.0 * tick_half,
                tick_cy + along_x.1 * tick_half,
            );

            // Skip ticks completely outside the visible vertical margin.
            if (p0.1 < 0.0 && p1.1 < 0.0) || (p0.1 >= h && p1.1 >= h) {
                continue;
            }

            draw_thick_line(frame, p0, p1, 2, shadow_color);
            draw_line_segment_mut(frame, p0, p1, horizon_color);
        }

        // Fixed vessel boresight reticle at image center.
        let reticle_color = Rgba([255, 220, 48, 255]);
        let wing_inner = (w * 0.015).max(10.0);
        let wing_outer = (w * 0.045).max(28.0);
        let drop_len = (h * 0.015).max(8.0);

        // Left wing + downward tip
        draw_thick_line(
            frame,
            (cx - wing_outer, cy),
            (cx - wing_inner, cy),
            3,
            shadow_color,
        );
        draw_thick_line(
            frame,
            (cx - wing_inner, cy),
            (cx - wing_inner, cy + drop_len),
            3,
            shadow_color,
        );
        draw_thick_line(
            frame,
            (cx - wing_outer, cy),
            (cx - wing_inner, cy),
            2,
            reticle_color,
        );
        draw_thick_line(
            frame,
            (cx - wing_inner, cy),
            (cx - wing_inner, cy + drop_len),
            2,
            reticle_color,
        );

        // Right wing + downward tip
        draw_thick_line(
            frame,
            (cx + wing_inner, cy),
            (cx + wing_outer, cy),
            3,
            shadow_color,
        );
        draw_thick_line(
            frame,
            (cx + wing_inner, cy),
            (cx + wing_inner, cy + drop_len),
            3,
            shadow_color,
        );
        draw_thick_line(
            frame,
            (cx + wing_inner, cy),
            (cx + wing_outer, cy),
            2,
            reticle_color,
        );
        draw_thick_line(
            frame,
            (cx + wing_inner, cy),
            (cx + wing_inner, cy + drop_len),
            2,
            reticle_color,
        );

        // Center reference pip
        draw_filled_circle_small(frame, cx as i32, cy as i32, 3, shadow_color);
        draw_filled_circle_small(frame, cx as i32, cy as i32, 2, reticle_color);
    }

    fn draw_hud(&self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) {
        let now_utc = Utc::now().format("%Y-%m-%d %H:%M:%S%.3f UTC");
        let imu_status = if !ctx.telemetry.has_signal() {
            "NO IMU"
        } else if ctx.telemetry.is_stale(TELEMETRY_STALE_AFTER) {
            "STALE"
        } else {
            "OK"
        };

        let displayed_latency_ms = if ctx.stats.avg_latency_ms > 0.0 {
            ctx.stats.avg_latency_ms
        } else {
            ctx.stats.last_latency_ms
        };
        let line1 = format!("UTC  {now_utc}");
        let line2 = format!(
            "FPS  {:5.1} | LAT {:5.2} ms | {}",
            ctx.stats.fps,
            displayed_latency_ms,
            ctx.stats.backend.as_str()
        );
        let line3 = format!(
            "ROLL {:+6.1} deg | PITCH {:+5.1} deg [{imu_status}]",
            ctx.telemetry.roll_deg, ctx.telemetry.pitch_deg
        );

        let mut lines = vec![line1, line2, line3];
        if let Some(src) = ctx.source_name {
            lines.push(format!("SRC  {src} | FRAME {}", ctx.frame_index));
        }

        // Scale HUD dimensions cleanly for 720p, 1080p, or smaller test frames.
        let scale_px = (ctx.height as f32 * 0.026).clamp(14.0, 26.0);
        let pad_x = 12_u32;
        let pad_y = 10_u32;
        let line_step = (scale_px * 1.32).round() as u32;
        let max_chars = lines.iter().map(|l| l.len()).max().unwrap_or(20) as f32;

        let box_x = 16_u32;
        let box_y = 16_u32;
        let estimated_char_w = if self.font.is_some() {
            scale_px * 0.62
        } else {
            12.0
        };
        let box_w = ((max_chars * estimated_char_w).ceil() as u32 + pad_x * 2)
            .min(ctx.width.saturating_sub(box_x * 2));
        let box_h = (line_step * lines.len() as u32 + pad_y * 2)
            .min(ctx.height.saturating_sub(box_y * 2));

        if box_w < 16 || box_h < 16 {
            return;
        }

        // Semi-transparent dark HUD panel for legibility in bright marine glare.
        blend_filled_rect(frame, box_x, box_y, box_w, box_h, Rgba([10, 18, 28, 175]));
        draw_hollow_rect_mut(
            frame,
            Rect::at(box_x as i32, box_y as i32).of_size(box_w, box_h),
            Rgba([80, 210, 180, 220]),
        );

        let text_color = Rgba([240, 250, 255, 255]);
        let warn_color = Rgba([255, 200, 72, 255]);
        let shadow_color = Rgba([0, 0, 0, 230]);

        for (idx, line) in lines.iter().enumerate() {
            let x = (box_x + pad_x) as i32;
            let y = (box_y + pad_y + idx as u32 * line_step) as i32;
            let color = if idx == 2 && imu_status != "OK" {
                warn_color
            } else {
                text_color
            };

            if let Some(font) = &self.font {
                let scale = PxScale::from(scale_px);
                draw_text_mut(frame, shadow_color, x + 1, y + 1, scale, font, line);
                draw_text_mut(frame, color, x, y, scale, font, line);
            } else {
                let pixel_scale = if ctx.height >= 720 { 2 } else { 1 };
                draw_bitmap_text(frame, x + 1, y + 1, line, shadow_color, pixel_scale);
                draw_bitmap_text(frame, x, y, line, color, pixel_scale);
            }
        }
    }
}

impl FrameProcessor for HorizonOverlayProcessor {
    fn name(&self) -> &'static str {
        "horizon_overlay"
    }

    fn process(&mut self, frame: &mut RgbaImage, ctx: &FrameContext<'_>) -> Result<()> {
        self.draw_artificial_horizon(frame, ctx);
        self.draw_hud(frame, ctx);
        Ok(())
    }
}

pub(crate) fn load_hud_font(custom_path: Option<&Path>) -> Option<FontVec> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(path) = custom_path {
        candidates.push(path.to_path_buf());
    }
    candidates.extend(SYSTEM_FONT_CANDIDATES.iter().map(PathBuf::from));

    for path in candidates {
        if let Ok(bytes) = fs::read(&path) {
            match FontVec::try_from_vec(bytes) {
                Ok(font) => {
                    info!(font_path = %path.display(), "Loaded TrueType HUD font");
                    return Some(font);
                }
                Err(err) => {
                    warn!(font_path = %path.display(), error = %err, "Failed to parse font file");
                }
            }
        }
    }
    None
}

fn draw_thick_line(
    frame: &mut RgbaImage,
    p0: (f32, f32),
    p1: (f32, f32),
    thickness: i32,
    color: Rgba<u8>,
) {
    let half = thickness / 2;
    for dy in -half..=half {
        for dx in -half..=half {
            draw_line_segment_mut(
                frame,
                (p0.0 + dx as f32, p0.1 + dy as f32),
                (p1.0 + dx as f32, p1.1 + dy as f32),
                color,
            );
        }
    }
}

fn draw_filled_circle_small(
    frame: &mut RgbaImage,
    cx: i32,
    cy: i32,
    radius: i32,
    color: Rgba<u8>,
) {
    let w = frame.width() as i32;
    let h = frame.height() as i32;
    let r2 = radius * radius;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx * dx + dy * dy <= r2 {
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0 && x < w && y >= 0 && y < h {
                    frame.put_pixel(x as u32, y as u32, color);
                }
            }
        }
    }
}

pub(crate) fn blend_filled_rect(
    frame: &mut RgbaImage,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    overlay: Rgba<u8>,
) {
    let x1 = (x0 + width).min(frame.width());
    let y1 = (y0 + height).min(frame.height());
    let alpha = overlay[3] as u32;
    let inv_alpha = 255 - alpha;

    for y in y0..y1 {
        for x in x0..x1 {
            let dst = frame.get_pixel_mut(x, y);
            dst[0] = ((dst[0] as u32 * inv_alpha + overlay[0] as u32 * alpha) / 255) as u8;
            dst[1] = ((dst[1] as u32 * inv_alpha + overlay[1] as u32 * alpha) / 255) as u8;
            dst[2] = ((dst[2] as u32 * inv_alpha + overlay[2] as u32 * alpha) / 255) as u8;
            dst[3] = 255;
        }
    }
}

/// Minimal 5x7 ASCII bitmap font fallback so the HUD remains legible even without TTF fonts installed.
pub(crate) fn draw_bitmap_text(
    frame: &mut RgbaImage,
    x: i32,
    y: i32,
    text: &str,
    color: Rgba<u8>,
    scale: i32,
) {
    let w = frame.width() as i32;
    let h = frame.height() as i32;
    let advance = 6 * scale;

    for (idx, ch) in text.chars().enumerate() {
        let glyph = bitmap_glyph(ch.to_ascii_uppercase());
        let gx = x + idx as i32 * advance;
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + col * scale + sx;
                            let py = y + row as i32 * scale + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                frame.put_pixel(px as u32, py as u32, color);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn bitmap_glyph(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn renders_horizon_and_hud_onto_rgba_frame() {
        let mut frame = RgbaImage::from_pixel(640, 360, Rgba([20, 40, 70, 255]));
        let mut chain = ProcessorChain::new();
        chain.add(HorizonOverlayProcessor::new(None));

        let ctx = FrameContext {
            width: 640,
            height: 360,
            pts_ns: Some(33_333_333),
            frame_index: 1,
            source_name: None,
            telemetry: TelemetryState {
                roll_deg: 12.5,
                pitch_deg: -4.0,
                last_updated: Some(Instant::now()),
                packets_received: 10,
            },
            stats: PipelineStats {
                fps: 30.0,
                last_latency_ms: 2.5,
                avg_latency_ms: 2.3,
                backend: VideoBackend::Cpu,
            },
        };

        chain.process(&mut frame, &ctx).unwrap();

        // Confirm the frame was modified by the overlay and HUD rendering.
        let modified_pixels = frame
            .pixels()
            .filter(|p| **p != Rgba([20, 40, 70, 255]))
            .count();
        assert!(
            modified_pixels > 500,
            "expected overlay to modify frame pixels"
        );
    }
}
