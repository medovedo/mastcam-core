# mastcam-core

Modular Rust (Edition 2024) video processing and telemetry overlay service for a marine mast-top navigation camera system.

## Architecture

```text
[Raspberry Pi 4B + MediaMTX]
   rtsp://mastcam.local:8554/cam-hd (H.264)
               │
               ▼
        ┌───────────────────────────────────────────────┐
        │  mastcam-core (Ubuntu Laptop / Intel N150)    │
        │                                               │
        │  rtspsrc -> H.264 decode (CPU / VA-API)       │
        │          -> appsink (RGBA)                    │
        │          -> FrameProcessor Chain              │
        │               • HorizonOverlayProcessor       │
        │               • (future) ONNX / Thermal       │
        │          -> appsrc -> H.264 encode            │
        │          -> rtspclientsink                    │
        │                                               │
        │  UDP :5005 JSON IMU listener -> RwLock State  │
        └───────────────────────────────────────────────┘
               │
               ▼
[Local MediaMTX (RTSP :8554 -> WebRTC :8889)]
   rtsp://127.0.0.1:8554/cam-hd-processed
   http://<host-ip>:8889/cam-hd-processed  (tablets / chartplotters)
```

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `INPUT_RTSP_URL` | `rtsp://mastcam.local:8554/cam-hd` | Upstream H.264 RTSP stream URL |
| `INPUT_VIDEO_PATH` | *(unset)* | Local video file or directory of videos (`.avi`, `.mp4`, `.mkv`, etc.) to process instead of RTSP |
| `INPUT_VIDEO_LOOP` | `true` (RTSP) / `false` (files) | Loop playlist after reaching the last video |
| `INPUT_VIDEO_REALTIME` | `true` (RTSP) / `false` (files) | Pace file playback at native FPS (`false` processes as fast as possible) |
| `INPUT_VIDEO_LIMIT` | *(all)* | Optional maximum number of videos to process from a directory |
| `OUTPUT_RTSP_URL` | `rtsp://127.0.0.1:8554/cam-hd-processed` | Local MediaMTX RTSP publish URL |
| `OUTPUT_VIDEO_DIR` | *(unset)* | Write `<name>_tagged.mp4` + `<name>_detections.json` into this directory instead of publishing RTSP |
| `HORIZON_OVERLAY` | `true` | Render the artificial horizon and HUD overlay (`false` for detection boxes only) |
| `VIDEO_BACKEND` | `cpu` | `cpu` (`avdec_h264`/`x264enc`) or `vaapi` (`vah264dec`/`vah264enc`) |
| `TELEMETRY_UDP_ADDR` | `0.0.0.0:5005` | UDP socket receiving `{"roll_deg": f32, "pitch_deg": f32}` |
| `RTSP_LATENCY_MS` | `100` | `rtspsrc` jitterbuffer latency in milliseconds |
| `FRAME_TIMEOUT_MS` | `5000` | Stall detection timeout before triggering RTSP reconnect |
| `TARGET_BITRATE_KBPS` | `4000` | Target H.264 output bitrate in kbps |
| `METRICS_LOG_INTERVAL_SECS` | `5` | Structured FPS/latency log cadence |
| `HUD_FONT_PATH` | *(auto-detected)* | Optional path to a `.ttf` font for HUD text |
| `YOLO_MODEL_PATH` | *(disabled)* | Path to a YOLO11/YOLOv8 `.onnx` model to enable object detection |
| `YOLO_LABELS_PATH` | *(COCO marine)* | Optional line-separated class names file for custom maritime models |
| `YOLO_CLASSES` | `person,boat` | Comma-separated class names/IDs to display (or `all`) |
| `YOLO_CONF_THRESHOLD` | `0.35` | Minimum detection confidence (`0.05`–`0.95`) |
| `YOLO_IOU_THRESHOLD` | `0.45` | NMS IoU suppression threshold (`0.10`–`0.95`) |
| `YOLO_INTRA_THREADS` | `4` | ONNX Runtime CPU threads for inference |
| `YOLO_SYNC` | `true` (files) / `false` (RTSP) | Run YOLO synchronously per frame (`true`) or asynchronously in background (`false`) |
| `RUST_LOG` | `mastcam_core=info,warn` | `tracing-subscriber` log filter |

## Native Development on Ubuntu (24.04 LTS)

### 1. Install Required System Packages

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  pkg-config \
  libgstreamer1.0-dev \
  libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly \
  gstreamer1.0-libav \
  gstreamer1.0-rtsp \
  gstreamer1.0-vaapi \
  intel-media-va-driver-non-free \
  vainfo \
  fonts-dejavu-core
```

Ensure Rust >= 1.85 (Edition 2024) is installed via [rustup](https://rustup.rs/).

### 2. Run Locally (MediaMTX + `mastcam-core` + `imu_sim`)

**Terminal 1 — Start local MediaMTX:**

```bash
# Using Docker (easiest):
docker run --rm --network host -v "$PWD/mediamtx.yml:/mediamtx.yml:ro" bluenviron/mediamtx:latest

# Or using a locally installed mediamtx binary:
mediamtx ./mediamtx.yml
```

*(Optional — if the Raspberry Pi 4B camera is not connected, publish a local synthetic 720p30 H.264 test stream to MediaMTX):*

```bash
gst-launch-1.0 -v \
  videotestsrc is-live=true pattern=ball ! \
  video/x-raw,width=1280,height=720,framerate=30/1 ! \
  x264enc tune=zerolatency speed-preset=ultrafast key-int-max=30 ! \
  h264parse config-interval=-1 ! \
  rtspclientsink location=rtsp://127.0.0.1:8554/cam-hd protocols=tcp
```

**Terminal 2 — Run `mastcam-core`:**

```bash
# Pointing at the Raspberry Pi 4B (default):
VIDEO_BACKEND=cpu cargo run --release

# Or pointing at the local test stream above:
INPUT_RTSP_URL=rtsp://127.0.0.1:8554/cam-hd VIDEO_BACKEND=cpu cargo run --release
```

**Terminal 3 — Run the IMU simulator (`imu_sim`):**

```bash
cargo run --bin imu_sim
```

**View the processed stream:**

- WebRTC (browser / tablet / chartplotter): `http://127.0.0.1:8889/cam-hd-processed`
- RTSP (VLC / ffplay): `ffplay -rtsp_transport tcp rtsp://127.0.0.1:8554/cam-hd-processed`

## Deployment on Intel N150 Mini-PC (Docker Compose + VA-API)

### 1. Verify Host Intel iGPU Access

```bash
ls -l /dev/dri
# Expected: card0 and renderD128
```

### 2. Build and Launch Full Stack (MediaMTX + Auto-Export YOLO11n + `mastcam-core`)

```bash
# Production stack (Intel N150 with VA-API + automatic yolo11n.onnx export on first boot):
docker compose up -d --build

# On a laptop without Intel VA-API (CPU backend + optional IMU simulator):
VIDEO_BACKEND=cpu docker compose --profile sim up -d --build
```

On first startup, the `model-init` service automatically exports `yolo11n.onnx` into `./models/` and exits; subsequent starts skip the export immediately. To use a custom maritime-trained ONNX model, place it in `./models/` and set `YOLO_MODEL_PATH=/models/your-model.onnx` (and optionally `YOLO_LABELS_PATH=/models/labels.txt`).

### 3. Inspect Logs and Hardware Acceleration

```bash
# Follow structured FPS / latency / reconnect logs:
docker compose logs -f mastcam-core

# Verify Intel Quick Sync VA-API profiles inside the container:
docker compose exec mastcam-core vainfo
```

### 4. Stop and Remove

```bash
docker compose down
```

## Object Recognition (Boats, Ships, Humans)

`mastcam-core` includes an asynchronous YOLO ONNX detector (`src/detector.rs`, powered by `ort`) that runs inference on a background thread so the live navigation video stays smooth at 30 FPS.

1. Export a YOLO11n (or custom maritime-trained) model to ONNX:

```bash
pip install ultralytics
yolo export model=yolo11n.pt format=onnx imgsz=640 simplify=True
mkdir -p models && mv yolo11n.onnx models/
```

2. Run `mastcam-core` with `YOLO_MODEL_PATH` set:

```bash
# Detect humans and boats (default marine filter):
YOLO_MODEL_PATH=./models/yolo11n.onnx VIDEO_BACKEND=cpu cargo run --release

# Or show all classes / use a custom maritime model (ships, sailboats, buoys):
YOLO_MODEL_PATH=./models/maritime.onnx \
YOLO_LABELS_PATH=./models/maritime_labels.txt \
YOLO_CLASSES=all \
VIDEO_BACKEND=cpu cargo run --release
```

For Intel N150 OpenVINO iGPU acceleration, compile with `--features openvino`.

### Batch Tagging Local Videos (e.g. `VIS_Onshore/Videos`)

Point `INPUT_VIDEO_PATH` at a single video file or directory (automatically loads `./models/yolo11n.onnx` if `YOLO_MODEL_PATH` is unset):

```bash
# Offline batch mode: write tagged MP4 videos + per-frame detection JSON reports
INPUT_VIDEO_PATH=./VIS_Onshore/Videos \
OUTPUT_VIDEO_DIR=./tagged_videos \
VIDEO_BACKEND=cpu \
cargo run --release

# Live playlist mode: stream all videos through YOLO + HUD to MediaMTX (WebRTC/RTSP)
INPUT_VIDEO_PATH=./VIS_Onshore/Videos \
VIDEO_BACKEND=cpu \
cargo run --release
```

## Extending the Processing Pipeline

Implement the `FrameProcessor` trait in `src/processor.rs` and append your stage to `ProcessorChain` in `src/main.rs`—no changes to the GStreamer pipeline or telemetry plumbing are required:

```rust
let mut chain = ProcessorChain::new();
chain.add(HorizonOverlayProcessor::new(config.hud_font_path.as_deref()));
// chain.add(OnnxObjectDetector::new(...)?);
// chain.add(ThermalFusionProcessor::new(...)?);
```
