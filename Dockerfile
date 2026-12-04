# syntax=docker/dockerfile:1

# ------------------------------------------------------------------------------
# Stage 1: Rust 2024 builder on Ubuntu 24.04 (matches runtime glibc & GStreamer 1.24)
# ------------------------------------------------------------------------------
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install latest stable Rust toolchain (Edition 2024 requires Rust >= 1.85).
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /usr/src/mastcam-core

# Pre-build dependencies for better Docker layer caching.
COPY Cargo.toml ./
RUN mkdir -p src/bin \
    && echo 'fn main() {}' > src/main.rs \
    && echo 'fn main() {}' > src/bin/imu_sim.rs \
    && cargo build --release --bins \
    && rm -rf src

# Build the release binaries (mastcam-core + imu_sim).
COPY src ./src
RUN touch src/main.rs src/bin/imu_sim.rs && cargo build --release --bins

# ------------------------------------------------------------------------------
# Stage 2: Minimal Ubuntu 24.04 runtime with GStreamer & Intel VA-API drivers
# ------------------------------------------------------------------------------
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    LIBVA_DRIVER_NAME=iHD \
    GST_VAAPI_ALL_DRIVERS=1 \
    RUST_LOG=mastcam_core=info,warn

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    fonts-dejavu-core \
    gstreamer1.0-libav \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-rtsp \
    gstreamer1.0-tools \
    gstreamer1.0-vaapi \
    intel-media-va-driver-non-free \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    libnss-mdns \
    vainfo \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/src/mastcam-core/target/release/mastcam-core /usr/local/bin/mastcam-core
COPY --from=builder /usr/src/mastcam-core/target/release/imu_sim /usr/local/bin/imu_sim

ENTRYPOINT ["/usr/local/bin/mastcam-core"]
