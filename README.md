<div align="center">

<img src="camera_calib_gui/assets/icon.svg" width="96" alt="Camera Calibration Studio Icon" />

# Camera Calibration Studio

**Hardware-agnostic ROS 2 Jazzy & V4L2 desktop studio for camera discovery, closed-loop auto-tuning, strict parameter verification, intrinsic calibration, and real-time rectification testing.**

[![CI](https://github.com/arash-akhlaghi/camera-calibration-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/arash-akhlaghi/camera-calibration-studio/actions/workflows/ci.yml)
![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04%20LTS-E95420?logo=ubuntu&logoColor=white)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)

</div>

---

## Overview

**Camera Calibration Studio** turns multi-terminal ROS 2 camera setup and calibration into a guided, zero-terminal, 4-step desktop application built with **PySide6 / PyQt5**, **`rclpy`**, and **OpenCV**.

Works with **any connected camera** without hardcoding models, serials, node names, or topic names:
- **Intel RealSense RGB-D** (`realsense2_camera`, USB 3.x speed detection, optional aligned depth/sync & IMU)
- **Generic USB / UVC webcams** (`usb_cam`, `v4l2_camera`, **plus zero-ROS Direct OpenCV/V4L2 fallback**)
- **Existing active ROS 2 camera nodes** (auto-matches `Image` / `CompressedImage` / `CameraInfo` and QoS reliability)

---

## Key Features

### 1. Zero-Terminal One-Click Experience
- Packaged as a standard **`.deb`** installer (`camera-calibration-studio_1.0.0_all.deb`) with App Launcher icon and CLI command (`camera-calibration-studio`).
- Auto-detects and silently sources `/opt/ros/jazzy/setup.bash` (or any installed `/opt/ros/*/setup.bash`).
- Includes an in-app **`pkexec` Dependency Bootstrapper** separating core packages from optional per-camera ROS 2 drivers (falls back to Direct OpenCV/V4L2 mode if ROS 2 is absent).
- Rotating startup logs in `~/.cache/camera_calib_gui/app.log` with readable GUI error dialogs.

### 2. Guided 4-Step Studio Interface
- Visual **Stepper Header** (`1. Connect → 2. Tune → 3. Calibrate → 4. Test`) with live camera health pill and **Dark / Light Studio** theme toggle.
- **Essential vs. All Parameters** progressive disclosure, plain-English hover tooltips, per-parameter quick reset, **Lighting & Image Health Badge**, and a collapsible **Technical Details / Logs** drawer.
- Keyboard shortcuts: `Space` (pause/resume capture), `G` (toggle grid), `Enter` (primary action).

### 3. 3-Phase Closed-Loop Auto-Tuner
- **Strict one-change-at-a-time discipline** (configurable 6–16 iterations, default 10):
  1. **Phase 1 — Exposure & Gain**: stabilizes brightness (`~105–145`), maximizes well-lit midtones, reduces clipping, keeps gain low.
  2. **Phase 2 — Focus & Sharpness**: coarse-to-fine focus sweep if hardware exposes manual focus (cleanly skipped on fixed-focus cameras), conservative sharpness sweep guarded against ringing halos and noise.
  3. **Phase 3 — Contrast, Gamma & White Balance**: improves midtone separation and reduces CIE Lab color cast without clipping.
- **Per-step driver readback verification**: detects and skips ignored/read-only controls without wasting budget, and **immediately rolls back** any degrading change.
- **Anti-gaming perceptual guards**: Immerkaer flat-patch noise estimator, edge-collar halo/ringing detector, highlight/shadow clipping guards, and color-cast measurement.
- **Pluggable Decision Judges**:
  - **Fast Offline (Default)**: 100% deterministic `RuleBasedJudge`.
  - **AI Vision Assist (Optional VLM)**: plug in local **Ollama** (`http://localhost:11434/v1/chat/completions`) or any OpenAI-compatible/Gemini vision API, with strict JSON validation and automatic fallback to the offline judge.
- Also includes a separate quantitative scoring engine (`image_quality.py`) with 3 profiles (`Max Detail & Distance`, `SLAM / Feature Tracking`, `Calibration Board`).

### 4. Strict Pre-Calibration Verification Gate
- Applies pending edits in hardware dependency order (e.g., disables auto-exposure before manual exposure/gain; keeps `disparity_filter.enable` ↔ `disparity_to_depth.enable` synchronized per [ros_2_jazzy.md](ros_2_jazzy.md)).
- Reads back every modified parameter from the live node/hardware and verifies stream stability before locking resolution for calibration.
- Shows a calm green summary on pass or promotes **only** `CLAMPED` / `MISMATCH` / `ERROR` items with plain-language explanations.

### 5. Actively Coached Intrinsic Calibration
- Supports **Checkerboard**, **ChArUco** (OpenCV 4.6 and ≥4.8 APIs), and **Asymmetric Circles Grid** (`plumb_bob` / `rational_polynomial`).
- Live **Coaching Banner**, translucent **Coverage Footprint Overlay**, tactile capture flash & toast pills, optional chime sound, Laplacian blur gating, and ROS `camera_calibration` L1 diversity filter (`d > 0.2`).
- Exact **`X`, `Y`, `Size`, `Skew`** coverage progress bars, manual `Run Calibration` trigger, post-calibration **Quality Summary Card + per-sample error chart**, and one-click **Remove Worst Outliers & Recalibrate**.

### 6. Camera-Named Bundles & Split-Slider Test Mode
Saves cleanly under `./calibrations/<camera_id>/` (or `~/camera_calibrations/<camera_id>/` when installed system-wide):
- `<camera_id>_calibration.yaml` — Standard ROS 2 `camera_info_manager` format
- `<camera_id>_params.yaml` — Pure `ros2 param dump` / `--params-file` compatible YAML
- `<camera_id>_v4l2.yaml` — Companion V4L2 hardware controls snapshot (when applicable)
- `<camera_id>_metadata.json` — Timestamp, RMS error, target geometry, device info, and verification audit

Step 4 relaunches the camera with **both** the saved calibration YAML (`camera_info_url` where supported) and parameter preset, verifies live `camera_info` readback, and displays an interactive **Before (Raw) | After (Rectified)** Split-Slider with straight-line grid lines and live board RMS check.

---

## Screenshots

| 1. Discover & Connect | 2. Auto-Tune (Before / After Split-Slider) |
| :---: | :---: |
| ![Step 1 Connect](docs/images/step1_connect.png) | ![Step 2 Auto-Tune](docs/images/step2_auto_tune.png) |

| 3. Coached Calibration & Error Chart | 4. Rectified Output Verification |
| :---: | :---: |
| ![Step 3 Calibrate](docs/images/step3_calibrate.png) | ![Step 4 Test](docs/images/step4_test.png) |

<p align="center">
  <img src="docs/images/verify_dialog.png" width="760" alt="Pre-Calibration Verification Gate" />
</p>

---

## Installation

### Option A — Install the `.deb` Package (Recommended)

Download `camera-calibration-studio_1.0.0_all.deb` (from Releases or build it below with `./build_deb.sh`), then run:

```bash
sudo apt install ./camera-calibration-studio_1.0.0_all.deb
```

Launch from the **Ubuntu App Launcher** (*Camera Calibration Studio*) or from a terminal:

```bash
camera-calibration-studio
```

To enable full ROS 2 Jazzy camera driver support (if not already installed):

```bash
sudo apt install \
  ros-jazzy-usb-cam ros-jazzy-v4l2-camera \
  ros-jazzy-realsense2-camera ros-jazzy-camera-info-manager \
  ros-jazzy-cv-bridge ros-jazzy-image-transport-plugins
```

*(You can also install missing drivers graphically from inside the app via **Drivers & Setup**.)*

### Option B — Run Directly from Source

```bash
git clone https://github.com/arash-akhlaghi/camera-calibration-studio.git
cd camera-calibration-studio
chmod +x run.sh
./run.sh
```

To register the local Desktop & App Launcher icons for the source checkout:

```bash
python3 install_desktop.py
```

---

## Build the `.deb` Package

```bash
chmod +x build_deb.sh
./build_deb.sh
# Output: dist/camera-calibration-studio_1.0.0_all.deb
```

---

## Repository Structure

```text
camera-calibration-studio/
├── camera_calib_gui/
│   ├── assets/icon.svg          # Scalable Freedesktop app icon
│   ├── launcher.py              # Zero-terminal bootstrapper & crash handler
│   ├── dependencies.py          # ROS 2 auto-detection & safe pkexec apt checker
│   ├── discovery.py             # RealSense, V4L2/UVC (metadata filter), USB speed, ROS 2 graph
│   ├── param_rules.py           # Grouping, dependency ordering, disparity coupling, readback match
│   ├── param_mapper.py          # Hardware-agnostic logical parameter mapper
│   ├── v4l2_controls.py         # Direct v4l2-ctl introspection & batch get/set
│   ├── opencv_v4l2_backend.py   # Zero-ROS Direct OpenCV/V4L2 fallback
│   ├── camera_backend.py        # ROS 2 Jazzy node lifecycle, QoS matching, param RPC
│   ├── image_metrics.py         # agent-cam-mcp parity measure(), anti-artifact guards & deltas
│   ├── image_quality.py         # Multi-profile entropy/edge/FAST/noise/halo scoring engine
│   ├── auto_tuner.py            # 3-phase one-change-at-a-time Auto-Tuner + RuleBased/VLM judges
│   ├── auto_optimizer.py        # Multi-stage coordinate-search optimizer
│   ├── calibrator.py            # Checkerboard/ChArUco/ACircles, X/Y/Size/Skew math, Rectifier
│   ├── storage.py               # ROS camera_info YAML, param dump YAML & metadata JSON I/O
│   ├── workers.py               # Background QThread workers
│   └── ui/                      # StepperHeader, dark/light themes, icons, canvas, 4 steps & dialogs
├── tests/                       # 36 unit & offscreen Qt smoke tests
├── docs/images/                 # README screenshots
├── build_deb.sh                 # Reproducible Debian (.deb) package builder
├── install_desktop.py           # Local .desktop shortcut installer
├── run.sh                       # Auto-sourcing source-tree launcher
└── ros_2_jazzy.md               # ROS 2 Jazzy camera discovery/tuning reference guide
```

---

## Running Tests

```bash
source /opt/ros/jazzy/setup.bash
QT_QPA_PLATFORM=offscreen python3 -m pytest -v
```

---

## License

MIT — see [LICENSE](LICENSE).
