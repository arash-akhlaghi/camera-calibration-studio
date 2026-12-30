#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PKG_NAME="camera-calibration-studio"
VERSION="$(python3 -c 'import re, pathlib; m = re.search(r"__version__\s*=\s*\"([^\"]+)\"", pathlib.Path("camera_calib_gui/__init__.py").read_text()); print(m.group(1))')"
ARCH="all"
BUILD_ROOT="${SCRIPT_DIR}/build/deb"
STAGE="${BUILD_ROOT}/${PKG_NAME}_${VERSION}_${ARCH}"
DIST_DIR="${SCRIPT_DIR}/dist"
OUT_DEB="${DIST_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"

echo "Building ${OUT_DEB} ..."
rm -rf "$STAGE"
mkdir -p \
  "$STAGE/DEBIAN" \
  "$STAGE/usr/lib/${PKG_NAME}" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/share/applications" \
  "$STAGE/usr/share/icons/hicolor/scalable/apps" \
  "$STAGE/usr/share/doc/${PKG_NAME}"

# Copy Python package (excluding bytecode / caches)
rsync -a \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  "${SCRIPT_DIR}/camera_calib_gui" \
  "$STAGE/usr/lib/${PKG_NAME}/"

# Copy scalable Freedesktop icon
install -m 0644 \
  "${SCRIPT_DIR}/camera_calib_gui/assets/icon.svg" \
  "$STAGE/usr/share/icons/hicolor/scalable/apps/${PKG_NAME}.svg"

# System-wide CLI & desktop launcher wrapper
cat > "$STAGE/usr/bin/${PKG_NAME}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

LOG_DIR="${HOME}/.cache/camera_calib_gui"
LOG_FILE="${LOG_DIR}/app.log"
mkdir -p "$LOG_DIR"

# Auto-detect and silently source ROS 2 (prefer jazzy, else any installed distro)
ROS_SETUP=""
if [ -f /opt/ros/jazzy/setup.bash ]; then
  ROS_SETUP="/opt/ros/jazzy/setup.bash"
else
  for candidate in /opt/ros/*/setup.bash; do
    if [ -f "$candidate" ]; then
      ROS_SETUP="$candidate"
      break
    fi
  done
fi

if [ -n "$ROS_SETUP" ]; then
  set +u
  # shellcheck disable=SC1090
  source "$ROS_SETUP" >>"$LOG_FILE" 2>&1 || true
  set -u
fi

export PYTHONPATH="/usr/lib/camera-calibration-studio${PYTHONPATH:+:${PYTHONPATH}}"

set +e
python3 -m camera_calib_gui.launcher "$@"
RC=$?
set -e
if [ "$RC" -ne 0 ]; then
  MSG="Camera Calibration Studio failed to start (exit code ${RC}).\n\nPlease inspect the log file:\n${LOG_FILE}"
  if command -v zenity >/dev/null 2>&1; then
    zenity --error --title="Camera Calibration Studio — Startup Error" --text="$MSG" --width=500 || true
  fi
  exit "$RC"
fi
EOF
chmod 0755 "$STAGE/usr/bin/${PKG_NAME}"

# System-wide .desktop entry
cat > "$STAGE/usr/share/applications/${PKG_NAME}.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Camera Calibration Studio
GenericName=ROS 2 Camera Calibration Tool
Comment=Hardware-agnostic ROS 2 & V4L2 camera discovery, closed-loop auto-tuning, calibration, and verification
Exec=/usr/bin/${PKG_NAME}
Icon=${PKG_NAME}
Terminal=false
Categories=Science;Robotics;Engineering;
Keywords=camera;calibration;ros2;opencv;realsense;v4l2;webcam;
StartupNotify=true
StartupWMClass=Camera Calibration Studio
EOF
chmod 0644 "$STAGE/usr/share/applications/${PKG_NAME}.desktop"

# Docs & copyright
install -m 0644 "${SCRIPT_DIR}/README.md" "$STAGE/usr/share/doc/${PKG_NAME}/README.md"
[ -f "${SCRIPT_DIR}/ros_2_jazzy.md" ] && install -m 0644 "${SCRIPT_DIR}/ros_2_jazzy.md" "$STAGE/usr/share/doc/${PKG_NAME}/ros_2_jazzy.md"
if [ -f "${SCRIPT_DIR}/LICENSE" ]; then
  install -m 0644 "${SCRIPT_DIR}/LICENSE" "$STAGE/usr/share/doc/${PKG_NAME}/copyright"
fi

# Estimate installed size in KiB
INSTALLED_SIZE="$(du -sk "$STAGE/usr" | awk '{print $1}')"

# DEBIAN/control
cat > "$STAGE/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: science
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE}
Maintainer: arash-akhlaghi <arash.akhlaghi.d@gmail.com>
Depends: python3 (>= 3.10), python3-pyqt5 | python3-pyside6, python3-opencv, python3-numpy, python3-yaml, v4l-utils, usbutils
Recommends: zenity, pkexec | policykit-1, python3-tk
Suggests: ros-jazzy-usb-cam, ros-jazzy-v4l2-camera, ros-jazzy-realsense2-camera, ros-jazzy-camera-info-manager, ros-jazzy-cv-bridge, ros-jazzy-image-transport-plugins
Homepage: https://github.com/arash-akhlaghi/camera-calibration-studio
Description: Hardware-agnostic ROS 2 & V4L2 camera calibration desktop studio
 End-to-end GUI application for discovering any connected camera (Intel
 RealSense, USB/UVC V4L2 webcams, or active ROS 2 topics), dynamically tuning
 parameters, running a 3-phase closed-loop Auto-Tuner with readback verification
 and optional Vision-LLM judge, performing interactive ROS camera_calibration
 style intrinsic calibration with X/Y/Size/Skew coverage bars, saving ROS 2
 compatible YAML bundles, and verifying rectified output with a split-slider.
EOF

# DEBIAN/postinst
cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
  fi
fi
exit 0
EOF
chmod 0755 "$STAGE/DEBIAN/postinst"

# DEBIAN/postrm
cat > "$STAGE/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "$STAGE/DEBIAN/postrm"

# Validate desktop entry before packaging
if command -v desktop-file-validate >/dev/null 2>&1; then
  desktop-file-validate "$STAGE/usr/share/applications/${PKG_NAME}.desktop"
fi

# Build .deb with root ownership metadata (no sudo needed)
mkdir -p "$DIST_DIR"
dpkg-deb --root-owner-group --build "$STAGE" "$OUT_DEB"

echo ""
echo "Successfully built: ${OUT_DEB}"
ls -lh "$OUT_DEB"
