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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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
