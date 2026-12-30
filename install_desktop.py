"""Register the Camera Calibration Studio desktop icon in the App Menu and Desktop."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from typing import List, Tuple

DESKTOP_FILENAME = "camera-calibration-studio.desktop"


def render_desktop_entry(project_dir: str) -> str:
    run_sh = os.path.abspath(os.path.join(project_dir, "run.sh"))
    icon_path = os.path.abspath(os.path.join(project_dir, "camera_calib_gui", "assets", "icon.svg"))
    return "\n".join([
        "[Desktop Entry]",
        "Version=1.0",
        "Type=Application",
        "Name=Camera Calibration Studio",
        "GenericName=ROS 2 Camera Calibration Tool",
        "Comment=Zero-terminal ROS 2 & V4L2 camera discovery, parameter tuning, calibration, and verification",
        f"Exec={run_sh}",
        f"Path={os.path.abspath(project_dir)}",
        f"Icon={icon_path}",
        "Terminal=false",
        "Categories=Science;Robotics;Engineering;",
        "Keywords=camera;calibration;ros2;opencv;realsense;v4l2;webcam;",
        "StartupNotify=true",
        "StartupWMClass=Camera Calibration Studio",
        "",
    ])


def install_desktop_shortcuts(
    project_dir: str,
    install_menu: bool = True,
    install_desktop: bool = True,
) -> Tuple[List[str], List[str]]:
    """Write, validate, and mark trusted `.desktop` entries. Returns `(installed_paths, notes)`."""
    content = render_desktop_entry(project_dir)
    run_sh = os.path.abspath(os.path.join(project_dir, "run.sh"))
    if os.path.isfile(run_sh):
        os.chmod(run_sh, os.stat(run_sh).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    installed: List[str] = []
    notes: List[str] = []

    targets: List[Tuple[str, bool]] = []
    if install_menu:
        targets.append((os.path.join(os.path.expanduser("~"), ".local", "share", "applications", DESKTOP_FILENAME), False))
    if install_desktop:
        desktop_dir = os.path.join(os.path.expanduser("~"), "Desktop")
        if os.path.isdir(desktop_dir):
            targets.append((os.path.join(desktop_dir, DESKTOP_FILENAME), True))
        else:
            notes.append(f"Desktop folder not found ({desktop_dir}); skipped Desktop icon.")

    for path, mark_trusted in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(path, 0o755)
        installed.append(path)

        if mark_trusted and shutil.which("gio"):
            res = subprocess.run(
                ["gio", "set", path, "metadata::trusted", "true"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0:
                notes.append(f"Marked trusted via gio: {path}")
            else:
                notes.append(f"gio metadata::trusted skipped on {path}: {(res.stderr or res.stdout).strip()}")

        if shutil.which("desktop-file-validate"):
            vres = subprocess.run(
                ["desktop-file-validate", path],
                capture_output=True,
                text=True,
                check=False,
            )
            if vres.returncode != 0:
                notes.append(f"desktop-file-validate warning for {path}: {(vres.stdout + vres.stderr).strip()}")
            else:
                notes.append(f"Validated OK: {path}")

    apps_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "applications")
    if install_menu and shutil.which("update-desktop-database") and os.path.isdir(apps_dir):
        subprocess.run(["update-desktop-database", apps_dir], capture_output=True, check=False)

    return installed, notes


def main() -> int:
    project_dir = os.path.dirname(os.path.abspath(__file__))
    paths, notes = install_desktop_shortcuts(project_dir)
    for p in paths:
        print(f"Installed: {p}")
    for n in notes:
        print(f"  - {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
