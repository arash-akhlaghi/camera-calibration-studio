"""ROS 2 auto-detection, pre-flight dependency auditing, and safe apt package validation."""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import importlib.util
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Tuple

_APT_PKG_RE = re.compile(r"^[a-z0-9][a-z0-9+.\-]+$")


@dataclass(frozen=True)
class DependencyItem:
    apt_package: str
    label: str
    tier: str                 # "core", "ros_core", "optional_driver", "recommended"
    group: str                # "gui", "system", "ros_core", "usb_cam", "v4l2_camera", "realsense"
    description: str
    check_kind: str           # "apt", "cmd", "py", "ros_pkg", "qt_any"
    check_target: str         # binary name, python module, or ROS package name
    installed: bool = False


@dataclass
class DependencyReport:
    ros_distro: str
    ros_setup_path: str
    items: List[DependencyItem] = field(default_factory=list)

    @property
    def missing_core(self) -> List[DependencyItem]:
        return [i for i in self.items if i.tier == "core" and not i.installed]

    @property
    def missing_ros_core(self) -> List[DependencyItem]:
        return [i for i in self.items if i.tier == "ros_core" and not i.installed]

    @property
    def missing_recommended(self) -> List[DependencyItem]:
        return [i for i in self.items if i.tier == "recommended" and not i.installed]

    @property
    def missing_optional_drivers(self) -> List[DependencyItem]:
        return [i for i in self.items if i.tier == "optional_driver" and not i.installed]

    @property
    def missing_all(self) -> List[DependencyItem]:
        return [i for i in self.items if not i.installed]

    def missing_for_group(self, group: str) -> List[DependencyItem]:
        return [i for i in self.items if i.group == group and not i.installed]

    def ros_driver_ready(self, driver_group: str) -> bool:
        """True if ROS core + specific driver group (usb_cam / v4l2_camera / realsense) are installed."""
        if not self.ros_setup_path:
            return False
        if self.missing_ros_core:
            return False
        return len(self.missing_for_group(driver_group)) == 0

    def has_any_ros_backend(self) -> bool:
        return bool(self.ros_setup_path) and not self.missing_ros_core and (
            len(self.missing_for_group("usb_cam")) == 0
            or len(self.missing_for_group("v4l2_camera")) == 0
            or len(self.missing_for_group("realsense")) == 0
        )


def detect_ros2_distro() -> Tuple[str, str]:
    """Detect installed ROS 2 setup script under `/opt/ros/*/setup.bash`."""
    preferred = ("jazzy", "kilted", "iron", "humble", "rolling")
    candidates: Dict[str, str] = {}
    for setup_file in sorted(glob.glob("/opt/ros/*/setup.bash")):
        distro = os.path.basename(os.path.dirname(setup_file))
        if distro and os.path.isfile(setup_file):
            candidates[distro] = setup_file

    # Check active environment first
    env_distro = os.environ.get("ROS_DISTRO", "").strip()
    if env_distro and env_distro in candidates:
        return env_distro, candidates[env_distro]

    for p in preferred:
        if p in candidates:
            return p, candidates[p]
    if candidates:
        first = sorted(candidates.keys())[-1]
        return first, candidates[first]
    return "", ""


def is_valid_apt_package(pkg: str) -> bool:
    return bool(_APT_PKG_RE.match(pkg))


def is_apt_installed(pkg: str) -> bool:
    if not is_valid_apt_package(pkg) or shutil.which("dpkg-query") is None:
        return False
    try:
        proc = subprocess.run(
            ["dpkg-query", "-W", "-f=${Status}", pkg],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0 and "install ok installed" in proc.stdout
    except Exception:
        return False


def _has_python_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _ros_pkg_installed(pkg_name: str, ros_distro: str) -> bool:
    """Fast check for an installed ROS 2 package via ament_index paths (no subprocess overhead)."""
    roots = []
    if ros_distro:
        roots.append(f"/opt/ros/{ros_distro}")
    ament_env = os.environ.get("AMENT_PREFIX_PATH", "")
    for part in ament_env.split(os.pathsep):
        if part and part not in roots:
            roots.append(part)
    for root in roots:
        marker = os.path.join(root, "share", "ament_index", "resource_index", "packages", pkg_name)
        if os.path.exists(marker):
            return True
    return False


def _evaluate_item(item: DependencyItem, ros_distro: str) -> bool:
    kind = item.check_kind
    if kind == "qt_any":
        return _has_python_module("PySide6") or _has_python_module("PyQt5")
    if kind == "py":
        return _has_python_module(item.check_target) or is_apt_installed(item.apt_package)
    if kind == "cmd":
        return shutil.which(item.check_target) is not None or is_apt_installed(item.apt_package)
    if kind == "ros_pkg":
        return _ros_pkg_installed(item.check_target, ros_distro) or is_apt_installed(item.apt_package)
    return is_apt_installed(item.apt_package)


def check_dependencies(ros_distro_override: Optional[str] = None) -> DependencyReport:
    """Run full pre-flight check separated into Core, Recommended, ROS Core, and Optional Drivers."""
    detected_distro, setup_path = detect_ros2_distro()
    effective_distro = ros_distro_override or detected_distro or "jazzy"
    ros_pkg_prefix = f"ros-{effective_distro}"

    specs = [
        # Core GUI + Vision (required for both ROS 2 and Direct OpenCV/V4L2 modes)
        DependencyItem(
            "python3-pyqt5", "PyQt5 / PySide6 GUI Toolkit", "core", "gui",
            "Desktop interface library (PySide6 or PyQt5)", "qt_any", "PyQt5",
        ),
        DependencyItem(
            "python3-opencv", "OpenCV (python3-opencv)", "core", "gui",
            "Corner detection, calibration, and rectification", "py", "cv2",
        ),
        DependencyItem(
            "python3-numpy", "NumPy (python3-numpy)", "core", "gui",
            "Matrix math & image array processing", "py", "numpy",
        ),
        DependencyItem(
            "python3-yaml", "PyYAML (python3-yaml)", "core", "gui",
            "ROS camera_info & parameter YAML I/O", "py", "yaml",
        ),
        # Recommended Linux camera inspection utilities
        DependencyItem(
            "v4l-utils", "V4L2 Utilities (v4l2-ctl)", "recommended", "system",
            "USB webcam format enumeration & hardware control tuning", "cmd", "v4l2-ctl",
        ),
        DependencyItem(
            "usbutils", "USB Utilities (lsusb)", "recommended", "system",
            "USB 2.0 vs 3.x link-speed detection", "cmd", "lsusb",
        ),
        # ROS 2 camera transport core (needed only for ROS 2 mode)
        DependencyItem(
            f"{ros_pkg_prefix}-cv-bridge", f"ROS 2 cv_bridge ({effective_distro})", "ros_core", "ros_core",
            "Converts ROS Image messages to OpenCV frames", "ros_pkg", "cv_bridge",
        ),
        DependencyItem(
            f"{ros_pkg_prefix}-camera-info-manager", f"ROS 2 camera_info_manager ({effective_distro})", "ros_core", "ros_core",
            "Loads/saves standard ROS camera calibration YAML", "ros_pkg", "camera_info_manager",
        ),
        DependencyItem(
            f"{ros_pkg_prefix}-image-transport-plugins", f"ROS 2 image_transport_plugins ({effective_distro})", "ros_core", "ros_core",
            "Compressed/raw camera topic transport plugins", "ros_pkg", "image_transport_plugins",
        ),
        # Optional per-camera ROS 2 drivers (never block app startup!)
        DependencyItem(
            f"{ros_pkg_prefix}-usb-cam", f"ROS 2 usb_cam driver ({effective_distro})", "optional_driver", "usb_cam",
            "Default ROS 2 driver for USB/UVC webcams", "ros_pkg", "usb_cam",
        ),
        DependencyItem(
            f"{ros_pkg_prefix}-v4l2-camera", f"ROS 2 v4l2_camera driver ({effective_distro})", "optional_driver", "v4l2_camera",
            "Alternative ROS 2 V4L2 camera driver", "ros_pkg", "v4l2_camera",
        ),
        DependencyItem(
            f"{ros_pkg_prefix}-realsense2-camera", f"ROS 2 RealSense driver ({effective_distro})", "optional_driver", "realsense",
            "Required only for Intel RealSense RGB-D cameras", "ros_pkg", "realsense2_camera",
        ),
    ]

    evaluated = [
        DependencyItem(
            apt_package=s.apt_package,
            label=s.label,
            tier=s.tier,
            group=s.group,
            description=s.description,
            check_kind=s.check_kind,
            check_target=s.check_target,
            installed=_evaluate_item(s, detected_distro),
        )
        for s in specs
    ]

    return DependencyReport(
        ros_distro=detected_distro,
        ros_setup_path=setup_path,
        items=evaluated,
    )


def build_pkexec_install_command(packages: List[str]) -> List[str]:
    """Build a safe, non-interactive `pkexec` apt-get install command list."""
    clean: List[str] = []
    seen = set()
    for pkg in packages:
        p = pkg.strip()
        if not p or p in seen:
            continue
        if not is_valid_apt_package(p):
            raise ValueError(f"Invalid apt package name rejected: {p!r}")
        seen.add(p)
        clean.append(p)
    if not clean:
        raise ValueError("No valid packages provided for installation.")

    pkg_str = " ".join(clean)
    shell_script = (
        "export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update && "
        f"apt-get install -y --no-install-recommends {pkg_str}"
    )
    return ["pkexec", "sh", "-c", shell_script]
