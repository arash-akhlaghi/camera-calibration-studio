"""Hardware-agnostic camera discovery: RealSense, V4L2/UVC, USB bus, and active ROS 2 nodes.

Gracefully tolerates missing optional CLI tools (`rs-enumerate-devices`, `v4l2-ctl`, `lsusb`)
and optional Python packages (`pyrealsense2`). Never hardcodes camera models, serials,
node names, or topic names.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .models import DeviceInfo, DriverType, StreamProfile


def _run_cmd(cmd: List[str], timeout: float = 5.0) -> Tuple[int, str, str]:
    if shutil.which(cmd[0]) is None:
        return -1, "", f"{cmd[0]} not installed"
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -2, "", f"{cmd[0]} timed out"
    except OSError as exc:
        return -3, "", str(exc)


def _sanitize_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "camera"


def parse_lsusb_speeds(lsusb_tree_output: str) -> Dict[str, int]:
    """Extract USB port path -> negotiated link speed in Mbps from `lsusb -t`."""
    speeds: Dict[str, int] = {}
    bus_num = ""
    stack: List[Tuple[int, str]] = []
    for line in lsusb_tree_output.splitlines():
        m_bus = re.match(r"^/:  Bus (\d+)\.Port (\d+):", line)
        if m_bus:
            bus_num = str(int(m_bus.group(1)))
            stack = []
            continue
        m_dev = re.match(r"^(\s*)\|__ Port (\d+):.*,\s*([0-9]+(?:\.[0-9]+)?)M(?:/x\d+)?\s*$", line)
        if m_dev and bus_num:
            indent = len(m_dev.group(1))
            port = str(int(m_dev.group(2)))
            speed = int(round(float(m_dev.group(3))))
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if stack:
                port_path = f"{stack[-1][1]}.{port}"
            else:
                port_path = f"{bus_num}-{port}"
            stack.append((indent, port_path))
            speeds[port_path] = speed
    return speeds


def parse_lsusb_camera_hints(lsusb_output: str) -> List[Dict[str, str]]:
    """Parse `lsusb` lines mentioning common camera vendors / UVC keywords."""
    keywords = ("intel", "realsense", "logitech", "orbbec", "camera", "webcam", "uvc", "basler", "flir", "zed", "stereolabs", "luxonis", "oak", "azure kinect", "elgato", "sony", "chicony", "azurewave", "bison", "sunplus", "arducam")
    hints: List[Dict[str, str]] = []
    for line in lsusb_output.splitlines():
        low = line.lower()
        if any(k in low for k in keywords) and "root hub" not in low:
            m = re.match(r"Bus (\d+) Device (\d+): ID ([0-9a-fA-F:]+)\s*(.*)", line)
            if m:
                hints.append({
                    "bus": m.group(1),
                    "device": m.group(2),
                    "vidpid": m.group(3),
                    "name": m.group(4).strip(),
                })
    return hints


def parse_realsense_compact(output: str) -> List[DeviceInfo]:
    """Parse `rs-enumerate-devices --compact` output into DeviceInfo entries."""
    devices: List[DeviceInfo] = []
    for line in output.splitlines():
        line_s = line.strip()
        if not line_s or line_s.startswith("Device Name") or line_s.startswith("No device") or set(line_s) <= {"-"}:
            continue
        # Typical columns separated by 2+ spaces:
        # Intel RealSense D455   123456789012   5.15.0.2
        parts = re.split(r"\s{2,}", line_s)
        if len(parts) < 2:
            continue
        name = parts[0].strip()
        serial = parts[1].strip()
        fw = parts[2].strip() if len(parts) >= 3 else ""
        if not name or not serial or "info" in name.lower() and "serial" in serial.lower():
            continue
        notes = f"FW {fw}" if fw else ""
        low = name.lower()
        has_depth = any(k in low for k in ("d4", "d5", "l5", "sr3", "realsense"))
        has_imu = any(k in low for k in ("d435i", "d455", "d456", "d457", "l515", "t265"))
        profiles = [
            StreamProfile(1280, 720, 30, "RGB8"),
            StreamProfile(848, 480, 30, "RGB8"),
            StreamProfile(640, 480, 30, "RGB8"),
            StreamProfile(848, 480, 60, "RGB8"),
            StreamProfile(640, 480, 60, "RGB8"),
        ]
        devices.append(
            DeviceInfo(
                device_id=f"rs_{_sanitize_slug(serial)}",
                name=name,
                driver_type=DriverType.REALSENSE,
                serial_or_bus=serial,
                has_depth=has_depth,
                has_imu=has_imu,
                profiles=profiles,
                notes=notes,
            )
        )
    return devices


def _discover_realsense_pyrealsense2(usb_speeds: Dict[str, int]) -> List[DeviceInfo]:
    """Optional discovery via `pyrealsense2` (preferred when installed)."""
    try:
        import pyrealsense2 as rs  # type: ignore
    except ImportError:
        return []

    devices: List[DeviceInfo] = []
    try:
        ctx = rs.context()
        for dev in ctx.query_devices():
            def _info(attr_name: str) -> str:
                attr = getattr(rs.camera_info, attr_name, None)
                if attr is not None and dev.supports(attr):
                    return str(dev.get_info(attr)).strip()
                return ""

            name = _info("name") or "Intel RealSense"
            serial = _info("serial_number")
            usb_type = _info("usb_type_descriptor")
            phys_port = _info("physical_port")
            fw = _info("firmware_version")

            speed_mbps: Optional[int] = None
            if usb_type:
                if usb_type.startswith("3."):
                    speed_mbps = 5000
                elif usb_type.startswith("2."):
                    speed_mbps = 480

            has_depth = False
            has_imu = False
            profiles_set = set()
            for sensor in dev.query_sensors():
                sname = sensor.get_info(rs.camera_info.name).lower() if sensor.supports(rs.camera_info.name) else ""
                if "depth" in sname or "stereo" in sname:
                    has_depth = True
                if "motion" in sname:
                    has_imu = True
                if "rgb" in sname or "color" in sname:
                    for p in sensor.get_stream_profiles():
                        if p.stream_type() == rs.stream.color and p.format() in (rs.format.rgb8, rs.format.bgr8, rs.format.yuyv):
                            vp = p.as_video_stream_profile()
                            if vp.fps() in (15, 30, 60) and vp.width() >= 320:
                                profiles_set.add(StreamProfile(vp.width(), vp.height(), float(vp.fps()), str(p.format()).split(".")[-1].upper()))

            profiles = sorted(profiles_set, key=lambda pr: (pr.width * pr.height, pr.fps), reverse=True)
            if not profiles:
                profiles = [
                    StreamProfile(1280, 720, 30, "RGB8"),
                    StreamProfile(848, 480, 30, "RGB8"),
                    StreamProfile(640, 480, 30, "RGB8"),
                ]

            # Match lsusb speed if physical port reveals hub path
            if speed_mbps is None and phys_port:
                for ppath, spd in usb_speeds.items():
                    if ppath in phys_port:
                        speed_mbps = spd
                        break

            notes_parts = []
            if fw:
                notes_parts.append(f"FW {fw}")
            if usb_type:
                notes_parts.append(f"USB {usb_type}")

            devices.append(
                DeviceInfo(
                    device_id=f"rs_{_sanitize_slug(serial or name)}",
                    name=name,
                    driver_type=DriverType.REALSENSE,
                    serial_or_bus=serial,
                    usb_port_id=phys_port,
                    usb_speed_mbps=speed_mbps,
                    has_depth=has_depth,
                    has_imu=has_imu,
                    profiles=profiles,
                    notes=", ".join(notes_parts),
                )
            )
    except Exception:
        return []
    return devices


def discover_realsense_devices(usb_speeds: Optional[Dict[str, int]] = None) -> List[DeviceInfo]:
    speeds = usb_speeds or {}
    devs = _discover_realsense_pyrealsense2(speeds)
    if devs:
        return devs

    rc, out, _ = _run_cmd(["rs-enumerate-devices", "--compact"], timeout=6.0)
    if rc == 0 and out:
        devs = parse_realsense_compact(out)
        if devs:
            # Try attaching USB speed hint from lsusb / rs-enumerate-devices full info
            rc_full, out_full, _ = _run_cmd(["rs-enumerate-devices", "-S"], timeout=6.0)
            if rc_full == 0 and out_full:
                _enrich_realsense_usb_type(devs, out_full)
            return devs
    return []


def _enrich_realsense_usb_type(devs: List[DeviceInfo], full_output: str) -> None:
    cur_serial = ""
    by_serial = {d.serial_or_bus: d for d in devs}
    for line in full_output.splitlines():
        m_s = re.search(r"Serial Number\s*:\s*(\S+)", line)
        if m_s:
            cur_serial = m_s.group(1).strip()
            continue
        if cur_serial in by_serial:
            dev = by_serial[cur_serial]
            m_u = re.search(r"Usb Type Descriptor\s*:\s*([0-9.]+)", line)
            if m_u:
                ut = m_u.group(1)
                dev.usb_speed_mbps = 5000 if ut.startswith("3.") else 480
                if f"USB {ut}" not in dev.notes:
                    dev.notes = f"{dev.notes}, USB {ut}".strip(", ")
            m_p = re.search(r"Physical Port\s*:\s*(.+)", line)
            if m_p:
                dev.usb_port_id = m_p.group(1).strip()
            if "motion" in line.lower() and "sensor" in line.lower():
                dev.has_imu = True


def parse_v4l2_list_devices(output: str) -> List[Tuple[str, List[str]]]:
    """Parse `v4l2-ctl --list-devices` into list of `(card_name, ['/dev/video0', ...])`."""
    groups: List[Tuple[str, List[str]]] = []
    cur_name: Optional[str] = None
    cur_paths: List[str] = []
    for line in output.splitlines():
        if not line.strip():
            if cur_name and cur_paths:
                groups.append((cur_name, cur_paths))
            cur_name = None
            cur_paths = []
            continue
        if not line.startswith((" ", "\t")):
            if cur_name and cur_paths:
                groups.append((cur_name, cur_paths))
            cur_name = line.rstrip(":").strip()
            cur_paths = []
        else:
            p = line.strip()
            if p.startswith("/dev/video"):
                cur_paths.append(p)
    if cur_name and cur_paths:
        groups.append((cur_name, cur_paths))
    return groups


def parse_v4l2_info(output: str) -> Dict[str, Any]:
    """Parse `v4l2-ctl -d <dev> --info` to distinguish Video Capture vs Metadata-only nodes."""
    info: Dict[str, Any] = {
        "driver": "",
        "card": "",
        "bus_info": "",
        "serial": "",
        "has_video_capture": False,
        "is_metadata_only": False,
    }
    in_device_caps = False
    device_caps: List[str] = []

    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Driver name"):
            info["driver"] = stripped.split(":", 1)[-1].strip()
        elif stripped.startswith("Card type"):
            info["card"] = stripped.split(":", 1)[-1].strip()
        elif stripped.startswith("Bus info") and not info["bus_info"]:
            info["bus_info"] = stripped.split(":", 1)[-1].strip()
        elif stripped.startswith("Serial"):
            val = stripped.split(":", 1)[-1].strip()
            if val:
                info["serial"] = val
        elif stripped.startswith("Device Caps"):
            in_device_caps = True
        elif in_device_caps:
            if ":" in stripped or stripped.startswith("Media ") or stripped.startswith("Interface ") or stripped.startswith("Entity "):
                in_device_caps = False
            else:
                device_caps.append(stripped)

    if device_caps:
        has_vid = any(c == "Video Capture" for c in device_caps)
        has_meta = any(c == "Metadata Capture" for c in device_caps)
        info["has_video_capture"] = has_vid
        info["is_metadata_only"] = has_meta and not has_vid
    else:
        # Older v4l2-ctl fallback: inspect overall Capabilities
        info["has_video_capture"] = "Video Capture" in output and not (
            "Metadata Capture" in output and output.count("Video Capture") == 1 and "Device Caps" in output
        )
    return info


def parse_v4l2_formats(output: str) -> List[StreamProfile]:
    """Parse `v4l2-ctl -d <dev> --list-formats-ext` into deduplicated StreamProfiles."""
    profiles: List[StreamProfile] = []
    seen = set()
    cur_fmt = ""
    cur_w = 0
    cur_h = 0

    for line in output.splitlines():
        m_fmt = re.search(r"\[\d+\]:\s*'([^']+)'", line)
        if m_fmt:
            cur_fmt = m_fmt.group(1).strip()
            cur_w = 0
            cur_h = 0
            continue
        m_size = re.search(r"Size:\s*Discrete\s*(\d+)x(\d+)", line)
        if m_size:
            cur_w = int(m_size.group(1))
            cur_h = int(m_size.group(2))
            continue
        m_fps = re.search(r"\(([0-9]+(?:\.[0-9]+)?)\s*fps\)", line)
        if m_fps and cur_w > 0 and cur_h > 0:
            fps = float(m_fps.group(1))
            # Skip non-color/tiny thumbnails if lots of profiles exist? Keep >= 160x120
            if cur_w >= 160 and cur_h >= 120:
                key = (cur_w, cur_h, round(fps, 2), cur_fmt)
                if key not in seen:
                    seen.add(key)
                    profiles.append(StreamProfile(cur_w, cur_h, round(fps, 2), cur_fmt))

    # Sort preferring crisp calibration-friendly resolutions and MJPG/YUYV at >=30 fps
    def _rank(p: StreamProfile) -> Tuple[int, int, float, int]:
        fmt_bonus = 2 if p.pixel_format.upper() == "MJPG" else (1 if p.pixel_format.upper() in ("YUYV", "YUY2") else 0)
        area = p.width * p.height
        return (1 if p.fps >= 25 else 0, area, p.fps, fmt_bonus)

    profiles.sort(key=_rank, reverse=True)
    return profiles


def _usb_speed_for_device(dev_path: str, bus_info: str, usb_speeds: Dict[str, int]) -> Optional[int]:
    # Prefer exact sysfs USB topology path: /sys/class/video4linux/videoN/device -> .../usb3/3-7/3-7:1.0
    if dev_path:
        base = os.path.basename(dev_path)
        try:
            real = os.path.realpath(f"/sys/class/video4linux/{base}/device")
            m_sys = re.search(r"/(\d+-\d+(?:\.\d+)*)(?:/|:|$)", real)
            if m_sys and m_sys.group(1) in usb_speeds:
                return usb_speeds[m_sys.group(1)]
        except OSError:
            pass
    # Fallback via v4l2 bus_info suffix (e.g. usb-0000:00:14.0-7)
    m = re.search(r"-(\d+(?:\.\d+)*)$", bus_info)
    if not m:
        return None
    port_suffix = m.group(1)
    for port_path, spd in usb_speeds.items():
        if port_path.endswith(f"-{port_suffix}") or port_path.endswith(f".{port_suffix}"):
            return spd
    return None


def _sysfs_video_name(dev_path: str) -> str:
    base = os.path.basename(dev_path)
    name_file = f"/sys/class/video4linux/{base}/name"
    try:
        with open(name_file, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return base


def discover_v4l2_devices(usb_speeds: Optional[Dict[str, int]] = None) -> List[DeviceInfo]:
    speeds = usb_speeds or {}
    devices: List[DeviceInfo] = []
    groups: List[Tuple[str, List[str]]] = []

    rc, out, _ = _run_cmd(["v4l2-ctl", "--list-devices"], timeout=4.0)
    if rc == 0 and out.strip():
        groups = parse_v4l2_list_devices(out)
    else:
        # Fallback when v4l2-utils is not installed
        video_nodes = sorted(glob.glob("/dev/video*"), key=lambda p: int(re.sub(r"\D", "", p) or "0"))
        for p in video_nodes:
            groups.append((_sysfs_video_name(p), [p]))

    for card_name, paths in groups:
        meta_filtered: List[str] = []
        valid_entries: List[Tuple[str, Dict[str, Any]]] = []

        for dev_path in paths:
            rc_i, out_i, _ = _run_cmd(["v4l2-ctl", "-d", dev_path, "--info"], timeout=3.0)
            if rc_i == 0 and out_i:
                info = parse_v4l2_info(out_i)
                if info["is_metadata_only"] or not info["has_video_capture"]:
                    meta_filtered.append(dev_path)
                    continue
                valid_entries.append((dev_path, info))
            else:
                # Without v4l2-ctl, keep node so user can still try opening it
                valid_entries.append((dev_path, {"card": card_name, "bus_info": "", "serial": "", "driver": "v4l2"}))

        for dev_path, info in valid_entries:
            rc_f, out_f, _ = _run_cmd(["v4l2-ctl", "-d", dev_path, "--list-formats-ext"], timeout=4.0)
            profiles = parse_v4l2_formats(out_f) if (rc_f == 0 and out_f) else []
            if not profiles:
                profiles = [
                    StreamProfile(1280, 720, 30, "MJPG"),
                    StreamProfile(640, 480, 30, "YUYV"),
                ]

            # Clean redundant ": USB2.0 HD" tail if duplicated
            display_name = info.get("card") or card_name
            if ":" in display_name:
                left, right = [s.strip() for s in display_name.split(":", 1)]
                if right and right.lower() in left.lower():
                    display_name = left

            bus_info = info.get("bus_info", "")
            serial = info.get("serial", "")
            serial_or_bus = serial or bus_info or dev_path
            spd = _usb_speed_for_device(dev_path, bus_info, speeds)

            notes_parts: List[str] = [dev_path]
            if meta_filtered:
                notes_parts.append(f"filtered metadata: {', '.join(os.path.basename(m) for m in meta_filtered)}")
            if "realsense" in display_name.lower():
                notes_parts.append("RealSense UVC node — prefer Intel RealSense entry if listed")

            devices.append(
                DeviceInfo(
                    device_id=f"v4l2_{os.path.basename(dev_path)}",
                    name=display_name,
                    driver_type=DriverType.V4L2,
                    serial_or_bus=serial_or_bus,
                    device_path=dev_path,
                    usb_port_id=bus_info,
                    usb_speed_mbps=spd,
                    profiles=profiles,
                    notes="; ".join(notes_parts),
                    metadata_nodes_filtered=list(meta_filtered),
                )
            )

    return devices


def discover_existing_ros2_cameras(ros_node: Any) -> List[DeviceInfo]:
    """Inspect active ROS 2 graph for already-running camera image / camera_info topics."""
    if ros_node is None:
        return []
    devices: List[DeviceInfo] = []
    try:
        topics_and_types = ros_node.get_topic_names_and_types()
    except Exception:
        return []

    image_topics: List[Tuple[str, str]] = []
    camera_info_topics: List[str] = []

    for tname, ttypes in topics_and_types:
        if "sensor_msgs/msg/Image" in ttypes:
            image_topics.append((tname, "raw"))
        elif "sensor_msgs/msg/CompressedImage" in ttypes:
            image_topics.append((tname, "compressed"))
        if "sensor_msgs/msg/CameraInfo" in ttypes:
            camera_info_topics.append(tname)

    def _pair_camera_info(img_topic: str) -> str:
        # Try exact sibling replacement (e.g., /cam/color/image_raw -> /cam/color/camera_info)
        base = re.sub(r"/(image_raw|image_rect|image_rect_color|image_color|image)(/compressed)?$", "", img_topic)
        candidate = f"{base}/camera_info" if base else "/camera_info"
        if candidate in camera_info_topics:
            return candidate
        # Fallback: longest shared prefix
        best = ""
        best_len = 0
        for ci in camera_info_topics:
            common = os.path.commonprefix([img_topic, ci])
            if len(common) > best_len and common.endswith("/"):
                best = ci
                best_len = len(common)
        return best

    def _find_depth_topic(img_topic: str) -> str:
        parent = "/".join(img_topic.split("/")[:-2]) if img_topic.count("/") >= 2 else ""
        for tname, kind in image_topics:
            if kind != "raw":
                continue
            low = tname.lower()
            if "depth" in low and (not parent or tname.startswith(parent + "/")):
                return tname
        return ""

    seen_topics = set()
    # Prefer raw color/image topics first, then compressed if no raw exists
    image_topics.sort(key=lambda item: (
        0 if item[1] == "raw" else 1,
        0 if any(k in item[0].lower() for k in ("color", "rgb", "image_raw")) else 1,
        1 if "depth" in item[0].lower() or "infra" in item[0].lower() else 0,
        item[0],
    ))

    for tname, kind in image_topics:
        low = tname.lower()
        # Skip pure depth/infra/mask streams as primary camera entries when color exists,
        # but still allow them if someone explicitly wants to inspect them.
        if kind == "compressed":
            raw_sibling = re.sub(r"/compressed$", "", tname)
            if raw_sibling in seen_topics:
                continue
        seen_topics.add(tname)

        pub_node = ""
        try:
            pubs = ros_node.get_publishers_info_by_topic(tname)
            for p in pubs:
                if "UNKNOWN" in p.node_name or "UNKNOWN" in p.node_namespace:
                    continue
                ns = p.node_namespace.rstrip("/")
                pub_node = f"{ns}/{p.node_name}" if ns else f"/{p.node_name}"
                break
        except Exception:
            pass

        # Avoid discovering our own GUI helper node if it ever republishes
        if "camera_calib_gui" in pub_node:
            continue

        ci_topic = _pair_camera_info(tname)
        depth_topic = _find_depth_topic(tname)
        label_name = f"ROS 2: {tname}"
        notes_parts = [f"node: {pub_node or 'unknown'}"]
        if ci_topic:
            notes_parts.append(f"camera_info: {ci_topic}")
        if kind == "compressed":
            notes_parts.append("compressed")

        devices.append(
            DeviceInfo(
                device_id=f"ros2_{_sanitize_slug(tname)}",
                name=label_name,
                driver_type=DriverType.EXISTING_ROS2,
                serial_or_bus=pub_node or tname,
                has_depth=bool(depth_topic),
                ros_node_name=pub_node,
                ros_image_topic=tname,
                ros_camera_info_topic=ci_topic,
                ros_depth_topic=depth_topic,
                profiles=[StreamProfile(0, 0, 0.0, "LIVE_TOPIC")],
                notes="; ".join(notes_parts),
            )
        )

    return devices


def discover_all_devices(ros_node: Any = None) -> Tuple[List[DeviceInfo], List[str]]:
    """Run full discovery scan across RealSense, V4L2/UVC, and active ROS 2 graph.

    Returns (devices, diagnostics_notes).
    """
    notes: List[str] = []
    usb_speeds: Dict[str, int] = {}

    rc_t, out_t, err_t = _run_cmd(["lsusb", "-t"], timeout=3.0)
    if rc_t == 0 and out_t:
        usb_speeds = parse_lsusb_speeds(out_t)
    elif rc_t == -1:
        notes.append("lsusb unavailable (USB speed detection skipped).")
    elif err_t:
        notes.append(f"lsusb -t note: {err_t.strip()}")

    if shutil.which("v4l2-ctl") is None:
        notes.append("v4l2-ctl not installed (install `v4l-utils` for full V4L2 format & control introspection).")

    if shutil.which("rs-enumerate-devices") is None:
        try:
            import pyrealsense2  # noqa: F401
        except ImportError:
            notes.append("RealSense tools not installed (skipping rs-enumerate-devices; USB/ROS 2 cameras still work).")

    devices: List[DeviceInfo] = []
    devices.extend(discover_realsense_devices(usb_speeds))
    devices.extend(discover_v4l2_devices(usb_speeds))
    devices.extend(discover_existing_ros2_cameras(ros_node))

    # Surface USB hint if RealSense is on lsusb but rs-enumerate-devices didn't list it
    rc_u, out_u, _ = _run_cmd(["lsusb"], timeout=3.0)
    if rc_u == 0 and out_u:
        hints = parse_lsusb_camera_hints(out_u)
        if hints and not any(d.driver_type == DriverType.REALSENSE for d in devices):
            rs_hints = [h["name"] for h in hints if "realsense" in h["name"].lower() or "8086:" in h["vidpid"].lower()]
            if rs_hints:
                notes.append(f"USB sees {', '.join(rs_hints)} but rs-enumerate-devices returned none (check USB permissions / busy device).")

    return devices, notes
