"""Unit tests for hardware-agnostic discovery and V4L2 control parsing."""

from camera_calib_gui.discovery import (
    parse_lsusb_speeds,
    parse_realsense_compact,
    parse_v4l2_formats,
    parse_v4l2_info,
    parse_v4l2_list_devices,
)
from camera_calib_gui.models import DriverType
from camera_calib_gui.v4l2_controls import parse_ctrls_menus


def test_parse_lsusb_speeds():
    sample = """
/:  Bus 001.Port 001: Dev 001, Class=root_hub, Driver=xhci_hcd/12p, 480M
    |__ Port 007: Dev 003, If 0, Class=Video, Driver=uvcvideo, 480M
/:  Bus 002.Port 001: Dev 001, Class=root_hub, Driver=xhci_hcd/6p, 20000M/x2
    |__ Port 002: Dev 004, If 0, Class=Video, Driver=uvcvideo, 5000M
        |__ Port 001: Dev 005, If 0, Class=Vendor, Driver=usbfs, 5000M
"""
    speeds = parse_lsusb_speeds(sample)
    assert speeds["1-7"] == 480
    assert speeds["2-2"] == 5000
    assert speeds["2-2.1"] == 5000


def test_parse_realsense_compact():
    sample = """
Device Name                   Serial Number       Firmware Version
Intel RealSense D456          218622274999        5.15.0.2
Intel RealSense D435I         034422071234        5.13.0.50
"""
    devs = parse_realsense_compact(sample)
    assert len(devs) == 2
    assert devs[0].driver_type == DriverType.REALSENSE
    assert devs[0].serial_or_bus == "218622274999"
    assert devs[0].has_depth is True
    assert devs[0].has_imu is True
    assert devs[1].serial_or_bus == "034422071234"


def test_parse_v4l2_list_and_metadata_filter():
    listing = """
USB2.0 HD UVC WebCam: USB2.0 HD (usb-0000:00:14.0-7):
\t/dev/video0
\t/dev/video1
\t/dev/media0
"""
    groups = parse_v4l2_list_devices(listing)
    assert len(groups) == 1
    assert groups[0][1] == ["/dev/video0", "/dev/video1"]

    cap_info = """
Driver Info:
\tDriver name      : uvcvideo
\tCard type        : USB2.0 HD UVC WebCam: USB2.0 HD
\tBus info         : usb-0000:00:14.0-7
\tCapabilities     : 0x84a00001
\t\tVideo Capture
\t\tMetadata Capture
\tDevice Caps      : 0x04200001
\t\tVideo Capture
\t\tStreaming
\t\tExtended Pix Format
"""
    meta_info = """
Driver Info:
\tDriver name      : uvcvideo
\tCard type        : USB2.0 HD UVC WebCam: USB2.0 HD
\tBus info         : usb-0000:00:14.0-7
\tCapabilities     : 0x84a00001
\t\tVideo Capture
\t\tMetadata Capture
\tDevice Caps      : 0x04a00000
\t\tMetadata Capture
\t\tStreaming
\t\tExtended Pix Format
"""
    c = parse_v4l2_info(cap_info)
    m = parse_v4l2_info(meta_info)
    assert c["has_video_capture"] is True and c["is_metadata_only"] is False
    assert m["has_video_capture"] is False and m["is_metadata_only"] is True


def test_parse_v4l2_formats():
    sample = """
ioctl: VIDIOC_ENUM_FMT
\t[0]: 'MJPG' (Motion-JPEG, compressed)
\t\tSize: Discrete 1280x720
\t\t\tInterval: Discrete 0.033s (30.000 fps)
\t\tSize: Discrete 640x480
\t\t\tInterval: Discrete 0.033s (30.000 fps)
\t[1]: 'YUYV' (YUYV 4:2:2)
\t\tSize: Discrete 1280x720
\t\t\tInterval: Discrete 0.100s (10.000 fps)
"""
    profs = parse_v4l2_formats(sample)
    assert len(profs) == 3
    assert profs[0].width == 1280 and profs[0].height == 720 and profs[0].fps == 30.0


def test_parse_v4l2_ctrls_menus():
    sample = """
User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=12 flags=0x00001000
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=1 (50 Hz)
\t\t\t\t0: Disabled
\t\t\t\t1: 50 Hz
\t\t\t\t2: 60 Hz
   region_of_interest_rectangle 0x00981ae1 (unknown): type=107 value=unsupported payload type flags=has-payload, 0x00001000

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
\t\t\t\t1: Manual Mode
\t\t\t\t3: Aperture Priority Mode
         exposure_time_absolute 0x009a0902 (int)    : min=2 max=5000 step=1 default=157 value=157 flags=inactive, 0x00001000
"""
    ctrls = {c.name: c for c in parse_ctrls_menus(sample)}
    assert "region_of_interest_rectangle" not in ctrls
    assert ctrls["brightness"].current_value == 12
    assert ctrls["brightness"].category == "Image & Color"
    assert ctrls["white_balance_automatic"].value_type == "bool"
    assert ctrls["power_line_frequency"].choices == {0: "Disabled", 1: "50 Hz", 2: "60 Hz"}
    assert ctrls["auto_exposure"].value_type == "enum"
    assert ctrls["exposure_time_absolute"].inactive is True
    assert ctrls["exposure_time_absolute"].category == "Exposure & Lighting"
