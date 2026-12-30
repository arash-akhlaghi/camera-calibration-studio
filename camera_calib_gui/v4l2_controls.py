"""Direct V4L2 control introspection, reading, and writing via `v4l2-ctl`.

Handles optional missing `v4l2-utils`, menu controls, inactive flags (e.g.,
`exposure_time_absolute` inactive while `auto_exposure` is in Aperture Priority Mode),
and unsupported/payload controls cleanly.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from .models import ParamDescriptor
from .param_rules import categorize_parameter

_CTRL_HEADER_RE = re.compile(
    r"^\s*([a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\(([^)]+)\)\s*:\s*(.*)$"
)
_MENU_ITEM_RE = re.compile(r"^\s*(\d+):\s*(.+?)\s*$")
_KV_RE = re.compile(r"\b(min|max|step|default|value|flags)=([^\s]+)")


def has_v4l2_ctl() -> bool:
    return shutil.which("v4l2-ctl") is not None


def _run_v4l2(args: List[str], timeout: float = 4.0) -> Tuple[int, str, str]:
    if not has_v4l2_ctl():
        return -1, "", "v4l2-ctl is not installed (apt install v4l-utils)"
    try:
        proc = subprocess.run(
            ["v4l2-ctl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return -2, "", "v4l2-ctl command timed out"
    except OSError as exc:
        return -3, "", str(exc)


def parse_ctrls_menus(output: str) -> List[ParamDescriptor]:
    """Parse `v4l2-ctl -d <dev> --list-ctrls-menus` output into ParamDescriptors."""
    controls: List[ParamDescriptor] = []
    current: Optional[ParamDescriptor] = None

    for line in output.splitlines():
        m_hdr = _CTRL_HEADER_RE.match(line)
        if m_hdr:
            if current is not None:
                controls.append(current)
            name, raw_type, rest = m_hdr.group(1), m_hdr.group(2).strip().lower(), m_hdr.group(3)
            # Skip unknown/unsupported payload controls cleanly (e.g. compound ROI structs)
            if "unsupported payload type" in rest.lower() or raw_type in ("unknown", "ctrl class", "bitmask"):
                current = None
                continue

            attrs: Dict[str, str] = {}
            for km in _KV_RE.finditer(rest):
                attrs[km.group(1)] = km.group(2)

            flags = attrs.get("flags", "").lower()
            read_only = "read-only" in flags
            inactive = "inactive" in flags

            def _to_int(key: str) -> Optional[int]:
                val = attrs.get(key)
                if val is None:
                    return None
                try:
                    return int(val, 0)
                except ValueError:
                    return None

            min_v = _to_int("min")
            max_v = _to_int("max")
            step_v = _to_int("step")
            def_v = _to_int("default")
            cur_v = _to_int("value")

            if raw_type == "bool":
                vtype = "bool"
                cur_val: Any = bool(cur_v) if cur_v is not None else False
                def_val: Any = bool(def_v) if def_v is not None else False
                min_f: Optional[float] = None
                max_f: Optional[float] = None
                step_f: Optional[float] = None
            elif raw_type in ("menu", "intmenu"):
                vtype = "enum"
                cur_val = cur_v if cur_v is not None else (def_v or 0)
                def_val = def_v
                min_f = float(min_v) if min_v is not None else None
                max_f = float(max_v) if max_v is not None else None
                step_f = 1.0
            elif raw_type in ("int", "int64"):
                vtype = "int"
                cur_val = cur_v if cur_v is not None else (def_v or 0)
                def_val = def_v
                min_f = float(min_v) if min_v is not None else None
                max_f = float(max_v) if max_v is not None else None
                step_f = float(step_v) if step_v is not None else 1.0
            elif raw_type == "button":
                current = None
                continue
            else:
                vtype = "string"
                cur_val = attrs.get("value", "")
                def_val = attrs.get("default", "")
                min_f = None
                max_f = None
                step_f = None

            desc_note = "V4L2 hardware control"
            if inactive:
                desc_note += " (inactive — disable parent auto control to unlock)"

            current = ParamDescriptor(
                name=name,
                source="v4l2",
                value_type=vtype,
                current_value=cur_val,
                default_value=def_val,
                min_value=min_f,
                max_value=max_f,
                step=step_f,
                description=desc_note,
                read_only=read_only,
                inactive=inactive,
                category=categorize_parameter(name),
            )
            continue

        if current is not None and current.value_type == "enum":
            m_menu = _MENU_ITEM_RE.match(line)
            if m_menu:
                current.choices[int(m_menu.group(1))] = m_menu.group(2)

    if current is not None:
        controls.append(current)

    return controls


def list_v4l2_controls(device_path: str) -> List[ParamDescriptor]:
    if not device_path:
        return []
    rc, out, _ = _run_v4l2(["-d", device_path, "--list-ctrls-menus"])
    if rc != 0 and not out:
        return []
    return parse_ctrls_menus(out)


def get_v4l2_control(device_path: str, name: str, value_type: str = "int") -> Tuple[bool, Any, str]:
    rc, out, err = _run_v4l2(["-d", device_path, "--get-ctrl", name])
    if rc != 0:
        return False, None, (err or out).strip() or f"v4l2-ctl --get-ctrl {name} failed"
    # Output format: "brightness: 0"
    if ":" not in out:
        return False, None, f"Unexpected output: {out.strip()}"
    raw = out.strip().split(":", 1)[1].strip()
    if value_type == "bool":
        return True, raw in ("1", "true", "True"), ""
    if value_type in ("int", "enum"):
        try:
            # Handle trailing text if any
            token = raw.split()[0]
            return True, int(token, 0), ""
        except ValueError:
            return False, None, f"Non-integer value: {raw}"
    return True, raw, ""


def get_v4l2_controls_batch(
    device_path: str,
    names_and_types: Dict[str, str],
) -> Dict[str, Tuple[bool, Any, str]]:
    if not names_and_types:
        return {}
    rc, out, err = _run_v4l2(
        ["-d", device_path, "--get-ctrl", ",".join(names_and_types.keys())]
    )
    results: Dict[str, Tuple[bool, Any, str]] = {}
    if rc == 0 and out.strip():
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k not in names_and_types:
                continue
            vtype = names_and_types[k]
            if vtype == "bool":
                results[k] = (True, v in ("1", "true", "True"), "")
            elif vtype in ("int", "enum"):
                try:
                    results[k] = (True, int(v.split()[0], 0), "")
                except ValueError:
                    results[k] = (False, None, f"Non-integer value: {v}")
            else:
                results[k] = (True, v, "")
    # Fill any missing individually so partial hardware errors don't hide others
    for name, vtype in names_and_types.items():
        if name not in results:
            ok, val, msg = get_v4l2_control(device_path, name, vtype)
            results[name] = (ok, val, msg or err.strip())
    return results


def set_v4l2_control(device_path: str, name: str, value: Any) -> Tuple[bool, str]:
    if isinstance(value, bool):
        wire = "1" if value else "0"
    else:
        wire = str(int(round(value))) if isinstance(value, float) else str(value)
    rc, out, err = _run_v4l2(["-d", device_path, "--set-ctrl", f"{name}={wire}"])
    if rc != 0:
        return False, (err or out).strip() or f"Failed to set {name}={wire}"
    return True, ""
