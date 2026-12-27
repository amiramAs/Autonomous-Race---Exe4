"""Lightweight host WiFi SSID detection and car-preset display helpers for real-car telemetry."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml

_NETSH_SSID_RE = re.compile(r"^\s*SSID\s*:\s*(.+?)\s*$", re.IGNORECASE)


def parse_netsh_ssid(output: str) -> str | None:
    """Extract connected WiFi SSID from `netsh wlan show interfaces` output (ignoring BSSID)."""
    for line in output.splitlines():
        m = _NETSH_SSID_RE.match(line)
        if m:
            val = m.group(1).strip()
            if val:
                return val
    return None


def get_connected_wifi_ssid(timeout_s: float = 1.5) -> str | None:
    """Best-effort detection of the host's currently connected WiFi network SSID (never raises)."""
    try:
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                timeout=timeout_s,
                creationflags=creationflags,
            )
            if proc.returncode != 0 or not proc.stdout:
                return None
            try:
                text = proc.stdout.decode("utf-8")
            except UnicodeDecodeError:
                text = proc.stdout.decode("mbcs", errors="replace")
            return parse_netsh_ssid(text)

        if sys.platform == "darwin":
            proc = subprocess.run(
                ["networksetup", "-getairportnetwork", "en0"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if proc.returncode == 0 and ":" in proc.stdout:
                val = proc.stdout.split(":", 1)[1].strip()
                return val or None
            return None

        # Linux fallback (iwgetid, then nmcli)
        for cmd in (["iwgetid", "-r"], ["nmcli", "-t", "-f", "active,ssid", "dev", "wifi"]):
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                if proc.returncode != 0:
                    continue
                if cmd[0] == "iwgetid":
                    val = proc.stdout.strip()
                    if val:
                        return val
                else:
                    for line in proc.stdout.splitlines():
                        if line.startswith("yes:"):
                            val = line.split(":", 1)[1].strip()
                            if val:
                                return val
            except FileNotFoundError:
                continue
    except Exception:
        return None
    return None


def extract_wifi_last4(ssid: str | None) -> str | None:
    """Return the last 4 characters/digits of a WiFi SSID, or None if unavailable."""
    if not ssid:
        return None
    cleaned = ssid.strip()
    if not cleaned:
        return None
    return cleaned[-4:] if len(cleaned) >= 4 else cleaned


def car_preset_display_name(car_config_path: str | Path | None) -> str | None:
    """Convert a car calibration YAML path to a clean human-readable car name."""
    if not car_config_path:
        return None
    stem = Path(car_config_path).stem.strip()
    if not stem:
        return None
    if stem.lower() == "car_calibration":
        return "Default"
    return stem


def _read_yaml_wifi_ssid(yaml_path: Path) -> str:
    """Read network.wifi_ssid from a car calibration YAML file (empty string on error/missing)."""
    try:
        with yaml_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            return ""
        net = data.get("network") or {}
        if not isinstance(net, dict):
            return ""
        return str(net.get("wifi_ssid") or "").strip()
    except Exception:
        return ""


def match_car_config_by_wifi(
    ssid: str | None,
    cars_dir: str | Path = Path("configs/cars"),
    default_config_path: str | Path = Path("configs/car_calibration.yaml"),
) -> tuple[Path, bool]:
    """Match a connected WiFi SSID to a car preset YAML, falling back to default for unknown cars.

    Matching priority:
    1. Exact case-insensitive match on `network.wifi_ssid`.
    2. Suffix case-insensitive match when `network.wifi_ssid` has >= 4 chars (supports storing just the last 4 digits).
    3. Fallback to `default_config_path` with matched=False.
    """
    default_path = Path(default_config_path)
    cleaned = (ssid or "").strip()
    if not cleaned:
        return default_path, False

    cars_path = Path(cars_dir)
    if not cars_path.exists():
        return default_path, False

    target_lower = cleaned.lower()
    suffix_match: Path | None = None

    for yaml_path in sorted(cars_path.glob("*.yaml")):
        cfg_ssid = _read_yaml_wifi_ssid(yaml_path)
        if not cfg_ssid:
            continue
        cfg_lower = cfg_ssid.lower()
        if cfg_lower == target_lower:
            return yaml_path, True
        if suffix_match is None and len(cfg_lower) >= 4 and target_lower.endswith(cfg_lower):
            suffix_match = yaml_path

    if suffix_match is not None:
        return suffix_match, True
    return default_path, False
