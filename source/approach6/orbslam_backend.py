from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class ORBTrackResult:
    timestamp_s: float
    pose_tcw: np.ndarray | None
    tracking_state: int | None
    tracking_label: str
    is_tracking: bool


def _coerce_pose(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :4] = arr
        return out
    if arr.size == 16:
        return arr.reshape(4, 4)
    if arr.size == 12:
        out = np.eye(4, dtype=np.float32)
        out[:3, :4] = arr.reshape(3, 4)
        return out
    return None


def _tracking_state_label(state: int | None) -> str:
    mapping = {
        0: "SYSTEM_NOT_READY",
        1: "NO_IMAGES_YET",
        2: "NOT_INITIALIZED",
        3: "OK",
        4: "LOST",
    }
    if state is None:
        return "UNKNOWN"
    return mapping.get(int(state), f"STATE_{int(state)}")


class ORBSLAM3Backend:
    """
    Thin adapter over common ORB-SLAM3 Python bindings.

    Supported module names:
      - orbslam3
      - pyorbslam3
    """

    def __init__(
        self,
        vocab_path: Path,
        settings_path: Path,
        use_viewer: bool = False,
        strict: bool = True,
    ):
        self.vocab_path = Path(vocab_path)
        self.settings_path = Path(settings_path)
        self.use_viewer = use_viewer
        self.strict = strict

        self.module_name: str | None = None
        self._module: Any = None
        self._system: Any = None
        self._frame_idx = 0

        self._load_module()
        self._init_system()

    def _load_module(self) -> None:
        last_err: Exception | None = None
        for name in ("orbslam3", "pyorbslam3"):
            try:
                self._module = import_module(name)
                self.module_name = name
                return
            except Exception as exc:
                last_err = exc
        if self.strict:
            raise RuntimeError(
                "ORB-SLAM3 Python binding not found. Install `orbslam3`/`pyorbslam3` "
                "in your run environment."
            ) from last_err

    def _sensor_monocular(self) -> Any:
        if self._module is None:
            return None
        sensor = getattr(self._module, "Sensor", None)
        if sensor is not None:
            if hasattr(sensor, "MONOCULAR"):
                return sensor.MONOCULAR
            if hasattr(sensor, "Monocular"):
                return sensor.Monocular
        if hasattr(self._module, "MONOCULAR"):
            return getattr(self._module, "MONOCULAR")
        return None

    def _init_system(self) -> None:
        if self._module is None:
            return
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"ORB vocabulary not found: {self.vocab_path}")
        if not self.settings_path.exists():
            raise FileNotFoundError(f"ORB settings not found: {self.settings_path}")

        sensor = self._sensor_monocular()
        System = getattr(self._module, "System", None)
        if System is None:
            raise RuntimeError("Binding does not expose `System` class.")

        self._system = None
        init_err: Exception | None = None

        candidates = [
            (str(self.vocab_path), str(self.settings_path), sensor, self.use_viewer),
            (str(self.vocab_path), str(self.settings_path), sensor),
            (str(self.vocab_path), str(self.settings_path)),
        ]
        for args in candidates:
            try:
                self._system = System(*args)
                break
            except Exception as exc:
                init_err = exc
        if self._system is None:
            raise RuntimeError("Failed to initialize ORB-SLAM3 `System`.") from init_err

        if hasattr(self._system, "set_use_viewer"):
            try:
                self._system.set_use_viewer(bool(self.use_viewer))
            except Exception:
                pass

        if hasattr(self._system, "initialize"):
            self._system.initialize()
        elif hasattr(self._system, "Initialize"):
            self._system.Initialize()
        elif hasattr(self._system, "startup"):
            self._system.startup()

    def reset(self) -> None:
        if self._system is None:
            return
        if hasattr(self._system, "reset"):
            self._system.reset()
        elif hasattr(self._system, "Reset"):
            self._system.Reset()
        self._frame_idx = 0

    def shutdown(self) -> None:
        if self._system is None:
            return
        if hasattr(self._system, "shutdown"):
            self._system.shutdown()
        elif hasattr(self._system, "Shutdown"):
            self._system.Shutdown()

    def _track_pose(self, rgb: np.ndarray, timestamp_s: float) -> np.ndarray | None:
        if self._system is None:
            return None
        track_calls = (
            "track_monocular",
            "TrackMonocular",
            "process_image_mono",
            "ProcessImageMono",
        )
        last_err: Exception | None = None
        for name in track_calls:
            if not hasattr(self._system, name):
                continue
            fn = getattr(self._system, name)
            try:
                return _coerce_pose(fn(rgb, float(timestamp_s)))
            except Exception as exc:
                last_err = exc
        if self.strict:
            raise RuntimeError("ORB-SLAM3 binding track call failed.") from last_err
        return None

    def _tracking_state(self) -> int | None:
        if self._system is None:
            return None
        for name in ("get_tracking_state", "GetTrackingState", "tracking_state"):
            if hasattr(self._system, name):
                value = getattr(self._system, name)
                if callable(value):
                    try:
                        return int(value())
                    except Exception:
                        continue
                try:
                    return int(value)
                except Exception:
                    continue
        return None

    def track(self, bgr_img: np.ndarray, timestamp_s: float) -> ORBTrackResult:
        self._frame_idx += 1
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pose = self._track_pose(rgb, timestamp_s)
        state = self._tracking_state()
        label = _tracking_state_label(state)
        # In ORB-SLAM3 C++ enums, state=3 means "OK".
        is_tracking = (state == 3) if state is not None else (pose is not None)
        return ORBTrackResult(
            timestamp_s=float(timestamp_s),
            pose_tcw=pose,
            tracking_state=state,
            tracking_label=label,
            is_tracking=bool(is_tracking),
        )

