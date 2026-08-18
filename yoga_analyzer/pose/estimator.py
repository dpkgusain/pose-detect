"""MediaPipe Pose landmark extraction."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

from yoga_analyzer.config import DEFAULT_MODEL_NAME, MODELS_DIR, POSE_MODEL_URLS
from yoga_analyzer.pose.landmarks import BODY_LANDMARK_NAMES, FrameLandmarks, LandmarkPoint
from yoga_analyzer.video.processor import VideoFrame

logger = logging.getLogger(__name__)


class PoseEstimatorError(Exception):
    """Raised when the pose model cannot be prepared or used."""


def ensure_pose_model(model_name: str = DEFAULT_MODEL_NAME) -> Path:
    if model_name not in POSE_MODEL_URLS:
        raise PoseEstimatorError(
            f"Unknown pose model '{model_name}'. Choose from: {', '.join(POSE_MODEL_URLS)}"
        )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / f"pose_landmarker_{model_name}.task"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    url = POSE_MODEL_URLS[model_name]
    logger.info("Downloading MediaPipe pose model '%s' to %s", model_name, dest)
    tmp = dest.with_suffix(".task.download")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise PoseEstimatorError(
            f"Failed to download pose model from {url}. "
            "Place the .task file in the models/ directory and retry."
        ) from exc
    return dest


class PoseEstimator:
    """Detect one person's pose landmarks on sampled video frames."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = ensure_pose_model(model_name)
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = PoseLandmarker.create_from_options(options)
        logger.info("Loaded pose landmarker (%s) from %s", model_name, model_path)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> PoseEstimator:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def detect_frame(self, frame: VideoFrame) -> FrameLandmarks | None:
        rgb = cv2.cvtColor(frame.image_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, frame.timestamp_ms)
        if not result.pose_landmarks:
            return None
        return FrameLandmarks(
            frame_index=frame.index,
            timestamp_ms=frame.timestamp_ms,
            landmarks=_pack_landmarks(result.pose_landmarks[0]),
            world_landmarks=_pack_landmarks(result.pose_world_landmarks[0])
            if result.pose_world_landmarks
            else {},
        )

    def detect_frames(self, frames: Iterable[VideoFrame]) -> list[FrameLandmarks]:
        detected: list[FrameLandmarks] = []
        seen = 0
        last_ts = -1
        for frame in frames:
            seen += 1
            # MediaPipe VIDEO mode requires strictly increasing timestamps.
            timestamp_ms = frame.timestamp_ms
            if timestamp_ms <= last_ts:
                timestamp_ms = last_ts + 1
            if timestamp_ms != frame.timestamp_ms:
                frame = VideoFrame(
                    index=frame.index,
                    timestamp_ms=timestamp_ms,
                    image_bgr=frame.image_bgr,
                )
            last_ts = timestamp_ms
            result = self.detect_frame(frame)
            if result is not None:
                detected.append(result)
        logger.info("Detected a person in %d/%d sampled frames", len(detected), seen)
        return detected


def _pack_landmarks(points: list[object]) -> dict[str, LandmarkPoint]:
    packed: dict[str, LandmarkPoint] = {}
    for index, point in enumerate(points):
        if index >= len(BODY_LANDMARK_NAMES):
            break
        name = BODY_LANDMARK_NAMES[index]
        packed[name] = LandmarkPoint(
            name=name,
            x=float(getattr(point, "x", 0.0) or 0.0),
            y=float(getattr(point, "y", 0.0) or 0.0),
            z=float(getattr(point, "z", 0.0) or 0.0),
            visibility=float(getattr(point, "visibility", None) or 0.0),
            presence=float(getattr(point, "presence", None) or 0.0),
        )
    return packed
