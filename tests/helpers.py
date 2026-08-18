"""Shared test helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from yoga_analyzer.pose.landmarks import BODY_LANDMARK_NAMES, FrameLandmarks, LandmarkPoint


def write_dummy_video(path: Path, frames: int = 12, width: int = 80, height: int = 60, fps: int = 6) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create test video at {path}")
    for index in range(frames):
        image = np.full((height, width, 3), (index * 18) % 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (width - 10, height - 10), (0, 255, 0), 2)
        writer.write(image)
    writer.release()
    return path


def point(name: str, x: float, y: float, z: float = 0.0, visibility: float = 0.95) -> LandmarkPoint:
    return LandmarkPoint(name=name, x=x, y=y, z=z, visibility=visibility, presence=visibility)


def warrior_ii_frame(frame_index: int = 0) -> FrameLandmarks:
    """Front-view-ish Warrior II: bent left knee, straight right knee, arms level."""
    coords = {
        "nose": (0.50, 0.18, -0.05),
        "left_shoulder": (0.34, 0.30, 0.0),
        "right_shoulder": (0.66, 0.30, 0.0),
        "left_elbow": (0.18, 0.30, 0.0),
        "right_elbow": (0.82, 0.30, 0.0),
        "left_wrist": (0.05, 0.30, 0.0),
        "right_wrist": (0.95, 0.30, 0.0),
        "left_hip": (0.42, 0.50, 0.0),
        "right_hip": (0.58, 0.50, 0.0),
        "left_knee": (0.20, 0.56, 0.0),
        "right_knee": (0.74, 0.70, 0.0),
        "left_ankle": (0.20, 0.90, 0.0),
        "right_ankle": (0.90, 0.90, 0.0),
        "left_heel": (0.18, 0.92, 0.02),
        "right_heel": (0.92, 0.92, 0.02),
        "left_foot_index": (0.14, 0.91, -0.02),
        "right_foot_index": (0.96, 0.91, -0.02),
    }
    landmarks: dict[str, LandmarkPoint] = {}
    for name in BODY_LANDMARK_NAMES:
        if name in coords:
            x, y, z = coords[name]
            landmarks[name] = point(name, x, y, z)
        else:
            landmarks[name] = point(name, 0.5, 0.2, 0.0, visibility=0.2)
    return FrameLandmarks(
        frame_index=frame_index,
        timestamp_ms=frame_index * 200,
        landmarks=landmarks,
        world_landmarks=landmarks,
    )
