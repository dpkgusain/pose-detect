"""Landmark names and serializable containers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# MediaPipe Pose 33-landmark layout (index order is part of the model contract).
BODY_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)

# Used to decide whether a frame is usable even if feet are off-screen.
CORE_LANDMARKS: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)

# Landmarks most useful for yoga posture review.
PRIMARY_LANDMARKS: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)


@dataclass(frozen=True)
class LandmarkPoint:
    name: str
    x: float
    y: float
    z: float
    visibility: float
    presence: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameLandmarks:
    frame_index: int
    timestamp_ms: int
    landmarks: dict[str, LandmarkPoint] = field(default_factory=dict)
    world_landmarks: dict[str, LandmarkPoint] = field(default_factory=dict)

    def landmark_confidence(self, name: str) -> float:
        point = self.landmarks.get(name)
        if point is None:
            return 0.0
        return max(point.visibility, point.presence)

    def mean_visibility(self, names: tuple[str, ...] = CORE_LANDMARKS) -> float:
        values = [self.landmark_confidence(name) for name in names if name in self.landmarks]
        return sum(values) / len(values) if values else 0.0

    def to_dict(self, primary_only: bool = True) -> dict[str, Any]:
        names = PRIMARY_LANDMARKS if primary_only else BODY_LANDMARK_NAMES
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "mean_visibility": round(self.mean_visibility(), 3),
            "landmarks": {
                name: self.landmarks[name].to_dict()
                for name in names
                if name in self.landmarks
            },
            "world_landmarks": {
                name: self.world_landmarks[name].to_dict()
                for name in names
                if name in self.world_landmarks
            },
        }
