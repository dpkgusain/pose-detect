"""Convert landmarks into human-readable pose measurements."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from typing import Any

from yoga_analyzer.analysis.geometry import (
    angle_degrees,
    distance,
    horizontal_tilt_degrees,
    midpoint,
    vector_angle_from_vertical,
)
from yoga_analyzer.config import DEFAULT_MIN_VISIBILITY
from yoga_analyzer.pose.landmarks import FrameLandmarks

JOINT_CHAINS: dict[str, tuple[str, str, str]] = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
    "left_ankle": ("left_knee", "left_ankle", "left_foot_index"),
    "right_ankle": ("right_knee", "right_ankle", "right_foot_index"),
}


@dataclass
class FrameMeasurements:
    frame_index: int
    timestamp_ms: int
    mean_visibility: float
    joint_angles: dict[str, float | None]
    torso: dict[str, float | None]
    relative_positions: dict[str, Any]
    symmetry: dict[str, float | None]


@dataclass
class PoseMeasurementReport:
    pose: str
    frames_analyzed: int
    frames_with_person: int
    representative_frame_index: int | None
    observations: dict[str, Any] = field(default_factory=dict)
    frame_measurements: list[FrameMeasurements] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self, include_frames: bool = False) -> dict[str, Any]:
        payload = {
            "pose": self.pose,
            "frames_analyzed": self.frames_analyzed,
            "frames_with_person": self.frames_with_person,
            "representative_frame_index": self.representative_frame_index,
            "observations": self.observations,
            "notes": self.notes,
        }
        if include_frames:
            payload["frame_measurements"] = [asdict(item) for item in self.frame_measurements]
        return payload


def analyze_landmarks(
    pose_name: str,
    frames: list[FrameLandmarks],
    frames_sampled: int | None = None,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> PoseMeasurementReport:
    usable = [frame for frame in frames if frame.mean_visibility() >= min_visibility]
    measured = [measure_frame(frame, min_visibility) for frame in usable]
    sampled = frames_sampled if frames_sampled is not None else len(frames)

    notes = [
        "Joint angles are in degrees: 180 is a straight joint, 90 is a right angle.",
        "Coordinates are normalized (x/y in 0-1 of the frame). y increases downward.",
        "World-landmark 3D points are preferred for joint angles when available.",
        "Shoulder/hip line degrees are measured left-to-right on screen; 0 is level.",
        "This is posture analysis for a POC, not medical or injury-prevention advice.",
    ]
    if not measured:
        notes.append("No frames met the visibility threshold, so measurements are empty.")
        return PoseMeasurementReport(
            pose=pose_name,
            frames_analyzed=sampled,
            frames_with_person=len(frames),
            representative_frame_index=None,
            observations={},
            frame_measurements=[],
            notes=notes,
        )

    representative = max(usable, key=lambda frame: frame.mean_visibility())
    observations = _aggregate(measured)
    observations["representative_frame"] = measure_frame(representative, min_visibility).joint_angles
    return PoseMeasurementReport(
        pose=pose_name,
        frames_analyzed=sampled,
        frames_with_person=len(frames),
        representative_frame_index=representative.frame_index,
        observations=observations,
        frame_measurements=measured,
        notes=notes,
    )


def measure_frame(
    frame: FrameLandmarks,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> FrameMeasurements:
    joint_angles = {
        name: _joint_angle(frame, *chain, min_visibility)
        for name, chain in JOINT_CHAINS.items()
    }
    torso = _torso_orientation(frame, min_visibility)
    relative = _relative_positions(frame, min_visibility, joint_angles)
    symmetry = _symmetry(frame, joint_angles, min_visibility)
    return FrameMeasurements(
        frame_index=frame.frame_index,
        timestamp_ms=frame.timestamp_ms,
        mean_visibility=round(frame.mean_visibility(), 3),
        joint_angles=_round_optional(joint_angles),
        torso=_round_optional(torso),
        relative_positions=relative,
        symmetry=_round_optional(symmetry),
    )


def _joint_angle(
    frame: FrameLandmarks,
    start: str,
    vertex: str,
    end: str,
    min_visibility: float,
) -> float | None:
    if not _visible(frame, (start, vertex, end), min_visibility):
        return None
    points = [_coords(frame, name, prefer_world=True) for name in (start, vertex, end)]
    if any(point is None for point in points):
        return None
    return angle_degrees(points[0], points[1], points[2])


def _torso_orientation(frame: FrameLandmarks, min_visibility: float) -> dict[str, float | None]:
    required = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if not _visible(frame, required, min_visibility):
        return {
            "tilt_from_vertical_deg": None,
            "shoulder_line_deg": None,
            "hip_line_deg": None,
        }

    left_shoulder = _coords(frame, "left_shoulder")
    right_shoulder = _coords(frame, "right_shoulder")
    left_hip = _coords(frame, "left_hip")
    right_hip = _coords(frame, "right_hip")
    mid_shoulder = midpoint(left_shoulder, right_shoulder)
    mid_hip = midpoint(left_hip, right_hip)
    return {
        "tilt_from_vertical_deg": vector_angle_from_vertical(mid_hip, mid_shoulder),
        "shoulder_line_deg": horizontal_tilt_degrees(left_shoulder, right_shoulder),
        "hip_line_deg": horizontal_tilt_degrees(left_hip, right_hip),
    }


def _relative_positions(
    frame: FrameLandmarks,
    min_visibility: float,
    joint_angles: dict[str, float | None],
) -> dict[str, Any]:
    left_knee = joint_angles.get("left_knee")
    right_knee = joint_angles.get("right_knee")
    front_leg = None
    if left_knee is not None and right_knee is not None:
        if abs(left_knee - right_knee) >= 8:
            front_leg = "left" if left_knee < right_knee else "right"

    stance_width = None
    if _visible(frame, ("left_ankle", "right_ankle"), min_visibility):
        stance_width = distance(
            _coords(frame, "left_ankle"),
            _coords(frame, "right_ankle"),
        )

    return {
        "front_leg_guess": front_leg,
        "stance_width_normalized": round(stance_width, 3) if stance_width is not None else None,
        "left_wrist_above_shoulder": _is_higher(frame, "left_wrist", "left_shoulder", min_visibility),
        "right_wrist_above_shoulder": _is_higher(frame, "right_wrist", "right_shoulder", min_visibility),
        "left_wrist_relative_x": _relative_x(frame, "left_wrist", "left_shoulder", min_visibility),
        "right_wrist_relative_x": _relative_x(frame, "right_wrist", "right_shoulder", min_visibility),
        "left_ankle_relative_x": _relative_x(frame, "left_ankle", "left_hip", min_visibility),
        "right_ankle_relative_x": _relative_x(frame, "right_ankle", "right_hip", min_visibility),
    }


def _symmetry(
    frame: FrameLandmarks,
    joint_angles: dict[str, float | None],
    min_visibility: float,
) -> dict[str, float | None]:
    return {
        "knee_angle_diff_deg": _abs_diff(joint_angles.get("left_knee"), joint_angles.get("right_knee")),
        "elbow_angle_diff_deg": _abs_diff(joint_angles.get("left_elbow"), joint_angles.get("right_elbow")),
        "shoulder_height_diff": _height_diff(frame, "left_shoulder", "right_shoulder", min_visibility),
        "hip_height_diff": _height_diff(frame, "left_hip", "right_hip", min_visibility),
        "wrist_height_diff": _height_diff(frame, "left_wrist", "right_wrist", min_visibility),
    }


def _aggregate(frames: list[FrameMeasurements]) -> dict[str, Any]:
    angle_keys = list(JOINT_CHAINS)
    torso_keys = ["tilt_from_vertical_deg", "shoulder_line_deg", "hip_line_deg"]
    symmetry_keys = [
        "knee_angle_diff_deg",
        "elbow_angle_diff_deg",
        "shoulder_height_diff",
        "hip_height_diff",
        "wrist_height_diff",
    ]

    observations: dict[str, Any] = {
        "joint_angles_median_deg": {
            key: _median([frame.joint_angles.get(key) for frame in frames])
            for key in angle_keys
        },
        "torso_median": {
            key: _median([frame.torso.get(key) for frame in frames])
            for key in torso_keys
        },
        "symmetry_median": {
            key: _median([frame.symmetry.get(key) for frame in frames])
            for key in symmetry_keys
        },
        "relative_positions": _majority_relative(frames),
        "stability": {
            "left_knee_angle_spread_deg": _spread([frame.joint_angles.get("left_knee") for frame in frames]),
            "right_knee_angle_spread_deg": _spread([frame.joint_angles.get("right_knee") for frame in frames]),
            "torso_tilt_spread_deg": _spread([frame.torso.get("tilt_from_vertical_deg") for frame in frames]),
        },
    }
    observations["summary"] = _summary(observations)
    return observations


def _summary(observations: dict[str, Any]) -> dict[str, Any]:
    angles = observations.get("joint_angles_median_deg", {})
    torso = observations.get("torso_median", {})
    relative = observations.get("relative_positions", {})
    front = relative.get("front_leg_guess")
    front_knee = None
    back_knee = None
    if front == "left":
        front_knee, back_knee = angles.get("left_knee"), angles.get("right_knee")
    elif front == "right":
        front_knee, back_knee = angles.get("right_knee"), angles.get("left_knee")
    return {
        "front_leg_guess": front,
        "front_knee_angle_deg": front_knee,
        "back_knee_angle_deg": back_knee,
        "torso_tilt_from_vertical_deg": torso.get("tilt_from_vertical_deg"),
        "left_elbow_angle_deg": angles.get("left_elbow"),
        "right_elbow_angle_deg": angles.get("right_elbow"),
    }


def _majority_relative(frames: list[FrameMeasurements]) -> dict[str, Any]:
    guesses = [frame.relative_positions.get("front_leg_guess") for frame in frames]
    guesses = [item for item in guesses if item]
    front_leg = None
    if guesses:
        front_leg = max(set(guesses), key=guesses.count)
    return {
        "front_leg_guess": front_leg,
        "stance_width_normalized": _median(
            [frame.relative_positions.get("stance_width_normalized") for frame in frames]
        ),
        "left_wrist_above_shoulder": _majority_bool(
            [frame.relative_positions.get("left_wrist_above_shoulder") for frame in frames]
        ),
        "right_wrist_above_shoulder": _majority_bool(
            [frame.relative_positions.get("right_wrist_above_shoulder") for frame in frames]
        ),
    }


def _coords(
    frame: FrameLandmarks,
    name: str,
    prefer_world: bool = False,
) -> tuple[float, float, float] | None:
    source = frame.world_landmarks if prefer_world and frame.world_landmarks else frame.landmarks
    point = source.get(name)
    if point is None:
        point = frame.landmarks.get(name)
    if point is None:
        return None
    return (point.x, point.y, point.z)


def _visible(frame: FrameLandmarks, names: tuple[str, ...], min_visibility: float) -> bool:
    for name in names:
        point = frame.landmarks.get(name)
        if point is None or frame.landmark_confidence(name) < min_visibility:
            return False
    return True


def _is_higher(
    frame: FrameLandmarks,
    upper: str,
    lower: str,
    min_visibility: float,
) -> bool | None:
    if not _visible(frame, (upper, lower), min_visibility):
        return None
    return frame.landmarks[upper].y < frame.landmarks[lower].y


def _relative_x(
    frame: FrameLandmarks,
    name: str,
    origin: str,
    min_visibility: float,
) -> float | None:
    if not _visible(frame, (name, origin), min_visibility):
        return None
    return round(frame.landmarks[name].x - frame.landmarks[origin].x, 3)


def _height_diff(
    frame: FrameLandmarks,
    left: str,
    right: str,
    min_visibility: float,
) -> float | None:
    if not _visible(frame, (left, right), min_visibility):
        return None
    return frame.landmarks[right].y - frame.landmarks[left].y


def _abs_diff(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return abs(left - right)


def _median(values: list[Any]) -> float | None:
    clean = [float(value) for value in values if isinstance(value, (int, float))]
    if not clean:
        return None
    return round(statistics.median(clean), 1)


def _spread(values: list[Any]) -> float | None:
    clean = [float(value) for value in values if isinstance(value, (int, float))]
    if len(clean) < 2:
        return 0.0 if clean else None
    return round(max(clean) - min(clean), 1)


def _majority_bool(values: list[Any]) -> bool | None:
    clean = [bool(value) for value in values if isinstance(value, bool)]
    if not clean:
        return None
    return clean.count(True) >= clean.count(False)


def _round_optional(mapping: dict[str, float | None]) -> dict[str, float | None]:
    rounded: dict[str, float | None] = {}
    for key, value in mapping.items():
        rounded[key] = round(value, 1) if isinstance(value, float) else None
    return rounded
