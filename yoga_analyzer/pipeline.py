"""End-to-end Phase 1 pipeline and stage runners."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from yoga_analyzer.analysis.measurements import PoseMeasurementReport, analyze_landmarks
from yoga_analyzer.config import DEFAULT_MIN_VISIBILITY, DEFAULT_SAMPLE_FPS
from yoga_analyzer.llm.evaluator import evaluate_pose
from yoga_analyzer.pose.estimator import PoseEstimator
from yoga_analyzer.pose.landmarks import FrameLandmarks
from yoga_analyzer.video.processor import iter_sampled_frames, probe_video

logger = logging.getLogger(__name__)

Stage = Literal["landmarks", "measurements", "llm", "full"]


@dataclass
class PipelineResult:
    stage: str
    pose: str
    video: dict[str, Any] | None
    landmarks: list[dict[str, Any]]
    measurements: dict[str, Any] | None
    evaluation: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "pose": self.pose,
            "video": self.video,
            "landmarks": self.landmarks,
            "measurements": self.measurements,
            "evaluation": self.evaluation,
        }


def run_pipeline(
    pose_name: str,
    video_path: str | Path | None = None,
    measurements_path: str | Path | None = None,
    stage: Stage = "full",
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    model_name: str = "lite",
    output_dir: str | Path | None = None,
) -> PipelineResult:
    pose_name = pose_name.strip()
    if not pose_name:
        raise ValueError("A yoga pose name is required, for example: --pose 'Warrior II'")

    video_info: dict[str, Any] | None = None
    landmark_frames: list[FrameLandmarks] = []
    sampled_count = 0
    report: PoseMeasurementReport | None = None
    evaluation: dict[str, Any] | None = None

    if stage in {"landmarks", "measurements", "full"}:
        if video_path is None:
            raise ValueError(f"Stage '{stage}' requires --video")
        info = probe_video(video_path)
        video_info = {
            "path": info.path,
            "fps": round(info.fps, 2),
            "frame_count": info.frame_count,
            "width": info.width,
            "height": info.height,
            "duration_sec": round(info.duration_sec, 2),
            "sample_fps": sample_fps,
        }
        frames = list(iter_sampled_frames(video_path, sample_fps=sample_fps, info=info))
        sampled_count = len(frames)
        with PoseEstimator(model_name=model_name) as estimator:
            landmark_frames = estimator.detect_frames(frames)
        if not landmark_frames:
            logger.warning("No person was detected in the sampled frames")

    if stage in {"measurements", "full"}:
        report = analyze_landmarks(
            pose_name,
            landmark_frames,
            frames_sampled=sampled_count,
            min_visibility=min_visibility,
        )

    if stage == "llm":
        if measurements_path is None:
            raise ValueError("Stage 'llm' requires --measurements pointing to a JSON file")
        report = _load_measurement_report(pose_name, measurements_path)

    if stage in {"llm", "full"} and report is not None:
        if not report.observations:
            logger.warning("Skipping LLM evaluation because measurements are empty")
        else:
            evaluation = evaluate_pose(pose_name, report.to_dict())

    result = PipelineResult(
        stage=stage,
        pose=pose_name,
        video=video_info,
        landmarks=[frame.to_dict() for frame in landmark_frames],
        measurements=report.to_dict() if report else None,
        evaluation=evaluation,
    )
    if output_dir:
        _write_outputs(Path(output_dir), result)
    return result


def format_result(result: PipelineResult) -> str:
    lines = [
        f"Pose: {result.pose}",
        f"Stage: {result.stage}",
    ]
    if result.video:
        lines.extend(
            [
                "",
                "=== Video ===",
                f"File: {result.video['path']}",
                (
                    f"{result.video['width']}x{result.video['height']}  "
                    f"{result.video['fps']} fps  "
                    f"{result.video['duration_sec']}s"
                ),
                f"Sample rate: {result.video['sample_fps']} fps",
            ]
        )

    lines.extend(["", "=== Detected landmarks ==="])
    if not result.landmarks:
        lines.append("No landmarks detected.")
    else:
        lines.append(f"Frames with a person: {len(result.landmarks)}")
        representative = max(result.landmarks, key=lambda item: item.get("mean_visibility", 0))
        lines.append(
            f"Representative frame {representative['frame_index']} "
            f"(visibility {representative['mean_visibility']})"
        )
        for name, point in representative.get("landmarks", {}).items():
            lines.append(
                f"  {name:20s} x={point['x']:.3f} y={point['y']:.3f} "
                f"z={point['z']:.3f} vis={point['visibility']:.2f}"
            )

    if result.measurements:
        lines.extend(["", "=== Calculated pose measurements ==="])
        observations = result.measurements.get("observations", {})
        summary = observations.get("summary", {})
        angles = observations.get("joint_angles_median_deg", {})
        torso = observations.get("torso_median", {})
        symmetry = observations.get("symmetry_median", {})
        relative = observations.get("relative_positions", {})
        if summary:
            lines.append("Summary:")
            for name, value in summary.items():
                lines.append(f"  {name:28s} {value}")
        lines.append("Joint angles (median, degrees):")
        for name, value in angles.items():
            lines.append(f"  {name:20s} {value}")
        lines.append("Torso:")
        for name, value in torso.items():
            lines.append(f"  {name:28s} {value}")
        lines.append("Symmetry:")
        for name, value in symmetry.items():
            lines.append(f"  {name:28s} {value}")
        lines.append("Relative positions:")
        for name, value in relative.items():
            lines.append(f"  {name:28s} {value}")

    if result.evaluation:
        lines.extend(["", "=== LLM evaluation ==="])
        lines.append(result.evaluation.get("overall_assessment", "").strip())
        issues = result.evaluation.get("detected_issues") or []
        if issues:
            lines.extend(["", "Detected issues:"])
            for issue in issues:
                if isinstance(issue, dict):
                    lines.append(
                        f"  - [{issue.get('severity', 'n/a')}] {issue.get('issue', issue)}"
                    )
                else:
                    lines.append(f"  - {issue}")
        recs = result.evaluation.get("recommendations") or []
        if recs:
            lines.extend(["", "Recommended improvements:"])
            for rec in recs:
                if isinstance(rec, dict):
                    lines.append(f"  - {rec.get('correction', rec)}")
                    if rec.get("why"):
                        lines.append(f"    why: {rec['why']}")
                else:
                    lines.append(f"  - {rec}")
        disclaimer = result.evaluation.get("disclaimer")
        if disclaimer:
            lines.extend(["", disclaimer])

    return "\n".join(lines) + "\n"


def _load_measurement_report(pose_name: str, path: str | Path) -> PoseMeasurementReport:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "pose" not in raw:
        raw["pose"] = pose_name
    return PoseMeasurementReport(
        pose=raw.get("pose", pose_name),
        frames_analyzed=raw.get("frames_analyzed", 0),
        frames_with_person=raw.get("frames_with_person", 0),
        representative_frame_index=raw.get("representative_frame_index"),
        observations=raw.get("observations", raw),
        notes=raw.get("notes", []),
    )


def _write_outputs(output_dir: Path, result: PipelineResult) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "result.json").write_text(
        json.dumps(result.to_dict(), indent=2),
        encoding="utf-8",
    )
    if result.landmarks:
        (output_dir / "landmarks.json").write_text(
            json.dumps(result.landmarks, indent=2),
            encoding="utf-8",
        )
    if result.measurements:
        (output_dir / "measurements.json").write_text(
            json.dumps(result.measurements, indent=2),
            encoding="utf-8",
        )
    if result.evaluation:
        (output_dir / "evaluation.json").write_text(
            json.dumps(result.evaluation, indent=2),
            encoding="utf-8",
        )
    logger.info("Wrote outputs to %s", output_dir)
