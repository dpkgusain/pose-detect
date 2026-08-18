import json
from pathlib import Path

from yoga_analyzer.cli import build_parser
from yoga_analyzer.pipeline import PipelineResult, format_result


def test_cli_help_lists_stages() -> None:
    help_text = build_parser().format_help()
    assert "--video" in help_text
    assert "--pose" in help_text
    assert "landmarks" in help_text
    assert "measurements" in help_text
    assert "llm" in help_text


def test_llm_stage_requires_api_key(monkeypatch) -> None:
    from yoga_analyzer.cli import main

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fixture = Path(__file__).parent / "fixtures" / "sample_measurements.json"
    code = main(
        [
            "--pose",
            "Warrior II",
            "--stage",
            "llm",
            "--measurements",
            str(fixture),
        ]
    )
    assert code == 1


def test_format_result_includes_core_sections() -> None:
    fixture = Path(__file__).parent / "fixtures" / "sample_measurements.json"
    measurements = json.loads(fixture.read_text(encoding="utf-8"))
    text = format_result(
        PipelineResult(
            stage="full",
            pose="Warrior II",
            video={"path": "sample.mp4", "fps": 30, "width": 640, "height": 480, "duration_sec": 4, "sample_fps": 5},
            landmarks=[],
            measurements=measurements,
            evaluation={
                "overall_assessment": "Front knee is near 90 degrees.",
                "detected_issues": [{"issue": "Slight torso lean", "severity": "low"}],
                "recommendations": [
                    {"correction": "Stack the front knee over the ankle", "why": "left_knee is 92"}
                ],
                "disclaimer": "This is a posture-analysis POC, not medical advice.",
            },
        )
    )
    assert "Detected landmarks" in text
    assert "Calculated pose measurements" in text
    assert "LLM evaluation" in text
    assert "Recommended improvements" in text
    assert "92.0" in text
