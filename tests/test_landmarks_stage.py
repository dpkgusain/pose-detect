from pathlib import Path

from tests.helpers import write_dummy_video
from yoga_analyzer.pipeline import run_pipeline


def test_landmarks_stage_handles_video_with_no_person(tmp_path: Path) -> None:
    video = write_dummy_video(tmp_path / "empty_person.mp4", frames=10, fps=5)
    result = run_pipeline(
        pose_name="Warrior II",
        video_path=video,
        stage="landmarks",
        sample_fps=5,
    )
    assert result.video is not None
    assert result.landmarks == []
