from pathlib import Path

import pytest

from tests.helpers import write_dummy_video
from yoga_analyzer.video.processor import VideoError, iter_sampled_frames, probe_video


def test_probe_and_sample_dummy_video(tmp_path: Path) -> None:
    video = write_dummy_video(tmp_path / "dummy.mp4", frames=12, fps=6)
    info = probe_video(video)
    assert info.width == 80
    assert info.height == 60
    assert info.frame_count == 12

    frames = list(iter_sampled_frames(video, sample_fps=3))
    assert 4 <= len(frames) <= 8
    assert frames[0].image_bgr.shape == (60, 80, 3)
    timestamps = [frame.timestamp_ms for frame in frames]
    assert timestamps == sorted(timestamps)


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(VideoError, match="not found"):
        probe_video(tmp_path / "missing.mp4")


def test_unreadable_file_raises(tmp_path: Path) -> None:
    junk = tmp_path / "not-a-video.mp4"
    junk.write_text("this is not a video", encoding="utf-8")
    with pytest.raises(VideoError):
        list(iter_sampled_frames(junk, sample_fps=2))
