"""Open and sample frames from a local video file."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from yoga_analyzer.config import DEFAULT_SAMPLE_FPS

logger = logging.getLogger(__name__)


class VideoError(Exception):
    """Raised when a video cannot be opened or read."""


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_sec: float


@dataclass(frozen=True)
class VideoFrame:
    index: int
    timestamp_ms: int
    image_bgr: np.ndarray


def probe_video(video_path: str | Path) -> VideoInfo:
    path = Path(video_path)
    if not path.is_file():
        raise VideoError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"Unable to open video: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or width <= 0 or height <= 0:
            raise VideoError(
                f"Video metadata looks invalid (fps={fps}, size={width}x{height}): {path}"
            )
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        info = VideoInfo(
            path=str(path.resolve()),
            fps=fps,
            frame_count=frame_count,
            width=width,
            height=height,
            duration_sec=duration_sec,
        )
        logger.info(
            "Opened video %s (%dx%d, %.2f fps, %d frames, %.1fs)",
            path.name,
            width,
            height,
            fps,
            frame_count,
            duration_sec,
        )
        return info
    finally:
        cap.release()


def iter_sampled_frames(
    video_path: str | Path,
    sample_fps: float = DEFAULT_SAMPLE_FPS,
    info: VideoInfo | None = None,
) -> Iterator[VideoFrame]:
    """Yield BGR frames at approximately ``sample_fps``.

    Sampling is based on timestamps so variable-frame-rate videos still work.
    """
    info = info or probe_video(video_path)
    if sample_fps <= 0:
        raise VideoError("sample_fps must be greater than 0")

    interval_ms = 1000.0 / sample_fps
    cap = cv2.VideoCapture(info.path)
    if not cap.isOpened():
        raise VideoError(f"Unable to open video: {info.path}")

    next_sample_ms = 0.0
    last_emitted_ms = -1
    emitted = 0
    read_count = 0

    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if image is None or image.size == 0:
                logger.warning("Skipping empty frame at index %d", read_count)
                read_count += 1
                continue

            timestamp_ms = _frame_timestamp_ms(cap, read_count, info.fps)
            read_count += 1

            if timestamp_ms + 1e-6 < next_sample_ms:
                continue
            if timestamp_ms == last_emitted_ms:
                continue

            yield VideoFrame(index=read_count - 1, timestamp_ms=int(timestamp_ms), image_bgr=image)
            emitted += 1
            last_emitted_ms = timestamp_ms
            next_sample_ms += interval_ms
    finally:
        cap.release()

    if read_count == 0:
        raise VideoError(f"Video contained no readable frames: {info.path}")

    logger.info("Sampled %d/%d frames at ~%.1f fps", emitted, read_count, sample_fps)


def _frame_timestamp_ms(cap: cv2.VideoCapture, frame_index: int, fps: float) -> float:
    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
    if pos_msec > 0:
        return pos_msec
    return (frame_index / fps) * 1000.0
