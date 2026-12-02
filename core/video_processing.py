"""OpenCV sampling for files with valid constant-rate metadata."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frames: int
    width: int
    height: int

    @property
    def duration(self):
        return self.frames / self.fps


@contextmanager
def open_video(data, suffix, limits):
    if suffix.lower() not in {".mp4", ".avi", ".mov"}:
        raise ValueError("Choose an MP4, AVI or MOV video.")
    if not data or len(data) > limits["video_mb"] * 1024**2:
        raise ValueError("The video is empty or exceeds the upload limit.")
    with TemporaryDirectory(prefix="tablesense-") as temporary:
        path = Path(temporary) / ("source" + suffix.lower())
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("The video could not be opened. Try an H.264 MP4.")
            yield capture
        except cv2.error as error:
            raise ValueError("OpenCV could not decode this video.") from error
        finally:
            capture.release()


def inspect_video(data, suffix, limits):
    with open_video(data, suffix, limits) as capture:
        fps, frames, width, height = (
            capture.get(prop) for prop in (cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT,
                                          cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        if any(not isfinite(value) or value <= 0 for value in (fps, frames, width, height)):
            raise ValueError("Valid frame rate, frame count and resolution are required.")
        info = VideoInfo(fps, int(frames), int(width), int(height))
        if min(info.frames, info.width, info.height) < 1:
            raise ValueError("Video metadata is incomplete.")
        if info.duration > limits["video_seconds"] or info.width * info.height > limits["video_pixels"]:
            raise ValueError("The video exceeds the supported duration or resolution.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("The first frame could not be decoded. Try an H.264 MP4.")
        if frame.shape[:2] != (info.height, info.width):
            raise ValueError("Decoded frame dimensions disagree with the video metadata.")
        return info


def sampling_count(info, interval):
    if not isfinite(interval) or interval <= 0:
        raise ValueError("Sampling interval must be positive.")
    return min(info.frames, ceil(info.duration / interval))


def sample_frames(data, suffix, limits, info, interval):
    count = sampling_count(info, interval)
    if count > limits["sample_count"]:
        raise ValueError("Increase the sampling interval to stay within the frame limit.")
    step = interval * info.fps
    with open_video(data, suffix, limits) as capture:
        for number in range(count):
            # Sample at 0, interval, 2*interval… rounded down to a distinct frame.
            index = min(info.frames - 1, int(number * max(1, step)))
            if index and not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"The codec could not seek to frame {index}.")
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"Frame {index} could not be decoded. Try re-encoding the video.")
            if frame.shape[:2] != (info.height, info.width):
                raise ValueError(f"Frame {index} has an unexpected resolution.")
            yield index, index / info.fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
