from contextlib import closing

import pytest

from core.video_processing import VideoInfo, inspect_video, sample_frames, sampling_count
from services.demo_service import VIDEO, SCHEMATIC_SIZE
from utils.configuration import load_settings


def test_real_frame_sampling():
    limits = load_settings().limits
    media = VIDEO.read_bytes()
    info = inspect_video(media, ".mp4", limits)
    assert (info.width, info.height) == SCHEMATIC_SIZE
    assert info.duration == pytest.approx(20.)
    with closing(sample_frames(media, ".mp4", limits, info, 5)) as samples:
        frames = list(samples)
    assert [item[1] for item in frames] == [0, 5, 10, 15]
    assert [item[0] for item in frames] == [0, 50, 100, 150]
    assert all(item[2].mode == "RGB" for item in frames)
    assert frames[0][2].tobytes() != frames[1][2].tobytes()


def test_limits_and_corrupted_videos():
    limits = load_settings().limits
    with pytest.raises(ValueError, match="could not be opened"):
        inspect_video(b"invalid mp4", ".mp4", limits)
    with pytest.raises(ValueError, match="Choose an MP4"):
        inspect_video(b"invalid", ".exe", limits)
    with pytest.raises(ValueError, match="Increase the sampling"):
        next(sample_frames(b"unused", ".mp4", limits, VideoInfo(30, 12000, 10, 10), 1))


def test_frame_count_caps_to_distinct_frames():
    info = VideoInfo(.5, 4, 10, 10)
    assert sampling_count(info, .25) == 4
    with pytest.raises(ValueError, match="positive"):
        sampling_count(info, float("nan"))
