"""Shared data models for the AI VOD Clipper."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class AspectRatio(str, Enum):
    """Supported output aspect ratios."""

    LANDSCAPE = "16:9"
    VERTICAL = "9:16"
    SQUARE = "1:1"

    @property
    def label(self) -> str:
        return {
            AspectRatio.LANDSCAPE: "16:9 (Landscape)",
            AspectRatio.VERTICAL: "9:16 (Vertical)",
            AspectRatio.SQUARE: "1:1 (Square)",
        }[self]


class VideoResolution(int, Enum):
    """Supported output heights."""

    FHD_1080P = 1080
    HD_720P = 720

    @property
    def label(self) -> str:
        return {
            VideoResolution.FHD_1080P: "1080p Full HD",
            VideoResolution.HD_720P: "720p HD",
        }[self]


@dataclass
class ClipConfig:
    """Every tunable used by detection, download and rendering."""

    aspect_ratio: AspectRatio = AspectRatio.VERTICAL
    resolution: VideoResolution = VideoResolution.FHD_1080P
    pre_roll_sec: int = 20
    post_roll_sec: int = 15
    bin_size_sec: int = 10
    rolling_window_bins: int = 6
    z_score_threshold: float = 3.2
    min_msgs_per_bin: int = 5
    max_clips: int = 5
    output_fps: int = 30

    def __post_init__(self) -> None:
        # Allow plain strings/ints to be passed in (handy for scripts and tests).
        if not isinstance(self.aspect_ratio, AspectRatio):
            self.aspect_ratio = AspectRatio(str(self.aspect_ratio))
        if not isinstance(self.resolution, VideoResolution):
            self.resolution = VideoResolution(int(self.resolution))

        self.pre_roll_sec = max(0, int(self.pre_roll_sec))
        self.post_roll_sec = max(0, int(self.post_roll_sec))
        self.bin_size_sec = max(1, int(self.bin_size_sec))
        self.rolling_window_bins = max(2, int(self.rolling_window_bins))
        self.z_score_threshold = float(self.z_score_threshold)
        self.min_msgs_per_bin = max(1, int(self.min_msgs_per_bin))
        self.max_clips = max(1, int(self.max_clips))
        self.output_fps = int(self.output_fps)
        if self.output_fps not in {24, 25, 30, 50, 60}:
            self.output_fps = 30


@dataclass
class ClipMoment:
    """A candidate (or finished) highlight."""

    start_sec: float
    end_sec: float
    peak_sec: float
    z_score: float = 0.0
    sample_chat: str = ""
    title: str = ""
    is_approved: bool = False
    raw_clip_path: Optional[Path] = None
    output_path: Optional[Path] = None

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end_sec) - float(self.start_sec))


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (hours are not wrapped at 24)."""

    total = max(0, int(round(float(seconds))))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
