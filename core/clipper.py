"""FFmpeg rendering of raw sections into platform-ready aspect ratios."""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import List, Optional

from .models import AspectRatio, ClipMoment, VideoResolution, format_timestamp

logger = logging.getLogger(__name__)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")

_ENCODE_ARGS = [
    "-c:v",
    "libx264",
    "-preset",
    "veryfast",
    "-crf",
    "23",
    "-pix_fmt",
    "yuv420p",
    "-profile:v",
    "high",
    "-c:a",
    "aac",
    "-b:a",
    "160k",
    "-af",
    "aresample=async=1:first_pts=0",
    "-movflags",
    "+faststart",
]


class VideoClipper:
    """Crop/scale downloaded sections and write final MP4 files."""

    def __init__(
        self,
        output_dir: Path | str,
        aspect_ratio: AspectRatio = AspectRatio.VERTICAL,
        resolution: int | VideoResolution = VideoResolution.FHD_1080P,
        fps: int = 30,
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg_bin = ffmpeg_bin

        if not isinstance(aspect_ratio, AspectRatio):
            aspect_ratio = AspectRatio(str(aspect_ratio))
        self.aspect_ratio = aspect_ratio
        self.resolution = int(resolution)
        self.fps = int(fps) if int(fps) in {24, 25, 30, 50, 60} else 30

    # ------------------------------------------------------------------ ffmpeg
    def _get_ffmpeg_args(
        self,
        aspect_ratio: AspectRatio | str,
        resolution: int | VideoResolution,
    ) -> List[str]:
        """Codec/filter arguments for the requested output shape.

        Every output is re-encoded to constant frame rate so it plays smoothly
        on phones, browsers and weak laptops (source VODs are often 60 fps).
        """

        if not isinstance(aspect_ratio, AspectRatio):
            aspect_ratio = AspectRatio(str(aspect_ratio))
        height = int(resolution)
        fps = self.fps

        if aspect_ratio is AspectRatio.LANDSCAPE:
            # Keep 16:9, downscale to the requested height and normalise FPS.
            output_width = height * 16 // 9
            video_filter = (
                f"scale={output_width}:{height},fps={fps},setsar=1"
            )
        else:
            # ``resolution`` is the short side: 1080 -> 1080x1920 (9:16),
            # 720 -> 720x1280, and 1080 -> 1080x1080 for square.
            short_side = height
            if aspect_ratio is AspectRatio.VERTICAL:
                output_height = short_side * 16 // 9
                video_filter = (
                    f"crop=ih*9/16:ih:(iw-ih*9/16)/2:0,"
                    f"scale={short_side}:{output_height},fps={fps},setsar=1"
                )
            elif aspect_ratio is AspectRatio.SQUARE:
                video_filter = (
                    f"crop=ih:ih:(iw-ih)/2:0,"
                    f"scale={short_side}:{short_side},fps={fps},setsar=1"
                )
            else:  # pragma: no cover - enum is exhaustive
                raise ValueError(f"Unsupported aspect ratio: {aspect_ratio}")

        return [
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            video_filter,
            # Two-second keyframe interval keeps seeking snappy everywhere.
            "-g",
            str(fps * 2),
            "-keyint_min",
            str(fps * 2),
            "-sc_threshold",
            "0",
            "-fps_mode",
            "cfr",
            *_ENCODE_ARGS,
        ]

    # ----------------------------------------------------------------- output
    @staticmethod
    def _slugify(text: str, fallback: str = "clip") -> str:
        slug = _UNSAFE_FILENAME.sub("-", text.strip()).strip("-._")
        slug = re.sub(r"-{2,}", "-", slug)
        return slug[:50] or fallback

    def build_output_path(
        self, moment: ClipMoment, index: Optional[int] = None
    ) -> Path:
        peak = format_timestamp(moment.peak_sec).replace(":", "-")
        prefix = f"{index:02d}_" if index is not None else ""
        title = self._slugify(moment.title or "clip")
        return self.output_dir / f"{prefix}{title}_{peak}.mp4"

    # ----------------------------------------------------------------- render
    def render_clip(
        self, moment: ClipMoment, index: Optional[int] = None
    ) -> ClipMoment:
        """Render ``moment.raw_clip_path`` to the final crop/scale output."""

        raw_path = Path(moment.raw_clip_path) if moment.raw_clip_path else None
        if raw_path is None or not raw_path.exists():
            raise FileNotFoundError(
                f"Raw clip is missing for moment at "
                f"{format_timestamp(moment.peak_sec)}."
            )

        output_path = (
            Path(moment.output_path)
            if moment.output_path
            else self.build_output_path(moment, index=index)
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        codec_args = self._get_ffmpeg_args(self.aspect_ratio, self.resolution)

        # Render to a temp file then atomically replace the destination. This
        # avoids "Permission denied" when an older clip exists with different
        # ownership or restrictive permissions, and never leaves half a file.
        temp_output = output_path.with_name(f".{output_path.stem}.tmp.mp4")
        temp_output.unlink(missing_ok=True)
        try:
            self._run_ffmpeg(raw_path, temp_output, codec_args)
            temp_output.replace(output_path)
        except Exception:
            temp_output.unlink(missing_ok=True)
            raise

        moment.output_path = output_path
        logger.info("Rendered %s", output_path)
        return moment

    def _run_ffmpeg(
        self, input_path: Path, output_path: Path, codec_args: List[str]
    ) -> None:
        command = [
            self.ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            *codec_args,
            str(output_path),
        ]
        logger.info("Running: %s", " ".join(command))
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "FFmpeg was not found. Install it or use the Docker image."
            ) from exc

        if process.returncode != 0 or not output_path.exists():
            output_path.unlink(missing_ok=True)
            details = "\n".join(
                (process.stderr or process.stdout or "").strip().splitlines()[-8:]
            )
            raise RuntimeError(f"FFmpeg failed:\n{details or 'unknown error'}")
