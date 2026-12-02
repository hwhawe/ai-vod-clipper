"""yt-dlp powered downloading: live-chat replay + partial 1080p sections."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from .models import VideoResolution, format_timestamp

logger = logging.getLogger(__name__)


class VODDownloader:
    """Small wrapper around yt-dlp with two jobs: chat and tiny video sections."""

    def __init__(self, work_dir: Path | str, ytdlp_bin: Optional[str] = None) -> None:
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._ytdlp_bin = ytdlp_bin

    # ------------------------------------------------------------------ utils
    def _command(self) -> List[str]:
        if self._ytdlp_bin:
            return [self._ytdlp_bin]
        executable = shutil.which("yt-dlp")
        if executable:
            return [executable]
        # Fall back to the pip-installed module (works inside Docker too).
        return [sys.executable, "-m", "yt_dlp"]

    def _run(self, args: List[str], description: str) -> subprocess.CompletedProcess:
        command = [*self._command(), *args]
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
                "yt-dlp is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        if process.returncode != 0:
            output = (process.stderr or process.stdout or "").strip()
            tail = "\n".join(output.splitlines()[-8:]) or "unknown error"
            raise RuntimeError(f"{description} failed:\n{tail}")

        return process

    # ------------------------------------------------------------------- chat
    def fetch_chat(self, url: str) -> Path:
        """Download the live-chat replay (``*.live_chat.json``) for a VOD."""

        output_template = str(self.work_dir / "%(id)s.%(ext)s")
        args = [
            "--skip-download",
            "--write-subs",
            "--sub-langs",
            "live_chat",
            "--no-playlist",
            "--no-warnings",
            "--no-progress",
            "-o",
            output_template,
            url,
        ]
        self._run(args, "Downloading live-chat replay")

        candidates = sorted(
            self.work_dir.glob("*.live_chat*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError(
                "yt-dlp did not produce a live_chat file. The VOD may have chat "
                "replay disabled, be age-restricted, or still be live."
            )

        return candidates[0]

    # ---------------------------------------------------------------- section
    def fetch_video_section(
        self,
        url: str,
        start_sec: int,
        end_sec: int,
        resolution: int | VideoResolution,
        output_path: Path | str,
    ) -> Path:
        """Download only ``[start_sec, end_sec]`` at the requested height."""

        start = max(0, int(start_sec))
        end = max(start + 1, int(end_sec))
        height = int(resolution)

        output = Path(output_path)
        if output.suffix.lower() != ".mp4":
            output = output.with_suffix(".mp4")
        output.parent.mkdir(parents=True, exist_ok=True)

        # Let yt-dlp append the real extension, then merge to mp4.
        output_template = str(output.with_suffix("")) + ".%(ext)s"
        section = f"*{format_timestamp(start)}-{format_timestamp(end)}"
        video_format = (
            f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/"
            f"best[height<={height}][ext=mp4]/"
            f"best[height<={height}]/best"
        )

        args = [
            "--no-playlist",
            "--no-warnings",
            "--no-progress",
            "--no-part",
            "--download-sections",
            section,
            "--force-keyframes-at-cuts",
            "--format",
            video_format,
            "--merge-output-format",
            "mp4",
            "-o",
            output_template,
            url,
        ]
        self._run(args, f"Downloading section {section}")

        if output.exists() and output.stat().st_size > 0:
            return output

        # yt-dlp may have kept another container (e.g. mkv/webm).
        for candidate in sorted(output.parent.glob(f"{output.stem}.*")):
            if candidate.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}:
                if candidate.stat().st_size > 0:
                    return candidate

        raise RuntimeError(
            f"Section download finished but no video file was found at {output}."
        )
