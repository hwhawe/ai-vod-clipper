"""End-to-end orchestration of the clipping pipeline."""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path
from typing import Callable, List, Optional
from uuid import uuid4

from .analyzer import LLMValidator, SpikeAnalyzer
from .clipper import VideoClipper
from .downloader import VODDownloader
from .models import ClipConfig, ClipMoment, format_timestamp

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ClipperPipeline:
    """Fetch chat -> detect spikes -> LLM filter -> partial download -> render."""

    def __init__(
        self,
        config: Optional[ClipConfig] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        output_dir: Optional[Path | str] = None,
        temp_root: Optional[Path | str] = None,
    ) -> None:
        self.config = config or ClipConfig()
        self.output_dir = Path(output_dir or _PROJECT_ROOT / "output_clips")
        self.temp_root = Path(temp_root or _PROJECT_ROOT / "temp_jobs")
        self.analyzer = SpikeAnalyzer()
        self.validator = LLMValidator(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.clipper = VideoClipper(
            output_dir=self.output_dir,
            aspect_ratio=self.config.aspect_ratio,
            resolution=self.config.resolution,
            fps=self.config.output_fps,
        )
        # Non-fatal per-clip errors, surfaced by the UI after the run.
        self.last_errors: List[str] = []

    # ------------------------------------------------------------------- main
    def run(self, url: str, on_progress: Optional[ProgressCallback] = None) -> List[ClipMoment]:
        """Run the full pipeline and return rendered clips (best first)."""

        url = (url or "").strip()
        if not url:
            raise ValueError("A YouTube VOD URL is required.")

        def report(stage: str, fraction: float) -> None:
            if on_progress is not None:
                try:
                    on_progress(stage, max(0.0, min(1.0, float(fraction))))
                except Exception:  # pragma: no cover - UI callback should not break job
                    logger.debug("Progress callback raised", exc_info=True)

        self.last_errors = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self._assert_writable(self.output_dir)

        job_dir = self.temp_root / f"job_{uuid4().hex[:10]}"
        job_dir.mkdir(parents=True, exist_ok=True)
        downloader = VODDownloader(job_dir)

        try:
            # 1. Chat replay -------------------------------------------------
            report("Fetching live-chat replay with yt-dlp...", 0.03)
            chat_path = downloader.fetch_chat(url)

            report("Parsing chat replay...", 0.15)
            messages = self.analyzer.parse_youtube_chat(chat_path)
            if not messages:
                raise RuntimeError(
                    "No chat messages were found in the replay. This VOD may "
                    "have live chat disabled."
                )

            # 2. Spike detection --------------------------------------------
            report(
                f"Scanning {len(messages):,} messages for chat spikes...",
                0.25,
            )
            candidates = self.analyzer.detect_moments(messages, self.config)
            if not candidates:
                raise RuntimeError(
                    "No chat spikes crossed the threshold. Try lowering the "
                    "Z-score sensitivity or the minimum messages per bin."
                )

            # 3. LLM validation ---------------------------------------------
            report(
                f"Ranking {len(candidates)} candidate moment(s) with the LLM...",
                0.40,
            )
            approved = self.validator.filter_and_title(
                candidates, self.config.max_clips
            )
            if not approved:
                raise RuntimeError(
                    "The LLM rejected every candidate moment. Try a different "
                    "model/key, or disable LLM filtering."
                )

            # 4. Partial download + render ----------------------------------
            results: List[ClipMoment] = []
            total = len(approved)
            for index, moment in enumerate(approved, start=1):
                base = 0.45 + (0.45 * (index - 1) / total)
                label = moment.title or f"moment at {format_timestamp(moment.peak_sec)}"
                try:
                    report(
                        f"Downloading {self.config.resolution.value}p section "
                        f"{index}/{total}: {label}",
                        base,
                    )
                    raw_path = downloader.fetch_video_section(
                        url=url,
                        start_sec=int(moment.start_sec),
                        end_sec=int(math.ceil(moment.end_sec)),
                        resolution=self.config.resolution,
                        output_path=job_dir / f"raw_{index:02d}.mp4",
                    )
                    moment.raw_clip_path = raw_path

                    report(f"Rendering clip {index}/{total} with FFmpeg...", base + 0.08)
                    self.clipper.render_clip(moment, index=index)
                    moment.is_approved = True
                    results.append(moment)
                except Exception as exc:
                    logger.exception("Clip %s/%s failed", index, total)
                    message = (
                        f"Clip {index} ({label}) failed: "
                        f"{str(exc).splitlines()[0]}"
                    )
                    self.last_errors.append(message)

            if not results:
                detail = self.last_errors[-1] if self.last_errors else "unknown error"
                raise RuntimeError(f"Could not render any clips. {detail}")

            # 5. Temp cleanup happens in ``finally``.
            report(
                f"Done - {len(results)} clip(s) saved to {self.output_dir}",
                1.0,
            )
            return results

        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    @staticmethod
    def _assert_writable(directory: Path) -> None:
        """Fail fast with an actionable error instead of a late FFmpeg error."""

        probe = directory / ".write-test"
        try:
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Output directory '{directory}' is not writable by the app "
                f"({exc}). In Docker, make sure the folder is mounted with "
                f"the ':z' SELinux label and is writable by the container."
            ) from exc
