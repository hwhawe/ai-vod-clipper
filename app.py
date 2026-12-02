"""Streamlit UI for AI VOD Clipper Studio."""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.models import (  # noqa: E402
    AspectRatio,
    ClipConfig,
    VideoResolution,
    format_timestamp,
)
from core.pipeline import ClipperPipeline  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

st.set_page_config(
    page_title="AI VOD Clipper Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

OUTPUT_DIR = PROJECT_ROOT / "output_clips"
TEMP_DIR = PROJECT_ROOT / "temp_jobs"

PROVIDERS: dict[str, dict[str, str]] = {
    "Groq (free)": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct",
    },
    "Google Gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
    },
    "Ollama (local)": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1",
    },
    "Custom": {"base_url": "", "model": ""},
}

ASPECT_OPTIONS = {
    "9:16 (Vertical)": AspectRatio.VERTICAL,
    "16:9 (Landscape)": AspectRatio.LANDSCAPE,
    "1:1 (Square)": AspectRatio.SQUARE,
}
RESOLUTION_OPTIONS = {
    "1080p Full HD": VideoResolution.FHD_1080P,
    "720p HD": VideoResolution.HD_720P,
}
FPS_OPTIONS = {
    "30 fps (smooth playback)": 30,
    "60 fps (heavier)": 60,
}


def _detect_provider(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    for name, preset in PROVIDERS.items():
        if preset["base_url"] and preset["base_url"].rstrip("/") == normalized:
            return name
    return "Custom"


def _apply_provider_preset() -> None:
    preset = PROVIDERS[st.session_state.llm_provider]
    if preset["base_url"]:
        st.session_state.llm_base_url = preset["base_url"]
    if preset["model"]:
        st.session_state.llm_model = preset["model"]


def _set_default(key: str, value: object) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------------
# Session defaults
# ---------------------------------------------------------------------------
env_base_url = os.getenv("LLM_BASE_URL", "").strip() or PROVIDERS["Groq (free)"]["base_url"]
env_model = os.getenv("LLM_MODEL", "").strip() or PROVIDERS["Groq (free)"]["model"]

_set_default("llm_provider", _detect_provider(env_base_url))
_set_default("llm_base_url", env_base_url)
_set_default("llm_model", env_model)
_set_default("llm_api_key", os.getenv("LLM_API_KEY", ""))
_set_default("clip_results", [])
_set_default("last_errors", [])


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🎛️ Studio controls")

    st.subheader("LLM (BYOK)")
    st.selectbox(
        "Provider preset",
        options=list(PROVIDERS),
        key="llm_provider",
        on_change=_apply_provider_preset,
        help="Any OpenAI-compatible endpoint works.",
    )
    st.text_input(
        "Base URL",
        key="llm_base_url",
        help="Example: https://api.groq.com/openai/v1",
    )
    st.text_input(
        "API key",
        key="llm_api_key",
        type="password",
        help=(
            "Stored only in this browser session. Falls back to LLM_API_KEY "
            "from .env when left empty. Leave blank to skip LLM filtering."
        ),
    )
    st.text_input(
        "Model",
        key="llm_model",
        help="Model name exactly as the provider expects it.",
    )

    st.divider()
    st.subheader("Output")
    aspect_label = st.selectbox(
        "Aspect ratio",
        options=list(ASPECT_OPTIONS),
        index=0,
    )
    resolution_label = st.selectbox(
        "Resolution",
        options=list(RESOLUTION_OPTIONS),
        index=0,
    )
    fps_label = st.selectbox(
        "Frame rate",
        options=list(FPS_OPTIONS),
        index=0,
        help=(
            "30 fps is constant frame rate and plays smoothly on most phones "
            "and laptops. 60 fps doubles the decoding work and may stutter "
            "on low-spec devices."
        ),
    )

    st.subheader("Clip padding")
    pre_roll = st.slider(
        "Pre-roll (seconds)",
        min_value=5,
        max_value=60,
        value=20,
        step=1,
        help="Seconds kept before the chat spike.",
    )
    post_roll = st.slider(
        "Post-roll (seconds)",
        min_value=5,
        max_value=60,
        value=15,
        step=1,
        help="Seconds kept after the chat spike.",
    )
    max_clips = st.slider(
        "Max clips",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )

    st.subheader("Detection")
    z_threshold = st.slider(
        "Z-score sensitivity",
        min_value=2.0,
        max_value=5.0,
        value=3.2,
        step=0.1,
        help="Lower = more clips. Higher = only extreme chat spikes.",
    )
    with st.expander("Advanced detection"):
        bin_size = st.slider(
            "Time bin (seconds)",
            min_value=5,
            max_value=30,
            value=10,
            step=1,
        )
        rolling_window = st.slider(
            "Rolling window (bins)",
            min_value=2,
            max_value=20,
            value=6,
            step=1,
        )
        min_msgs = st.slider(
            "Min messages per bin",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
        )

    st.divider()
    if shutil.which("ffmpeg") is None:
        st.error("FFmpeg not found on PATH. Install it or use Docker.")
    else:
        st.caption("✅ FFmpeg detected")
    if importlib.util.find_spec("yt_dlp") is None:
        st.warning("yt-dlp is not installed. Run pip install -r requirements.txt.")
    else:
        st.caption("✅ yt-dlp detected")
    st.caption(f"Clips save to `{OUTPUT_DIR}`")


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("🎬 AI VOD Clipper Studio")
st.markdown(
    "Turn a long YouTube live VOD into **ready-to-post vertical clips** — "
    "without downloading the whole stream. Chat spikes are detected with a "
    "rolling Z-score, ranked by your own LLM, and only the winning sections "
    "are fetched in 1080p."
)

feature_cols = st.columns(3)
feature_cols[0].info("**📉 Partial download**\nOnly highlight sections are fetched.")
feature_cols[1].info("**🧠 Spike detection**\nRolling Z-score + LLM spam filter.")
feature_cols[2].info("**📱 Auto reframe**\n9:16, 16:9 or 1:1 with FFmpeg.")

vod_url = st.text_input(
    "YouTube VOD URL",
    placeholder="https://www.youtube.com/watch?v=...",
    help="The VOD must have live-chat replay available.",
)

button_col, hint_col = st.columns([1, 3])
with button_col:
    generate = st.button(
        "🚀 Generate Clips",
        type="primary",
        use_container_width=True,
        disabled=not vod_url.strip(),
    )
with hint_col:
    st.caption(
        "Typical run: chat download → spike analysis → LLM ranking → "
        "partial 1080p download → FFmpeg render."
    )

if generate:
    config = ClipConfig(
        aspect_ratio=ASPECT_OPTIONS[aspect_label],
        resolution=RESOLUTION_OPTIONS[resolution_label],
        pre_roll_sec=pre_roll,
        post_roll_sec=post_roll,
        bin_size_sec=bin_size,
        rolling_window_bins=rolling_window,
        z_score_threshold=z_threshold,
        min_msgs_per_bin=min_msgs,
        max_clips=max_clips,
        output_fps=FPS_OPTIONS[fps_label],
    )
    pipeline = ClipperPipeline(
        config=config,
        api_key=st.session_state.llm_api_key or None,
        base_url=st.session_state.llm_base_url or None,
        model=st.session_state.llm_model or None,
        output_dir=OUTPUT_DIR,
        temp_root=TEMP_DIR,
    )

    progress_bar = st.progress(0.0)
    status = st.empty()
    status.markdown("**Starting pipeline...**")

    def on_progress(stage: str, fraction: float) -> None:
        progress_bar.progress(max(0.0, min(1.0, fraction)))
        status.markdown(f"**{stage}**")

    st.session_state["clip_results"] = []
    st.session_state["last_errors"] = []

    try:
        with st.spinner("Working — the first yt-dlp call can take a moment..."):
            results = pipeline.run(vod_url, on_progress=on_progress)
        st.session_state["clip_results"] = results
        st.session_state["last_errors"] = list(pipeline.last_errors)
        progress_bar.progress(1.0)
        status.success(f"✅ Generated {len(results)} clip(s).")
    except Exception as exc:
        progress_bar.empty()
        status.empty()
        st.error(str(exc))
        st.session_state["clip_results"] = []
        st.session_state["last_errors"] = list(pipeline.last_errors)

    if pipeline.last_errors:
        with st.expander("⚠️ Some clips failed", expanded=True):
            for error in pipeline.last_errors:
                st.warning(error)


# ---------------------------------------------------------------------------
# Results gallery
# ---------------------------------------------------------------------------
results = st.session_state.get("clip_results", [])
if results:
    st.divider()
    st.subheader(f"🎞️ {len(results)} clip(s) ready")

    for index, moment in enumerate(results):
        output_path = Path(moment.output_path) if moment.output_path else None
        with st.container(border=True):
            video_col, info_col = st.columns([1.6, 1], gap="large")

            with video_col:
                if output_path and output_path.exists():
                    st.video(str(output_path))
                else:
                    st.warning("Rendered file is missing from disk.")

            with info_col:
                st.markdown(f"### {moment.title or 'Untitled highlight'}")
                st.markdown(
                    f"`{format_timestamp(moment.start_sec)}` → "
                    f"`{format_timestamp(moment.end_sec)}` "
                    f"· {moment.duration:.0f}s"
                )
                badge_cols = st.columns(2)
                badge_cols[0].markdown(f"**Z-score** `{moment.z_score:.2f}`")
                badge_cols[1].markdown(f"**Peak** `{format_timestamp(moment.peak_sec)}`")

                if output_path and output_path.exists():
                    st.download_button(
                        "⬇️ Download MP4",
                        data=output_path.read_bytes(),
                        file_name=output_path.name,
                        mime="video/mp4",
                        key=f"download_{index}_{output_path.stem}",
                        use_container_width=True,
                    )
                    st.caption(f"File: `{output_path.name}`")

                if moment.sample_chat:
                    with st.expander("Chat context"):
                        st.text(
                            moment.sample_chat.replace(" | ", "\n\n")[:2000]
                        )

    st.caption(
        "All clips are also stored in the `output_clips/` folder next to app.py."
    )
else:
    st.divider()
    with st.expander("How it works", expanded=True):
        st.markdown(
            "1. **Chat replay** — yt-dlp downloads only the `.live_chat.json`.\n"
            "2. **Spike detection** — messages are binned; a rolling Z-score "
            "finds burst windows, which are merged and ranked.\n"
            "3. **LLM filtering** — your OpenAI-compatible model rejects spam "
            "and writes a title. No key? Heuristic ranking is used.\n"
            "4. **Partial download** — only approved sections are fetched "
            "with `--download-sections` and `--force-keyframes-at-cuts`.\n"
            "5. **Render** — FFmpeg crops to 9:16 / 1:1 or stream-copies 16:9.\n"
        )

st.divider()
st.caption(
    "Local-first · BYOK · Your API key and videos never leave your machine "
    "unless your chosen LLM endpoint is remote."
)
