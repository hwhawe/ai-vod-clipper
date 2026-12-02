# 🎬 AI VOD Clipper Studio

Local-first AI clipper for YouTube live VODs. It reads the **chat replay**, finds
statistical chat spikes, asks **your own LLM** which moments are actually worth
watching, then downloads **only those sections in 1080p** and reframes them for
Shorts / TikTok / Reels.

No server costs. No full-VOD download. No API key baked into the image.

---

## ✨ Features

- **1080p partial downloading** — yt-dlp `--download-sections` + keyframe cuts,
  so a 4-hour VOD only downloads the few minutes you keep.
- **Rolling Z-score spike detection** — chat messages are binned in time; each
  bin is compared against the previous `N` bins to find real bursts, not just
  busy chats.
- **BYOK LLM filtering** — any OpenAI-compatible endpoint (Groq, OpenRouter,
  Gemini, Ollama, LM Studio, vLLM...). The model rejects spam and writes titles.
- **Graceful degradation** — no key, or a rate-limited endpoint? It falls back
  to pure Z-score ranking with useful default titles.
- **Auto reframe with FFmpeg** — 9:16 (1080×1920 / 720×1280), 1:1, or 16:9
  with **constant frame rate (30 fps by default)**, 2-second keyframes and
  faststart for smooth playback on phones and low-spec laptops.
- **Playback-safe encoding** — no 60 fps stream copies, no multi-second GOPs:
  clips start instantly, seek responsively and do not stutter on weak devices.
- **Streamlit UI** — live progress, video previews, Z-score badges, MP4
  downloads, and chat context for every clip.
- **Docker one-liner** — Python + FFmpeg + yt-dlp packaged together.

---

## 🧠 How it works

```text
YouTube VOD URL
      │
      ▼
┌──────────────────┐   only .live_chat.json
│ 1. fetch_chat    │───────────────────────────┐
└──────────────────┘                           │
      │                                       │
      ▼                                       │
┌──────────────────┐  NDJSON → (sec, text)     │
│ 2. SpikeAnalyzer │  rolling Z-score + merge  │
└──────────────────┘                           │
      │ candidate moments                     │
      ▼                                       │
┌──────────────────┐  {"is_highlight": bool,  │
│ 3. LLMValidator  │   "title": "..."}         │
└──────────────────┘                           │
      │ approved + ranked                     │
      ▼                                       │
┌──────────────────┐  yt-dlp section download │
│ 4. VODDownloader │◄──────────────────────────┘
└──────────────────┘
      │ raw .mp4 sections
      ▼
┌──────────────────┐  crop / scale / copy
│ 5. VideoClipper  │──────────────────────────► output_clips/*.mp4
└──────────────────┘
```

**Z-score in one line:** for each time bin,
`z = (messages_in_bin − mean(previous_window)) / max(std(previous_window), 1)`.
Bins above the threshold and above `min_msgs_per_bin` become candidate moments
(plus your pre/post-roll). Overlapping candidates are merged, keeping the
highest Z-score.

---

## 🚀 Quickstart — Docker (recommended)

```bash
git clone <your-repo-url> ai-vod-clipper
cd ai-vod-clipper
cp .env.example .env
# put your key in .env (optional — see below)
docker compose up --build
```

Open <http://localhost:8501>.

Finished clips appear in `./output_clips` on the host thanks to the bind mount.

> Without a key the app still works: it uses heuristic Z-score ranking.
> `env_file` is marked optional, so `docker compose up` also works with no
> `.env` file (Compose v2.24+). On older Compose versions, create a `.env` file
> or delete the `env_file` block.

---

## 🐍 Quickstart — local Python

Requirements: **Python 3.11+**, **FFmpeg** on `PATH`.

```bash
cd ai-vod-clipper
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Debian/Ubuntu: sudo apt install ffmpeg
# macOS:         brew install ffmpeg
# Windows:       winget install Gyan.FFmpeg

cp .env.example .env                 # optional
streamlit run app.py
```

Open <http://localhost:8501>.

---

## 🔑 Get a free Groq key (default provider)

1. Go to <https://console.groq.com> and sign in.
2. Open **API Keys → Create API Key**.
3. Copy the key into `.env`:

   ```env
   LLM_API_KEY=gsk_...
   LLM_BASE_URL=https://api.groq.com/openai/v1
   LLM_MODEL=llama-3.3-70b-versatile
   ```

   …or paste it into the sidebar at runtime (it is only kept in the Streamlit
   session and is never written to disk).

### Supported provider presets

| Preset | Base URL | Example model | Key needed |
| --- | --- | --- | --- |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` | Yes (free tier) |
| OpenRouter | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.3-70b-instruct` | Yes |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.0-flash` | Yes |
| Ollama | `http://localhost:11434/v1` | `llama3.1` | No (local) |
| Custom | anything OpenAI-compatible | any | Depends |

> In Docker, `http://localhost:11434` points inside the container. For a local
> Ollama on the host, use `http://host.docker.internal:11434/v1` and add
> `extra_hosts: ["host.docker.internal:host-gateway"]` on Linux.

---

## 🖱️ Using the UI

1. Paste a YouTube **VOD** URL (live chat replay must be available).
2. Pick aspect ratio, resolution, pre/post-roll, max clips and Z-score
   sensitivity in the sidebar.
3. Optional: open **Advanced detection** to tune the bin size, rolling window
   and minimum messages per bin.
4. Click **🚀 Generate Clips** and watch the pipeline stage + progress bar.
5. Preview each clip, inspect the chat context, and hit **⬇️ Download MP4**.

| Control | Default | Meaning |
| --- | --- | --- |
| Aspect ratio | 9:16 | Output shape |
| Resolution | 1080p | 1080 or 720 output short side |
| Frame rate | 30 fps | CFR output; 60 fps doubles decode load |
| Pre-roll | 20 s | Context kept before the spike |
| Post-roll | 15 s | Context kept after the spike |
| Max clips | 5 | Hard cap after LLM ranking |
| Z-score threshold | 3.2 | Lower = more candidates |
| Bin size | 10 s | Detection granularity |
| Rolling window | 6 bins | History used for mean/std |
| Min messages/bin | 5 | Noise floor |

---

## 📁 Project structure

```text
ai-vod-clipper/
├── app.py                 # Streamlit UI
├── core/
│   ├── models.py          # Enums + ClipConfig / ClipMoment dataclasses
│   ├── downloader.py      # VODDownloader (chat + partial sections)
│   ├── analyzer.py        # SpikeAnalyzer + LLMValidator
│   ├── clipper.py         # VideoClipper (FFmpeg crop/scale)
│   └── pipeline.py        # ClipperPipeline orchestration
├── output_clips/          # Finished MP4s (volume-mounted in Docker)
├── temp_jobs/             # Per-run scratch space (auto-deleted)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Configuration

### Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_API_KEY` | *(empty)* | Enables LLM filtering when set |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Model name |

### Programmatic use

```python
from core.models import AspectRatio, ClipConfig, VideoResolution
from core.pipeline import ClipperPipeline

config = ClipConfig(
    aspect_ratio=AspectRatio.VERTICAL,
    resolution=VideoResolution.FHD_1080P,
    pre_roll_sec=20,
    post_roll_sec=15,
    z_score_threshold=3.2,
    max_clips=5,
)

pipeline = ClipperPipeline(config=config, api_key="gsk_...")
clips = pipeline.run(
    "https://www.youtube.com/watch?v=VIDEO_ID",
    on_progress=lambda stage, pct: print(f"{pct:0.0%} {stage}"),
)

for clip in clips:
    print(clip.title, clip.output_path, f"z={clip.z_score:.2f}")
```

---

## 🩺 Troubleshooting

| Symptom | Fix |
| --- | --- |
| `yt-dlp did not produce a live_chat file` | Chat replay is disabled, the VOD is still live, or it is members/age-restricted. Try another VOD. |
| `No chat spikes crossed the threshold` | Lower the Z-score slider (e.g. 2.5), lower min messages/bin, or use a busier VOD. |
| LLM errors / `429` | Check key/model/base URL. After 3 failures the pipeline falls back to Z-score ranking automatically. |
| `FFmpeg was not found` | Install FFmpeg or run the Docker image. |
| Clips stutter / lag while playing | Regenerate them with this version (CFR 30 fps, 2 s keyframes). If you still stutter, choose 720p and 30 fps. |
| `Permission denied: '/app/output_clips/...'` | The host folder lost its shared SELinux label. Run `docker run --rm -v "$PWD/output_clips:/clips:z" ai-vod-clipper:latest chown -R "$(id -u):$(id -g)" /clips`, then `docker compose up -d --force-recreate`. |
| Docker: `Permission denied` on clips (Fedora/RHEL) | Compose already labels volumes with `:z`. If you add custom mounts, append `:z` for SELinux. |
| `403` / bot check from YouTube | Update yt-dlp (`pip install -U yt-dlp`). |
| Slow downloads | Normal: `--force-keyframes-at-cuts` re-encodes around cut points for clean starts. |

---

## 📝 Notes & disclaimer

- This tool downloads content from YouTube. Only use it on videos you own or
  have permission to clip, and respect YouTube's Terms of Service and local
  copyright law.
- Clips and chat data stay on your machine. Only the sampled chat text is sent
  to the LLM endpoint you configure.
- Temp files are removed after every run; finished MP4s are kept in
  `output_clips/`.
