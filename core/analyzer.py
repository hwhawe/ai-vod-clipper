"""Chat parsing, rolling Z-score spike detection and LLM validation."""

from __future__ import annotations

import bisect
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import ClipConfig, ClipMoment, format_timestamp

logger = logging.getLogger(__name__)

ChatMessage = Tuple[int, str]

# Renderers that carry human chat we care about. System notices are ignored.
_CHAT_RENDERERS = (
    "liveChatTextMessageRenderer",
    "liveChatPaidMessageRenderer",
    "liveChatMembershipItemRenderer",
    "liveChatPaidStickerRenderer",
    "liveChatSponsorshipsGiftPurchaseAnnouncementRenderer",
)


class SpikeAnalyzer:
    """Turn a chat replay into ranked candidate moments."""

    # ------------------------------------------------------------------ parse
    def parse_youtube_chat(self, chat_path: Path | str) -> List[ChatMessage]:
        """Parse an NDJSON live-chat replay into ``(offset_sec, text)`` pairs."""

        path = Path(chat_path)
        messages: List[ChatMessage] = []

        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue

                action = payload.get("replayChatItemAction")
                if not isinstance(action, dict):
                    continue

                offset_ms = action.get("videoOffsetTimeMsec")
                if offset_ms is None:
                    continue
                try:
                    offset = max(0, int(offset_ms) // 1000)
                except (TypeError, ValueError):
                    continue

                for sub_action in action.get("actions") or []:
                    if not isinstance(sub_action, dict):
                        continue
                    item = (sub_action.get("addChatItemAction") or {}).get("item")
                    if not isinstance(item, dict):
                        continue
                    text = self._extract_text(item)
                    if text:
                        messages.append((offset, text))

        messages.sort(key=lambda message: message[0])
        logger.info("Parsed %s chat messages from %s", len(messages), path.name)
        return messages

    @staticmethod
    def _extract_text(item: Dict[str, Any]) -> str:
        for renderer_name in _CHAT_RENDERERS:
            renderer = item.get(renderer_name)
            if not isinstance(renderer, dict):
                continue

            message = renderer.get("message") or {}
            chunks: List[str] = []
            for run in message.get("runs") or []:
                if not isinstance(run, dict):
                    continue
                if run.get("text"):
                    chunks.append(str(run["text"]))
                elif isinstance(run.get("emoji"), dict):
                    emoji = run["emoji"]
                    shortcuts = emoji.get("shortcuts") or []
                    if shortcuts:
                        chunks.append(str(shortcuts[0]))

            text = "".join(chunks).strip()
            if not text:
                # Paid stickers and some gifts have no message body.
                sticker = renderer.get("sticker") or {}
                text = str(sticker.get("accessibility") or "").strip()
            if not text and renderer_name == "liveChatPaidMessageRenderer":
                text = "Super Chat"
            if not text and renderer_name == "liveChatPaidStickerRenderer":
                text = "Super Sticker"
            return " ".join(text.split())[:500]

        return ""

    # ---------------------------------------------------------------- detect
    def detect_moments(
        self, messages: Sequence[ChatMessage], config: ClipConfig
    ) -> List[ClipMoment]:
        """Bin messages and flag bins whose count is a rolling statistical spike."""

        if not messages:
            return []

        bin_size = max(1, int(config.bin_size_sec))
        last_sec = max(offset for offset, _ in messages)
        bin_count = max(1, last_sec // bin_size + 1)
        counts = np.zeros(bin_count, dtype=float)

        for offset, _ in messages:
            index = min(max(0, offset // bin_size), bin_count - 1)
            counts[index] += 1.0

        window = max(2, int(config.rolling_window_bins))
        threshold = float(config.z_score_threshold)
        min_messages = int(config.min_msgs_per_bin)
        times = [message[0] for message in messages]

        candidates: List[ClipMoment] = []
        for index in range(bin_count):
            history = counts[max(0, index - window) : index]
            if history.size < 2:
                continue

            mean = float(history.mean())
            # A floor of 1 message keeps quiet runs from producing division by
            # zero while staying conservative for genuinely busy chats.
            std = max(float(history.std()), 1.0)
            z_score = (float(counts[index]) - mean) / std

            if counts[index] < min_messages or z_score < threshold:
                continue

            bin_start = index * bin_size
            bin_end = bin_start + bin_size
            start_sec = max(0, bin_start - int(config.pre_roll_sec))
            end_sec = bin_end + int(config.post_roll_sec)
            sample_chat = self._sample_chat(
                messages,
                times,
                start=bin_start - bin_size,
                end=bin_end + bin_size,
            )

            candidates.append(
                ClipMoment(
                    start_sec=float(start_sec),
                    end_sec=float(end_sec),
                    peak_sec=float(bin_start + bin_size / 2),
                    z_score=float(z_score),
                    sample_chat=sample_chat,
                )
            )

        merged = self._merge_overlapping(candidates)
        logger.info(
            "Detected %s raw spikes -> %s merged moments", len(candidates), len(merged)
        )
        return merged

    @staticmethod
    def _sample_chat(
        messages: Sequence[ChatMessage],
        times: Sequence[int],
        start: int,
        end: int,
        limit: int = 40,
    ) -> str:
        left = bisect.bisect_left(times, start)
        right = bisect.bisect_right(times, end)
        picked = [text for _, text in messages[left:right] if text]

        if len(picked) > limit:
            step = len(picked) / limit
            picked = [picked[int(index * step)] for index in range(limit)]

        return " | ".join(picked)[:4000]

    def _merge_overlapping(self, moments: Sequence[ClipMoment]) -> List[ClipMoment]:
        """Merge overlapping spikes, keep the strongest peak, rank by Z-score."""

        if not moments:
            return []

        ordered = sorted(moments, key=lambda moment: moment.start_sec)
        merged: List[ClipMoment] = []

        for moment in ordered:
            if not merged or moment.start_sec > merged[-1].end_sec:
                merged.append(
                    ClipMoment(
                        start_sec=moment.start_sec,
                        end_sec=moment.end_sec,
                        peak_sec=moment.peak_sec,
                        z_score=moment.z_score,
                        sample_chat=moment.sample_chat,
                    )
                )
                continue

            previous = merged[-1]
            previous.end_sec = max(previous.end_sec, moment.end_sec)
            if moment.z_score > previous.z_score:
                previous.peak_sec = moment.peak_sec
                previous.z_score = moment.z_score

            if moment.sample_chat and moment.sample_chat not in previous.sample_chat:
                previous.sample_chat = (
                    f"{previous.sample_chat} | {moment.sample_chat}"
                )[:4000]

        merged.sort(key=lambda moment: moment.z_score, reverse=True)
        return merged


class LLMValidator:
    """Use any OpenAI-compatible chat API to reject spam and title highlights.

    If no key is configured, or the endpoint keeps failing (rate limits,
    offline Ollama, ...), the validator falls back to the Z-score ranking.
    """

    SYSTEM_PROMPT = (
        "You are a senior short-form video producer. You receive the live-chat "
        "transcript around a statistical spike in a YouTube livestream VOD. "
        "Decide whether it is a genuinely entertaining highlight worth clipping "
        "for TikTok/Shorts/Reels, and give it a short, catchy title.\n"
        "Reject spam waves, bot raids, unrelated copypasta, plain greetings, "
        "technical issues and moments without context.\n"
        'Reply with ONLY a JSON object: {"is_highlight": true|false, '
        '"title": "max 8 words, no quotes"}'
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
        self.base_url = (
            base_url or os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1"
        ).strip()
        self.model = (
            model or os.getenv("LLM_MODEL") or "llama-3.3-70b-versatile"
        ).strip()
        self.timeout = timeout
        self._client: Any = None

        # Local OpenAI-compatible servers (Ollama, LM Studio, vLLM) usually do
        # not check the key, but the SDK still requires a non-empty value.
        self._local_endpoint = any(
            host in self.base_url
            for host in ("localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal", "::1")
        )
        if not self.api_key and self._local_endpoint:
            self.api_key = "local-no-key"

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "The `openai` package is required for LLM filtering."
                ) from exc
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    # ------------------------------------------------------------------- main
    def filter_and_title(
        self, moments: Sequence[ClipMoment], max_clips: int
    ) -> List[ClipMoment]:
        """Return up to ``max_clips`` approved moments, best first."""

        max_clips = max(1, int(max_clips))
        ranked = sorted(moments, key=lambda moment: moment.z_score, reverse=True)
        if not ranked:
            return []

        if not self.is_configured:
            logger.info("No LLM key configured - using heuristic ranking.")
            return self._fallback(ranked, max_clips)

        # Bound API usage on VODs with a very noisy chat.
        candidate_cap = max(10, max_clips * 4)
        approved: List[ClipMoment] = []
        approved_ids: set[int] = set()
        rejected_ids: set[int] = set()
        failures = 0
        successes = 0

        for moment in ranked[:candidate_cap]:
            if len(approved) >= max_clips:
                break
            moment.is_approved = False

            try:
                verdict = self._ask(moment)
                successes += 1
            except Exception as exc:  # network, auth, rate limit, bad JSON...
                failures += 1
                logger.warning(
                    "LLM request failed (%s/%s): %s", failures, 3, exc
                )
                if failures >= 3:
                    break
                continue

            if verdict.get("is_highlight"):
                title = self._clean_title(str(verdict.get("title") or ""))
                moment.title = title or self._default_title(moment)
                moment.is_approved = True
                approved.append(moment)
                approved_ids.add(id(moment))
            else:
                rejected_ids.add(id(moment))

        if successes == 0:
            logger.info("LLM unavailable - falling back to heuristic ranking.")
            return self._fallback(ranked, max_clips)

        if failures and len(approved) < max_clips:
            # Only fill with moments the LLM did not explicitly reject.
            remaining = [
                moment
                for moment in ranked
                if id(moment) not in rejected_ids
                and id(moment) not in approved_ids
            ]
            approved.extend(
                self._fallback(remaining, max_clips - len(approved))
            )

        return approved[:max_clips]

    # ------------------------------------------------------------------- llm
    def _ask(self, moment: ClipMoment) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Timestamp: {format_timestamp(moment.peak_sec)}\n"
                    f"Detected z-score: {moment.z_score:.2f}\n"
                    f"Chat messages (chronological, '|' separated):\n"
                    f"{moment.sample_chat[:3000]}"
                ),
            },
        ]
        response = self._get_client().chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=120,
        )
        content = response.choices[0].message.content or ""
        return self._parse_verdict(content)

    @staticmethod
    def _parse_verdict(content: str) -> Dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)

        first = text.find("{")
        last = text.rfind("}")
        if first == -1 or last == -1 or last <= first:
            raise ValueError(f"LLM did not return JSON: {content[:200]!r}")

        payload = json.loads(text[first : last + 1])
        if not isinstance(payload, dict):
            raise ValueError("LLM JSON was not an object")

        raw_flag = payload.get("is_highlight")
        if isinstance(raw_flag, str):
            is_highlight = raw_flag.strip().lower() in {"true", "yes", "1", "y"}
        else:
            is_highlight = bool(raw_flag)

        return {
            "is_highlight": is_highlight,
            "title": str(payload.get("title") or ""),
        }

    @staticmethod
    def _clean_title(title: str) -> str:
        title = " ".join(title.replace("\n", " ").split())
        title = title.strip(" \"'`")
        if title.lower() in {"title", "n/a", "none", "null"}:
            return ""
        return title[:80]

    @staticmethod
    def _default_title(moment: ClipMoment) -> str:
        return f"Chat spike at {format_timestamp(moment.peak_sec)}"

    def _fallback(
        self, moments: Sequence[ClipMoment], limit: int
    ) -> List[ClipMoment]:
        chosen: List[ClipMoment] = []
        for moment in moments:
            if len(chosen) >= limit:
                break
            moment.is_approved = True
            if not moment.title:
                moment.title = self._default_title(moment)
            chosen.append(moment)
        return chosen
