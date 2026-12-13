from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_provider import AlignmentProvider


class KnownTextAlignmentProvider(AlignmentProvider):
    """Deterministic fallback when Whisper/WhisperX is unavailable."""

    def align(self, text: str, audio: Path, **kwargs: Any) -> dict[str, Any]:
        duration = float(kwargs["duration"])
        words = text.split()
        if not words or duration <= 0:
            raise ValueError("known text and positive audio duration are required")
        step = duration / len(words)
        return {"method": "known-text-proportional-fallback", "words": [
            {"word": word, "start": index * step, "end": (index + 1) * step}
            for index, word in enumerate(words)]}
