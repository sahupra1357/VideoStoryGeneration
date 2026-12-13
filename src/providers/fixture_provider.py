from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .base_provider import ImageProvider, ProviderResult, TTSProvider


class FixtureImageProvider(ImageProvider):
    """Clearly labelled synthetic media for non-billable integration tests."""

    def generate(self, prompt: str, output: Path, *, seed: int, **kwargs: Any) -> ProviderResult:
        width, height = kwargs.get("size", (540, 960))
        output.parent.mkdir(parents=True, exist_ok=True)
        base = (23 + seed % 30, 40 + seed % 25, 49 + seed % 35)
        image = Image.new("RGB", (width, height), base)
        draw = ImageDraw.Draw(image)
        for y in range(height):
            blend = y / height
            color = tuple(int(c * (1 - blend) + t * blend) for c, t in zip(base, (198, 154, 96)))
            draw.line((0, y, width, y), fill=color)
        draw.ellipse((width * .36, height * .58, width * .64, height * .66), fill=(41, 40, 39))
        draw.text((24, 24), "SYNTHETIC TEST FIXTURE", fill=(209, 192, 163))
        image.save(output)
        return ProviderResult(output, {"fixture": True, "prompt_sha256": _sha(prompt)})


class FixtureTTSProvider(TTSProvider):
    def synthesize(self, text: str, output: Path, **kwargs: Any) -> ProviderResult:
        duration = float(kwargs.get("duration", 60.0))
        rate = 24_000
        output.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, rate, int(rate * duration), "NONE", "not compressed"))
            frames = bytearray()
            for index in range(int(rate * duration)):
                # Quiet tone makes the audio stream measurable without impersonating narration.
                sample = int(700 * math.sin(2 * math.pi * 220 * index / rate))
                frames.extend(sample.to_bytes(2, "little", signed=True))
            wav.writeframes(frames)
        return ProviderResult(output, {"fixture": True, "duration": duration, "text_sha256": _sha(text)})


def _sha(value: str) -> str:
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()
