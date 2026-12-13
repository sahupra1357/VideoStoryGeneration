from __future__ import annotations

import math
import random
import wave
from pathlib import Path
from typing import Any

from .base_provider import MusicProvider, ProviderResult, SFXProvider


class ProceduralMusicProvider(MusicProvider):
    """Original deterministic test/backup bed; production Modal uses FFmpeg synthesis."""

    def compose(self, direction: dict[str, Any], output: Path, **kwargs: Any) -> ProviderResult:
        duration, rate = float(kwargs["duration"]), 24_000
        output.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, rate, int(rate * duration), "NONE", "not compressed"))
            data = bytearray()
            for i in range(int(rate * duration)):
                sample = int(280 * (math.sin(2 * math.pi * 146.83 * i / rate)
                                    + 0.4 * math.sin(2 * math.pi * 220 * i / rate)))
                data.extend(sample.to_bytes(2, "little", signed=True))
            wav.writeframes(data)
        return ProviderResult(output, {"original_procedural": True, "direction": direction})


class ProceduralSFXProvider(SFXProvider):
    def create(self, cue: dict[str, Any], output: Path, **kwargs: Any) -> ProviderResult:
        duration, rate = float(kwargs["duration"]), 24_000
        randomizer = random.Random(42)  # noqa: S311 - deterministic audio fixture, not security
        output.parent.mkdir(parents=True, exist_ok=True)
        previous = 0.0
        with wave.open(str(output), "wb") as wav:
            wav.setparams((1, 2, rate, int(rate * duration), "NONE", "not compressed"))
            data = bytearray()
            for index in range(int(rate * duration)):
                white = randomizer.uniform(-1, 1)
                previous = 0.985 * previous + 0.015 * white
                seconds = index / rate
                rain_gain = max(0.0, min(1.0, (43.0 - seconds) / 5.0)) if seconds > 38 else 1.0
                thunder = math.sin(2 * math.pi * 52 * seconds) * 0.2 if 2 <= seconds <= 4 else 0
                sample = int(max(-1, min(1, previous * 0.12 + white * 0.015 * rain_gain
                                         + thunder)) * 32767)
                data.extend(sample.to_bytes(2, "little", signed=True))
            wav.writeframes(data)
        return ProviderResult(output, {"original_procedural": True, "cue": cue})
