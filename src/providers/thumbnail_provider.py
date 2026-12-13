from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .base_provider import ProviderResult, ThumbnailProvider


class PillowThumbnailProvider(ThumbnailProvider):
    def create(self, artwork: Path, text: list[str], output: Path, **kwargs: Any) -> ProviderResult:
        image = Image.open(artwork).convert("RGB").resize((1080, 1920))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=int(kwargs.get("font_size", 115)))
        draw.multiline_text((90, 480), "\n".join(text), fill="#D1C0A3", font=font, spacing=20)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)
        return ProviderResult(output, {"typography_overlaid": True})
