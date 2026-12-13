from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .base_provider import VisionQAProvider


class DecodeVisionQAProvider(VisionQAProvider):
    def inspect(self, asset: Path, rubric: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        with Image.open(asset) as image:
            image.verify()
        with Image.open(asset) as image:
            return {"decoded": True, "width": image.width, "height": image.height,
                    "subjective_review_completed": False, "rubric": rubric}
