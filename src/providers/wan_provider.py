from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_provider import MotionProvider, ProviderResult


class WanModalProvider(MotionProvider):
    def animate(self, image: Path, output: Path, *, duration: float, fps: int,
                **kwargs: Any) -> ProviderResult:
        from src.modal_workers.video_worker import WanWorker

        result = WanWorker().animate.remote(
            kwargs["project_id"], kwargs["scene_number"], kwargs["prompt"], duration,
            kwargs.get("seed", 42), kwargs["dependency_hash"],
        )
        return ProviderResult(Path(result), {"provider": "wan2.1", "fps": fps})
