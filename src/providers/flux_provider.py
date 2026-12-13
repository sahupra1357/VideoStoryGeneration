from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_provider import ImageProvider, ProviderResult


class FluxModalProvider(ImageProvider):
    def generate(self, prompt: str, output: Path, *, seed: int, **kwargs: Any) -> ProviderResult:
        from src.modal_workers.image_worker import FluxWorker
        result = FluxWorker().generate.remote(prompt=prompt, project_id=kwargs["project_id"],
                                               asset_id=kwargs["asset_id"], seed=seed)
        return ProviderResult(Path(result["path"]), result)
