from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_provider import ProviderResult, TTSProvider


class KokoroModalProvider(TTSProvider):
    def synthesize(self, text: str, output: Path, **kwargs: Any) -> ProviderResult:
        from src.modal_workers.tts_worker import KokoroWorker
        result = KokoroWorker().synthesize.remote(text=text, project_id=kwargs["project_id"],
                                                   voice=kwargs.get("voice", "am_michael"))
        return ProviderResult(Path(result["path"]), result)
