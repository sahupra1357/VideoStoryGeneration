from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from .base_provider import ProviderResult, TTSProvider


class ElevenLabsProvider(TTSProvider):
    def synthesize(self, text: str, output: Path, **kwargs: Any) -> ProviderResult:
        if not kwargs.get("allow_paid_external_apis", False):
            raise PermissionError("paid external APIs are disabled")
        api_key = os.getenv("ELEVENLABS_API_KEY")
        voice_id = kwargs.get("voice_id")
        if not api_key or not voice_id:
            raise RuntimeError("ELEVENLABS_API_KEY and an authorized voice_id are required")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
        response = httpx.post(url, headers={"xi-api-key": api_key}, json={"text": text,
            "model_id": kwargs.get("model_id", "eleven_multilingual_v2"),
            "voice_settings": kwargs.get("voice_settings", {})}, timeout=120)
        response.raise_for_status()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(response.content)
        return ProviderResult(output, {"provider": "elevenlabs", "model": kwargs.get("model_id")})
