from __future__ import annotations

import hashlib
import io
import json
import os
import wave
from pathlib import Path

import httpx

from .common import app, cpu_image, elevenlabs_secret, production_volume, safe_id


@app.function(image=cpu_image, secrets=[elevenlabs_secret],
              volumes={"/production": production_volume}, timeout=900, max_containers=1)
def synthesize_elevenlabs(project_id: str, text: str, voice_id: str,
                          model_id: str = "eleven_multilingual_v2",
                          dependency_hash: str = "", reuse_existing: bool = False) -> dict:
    project_id = safe_id(project_id)
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key or not voice_id:
        raise RuntimeError("ELEVENLABS_API_KEY and an authorized voice_id are required")
    path = Path("/production") / project_id / "audio" / "narration.wav"
    metadata = path.with_suffix(".metadata.json")
    saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if path.is_file() and (saved.get("dependency_hash") == dependency_hash or reuse_existing):
        with wave.open(str(path), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            sample_rate = wav.getframerate()
        metadata.write_text(json.dumps({"dependency_hash": dependency_hash,
                                        "provider": "elevenlabs", "voice_id": voice_id,
                                        "model_id": model_id}, indent=2))
        production_volume.commit()
        return {"path": str(path), "provider": "elevenlabs", "sample_rate": sample_rate,
                "duration": duration, "cached": True,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "characters": len(text)}
    response = httpx.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        params={"output_format": "pcm_24000"},
        headers={"xi-api-key": api_key, "content-type": "application/json"},
        json={"text": text, "model_id": model_id,
              "voice_settings": {"stability": 0.5, "similarity_boost": 0.8,
                                   "style": 0.15, "use_speaker_boost": True,
                                   "speed": 0.98}},
        timeout=300,
    )
    if response.status_code >= 400:
        # Keep remote failures serializable across differing local/remote httpx versions.
        detail = response.text[:500].replace("\n", " ")
        if response.status_code in {400, 401, 402, 403, 404, 422}:
            raise RuntimeError(
                f"NON_RETRYABLE: ElevenLabs HTTP {response.status_code}. "
                f"Check API credits, subscription, voice access, and model access. {detail}"
            )
        raise RuntimeError(f"ElevenLabs HTTP {response.status_code}: {detail}")
    pcm = response.content
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 24_000, len(pcm) // 2, "NONE", "not compressed"))
        wav.writeframes(pcm)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    metadata.write_text(json.dumps({"dependency_hash": dependency_hash,
                                    "provider": "elevenlabs", "voice_id": voice_id,
                                    "model_id": model_id}, indent=2))
    production_volume.commit()
    return {"path": str(path), "provider": "elevenlabs", "sample_rate": 24_000,
            "duration": (len(pcm) // 2) / 24_000, "cached": False,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "characters": len(text)}
