from __future__ import annotations

import json
from pathlib import Path

import modal

from .common import app, cpu_base_image, production_volume, safe_id

tts_image = (cpu_base_image
             .uv_pip_install("kokoro>=0.9,<1", "misaki[en]>=0.9,<1")
             .add_local_python_source("src"))


@app.cls(image=tts_image, volumes={"/production": production_volume}, timeout=900,
         scaledown_window=30, max_containers=1)
class KokoroWorker:
    @modal.enter()
    def load(self) -> None:
        from kokoro import KPipeline
        self.pipeline = KPipeline(lang_code="a")

    @modal.method()
    def synthesize(self, text: str, project_id: str, voice: str = "am_michael",
                   dependency_hash: str = "", speed: float = 0.85) -> dict[str, object]:
        import numpy as np
        import soundfile as sf
        project_id = safe_id(project_id)
        if not text.strip():
            raise ValueError("narration text is empty")
        path = Path("/production") / project_id / "audio" / "narration.wav"
        metadata = path.with_suffix(".metadata.json")
        production_volume.reload()
        if path.is_file() and metadata.is_file():
            saved = json.loads(metadata.read_text())
            if saved.get("dependency_hash") == dependency_hash:
                info = sf.info(path)
                return {"path": str(path), "provider": "kokoro", "sample_rate": info.samplerate,
                        "duration": info.duration, "cached": True,
                        "dependency_hash": dependency_hash}
        if not 0.7 <= speed <= 1.2:
            raise ValueError("Kokoro speed must be between 0.7 and 1.2")
        chunks = [audio for _, _, audio in self.pipeline(text, voice=voice, speed=speed)]
        audio = np.concatenate(chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.wav")
        sf.write(temporary, audio, 24_000)
        temporary.replace(path)
        metadata.write_text(json.dumps({"dependency_hash": dependency_hash, "voice": voice,
                                        "speed": speed,
                                        "text_length": len(text)}, indent=2))
        production_volume.commit()
        return {"path": str(path), "provider": "kokoro", "sample_rate": 24000,
                "duration": len(audio) / 24_000, "cached": False,
                "dependency_hash": dependency_hash}
