from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

from .common import app, external_image, gemini_secret, production_volume, safe_asset, safe_id


@app.function(image=external_image, secrets=[gemini_secret],
              volumes={"/production": production_volume}, timeout=900, max_containers=2)
def generate_gemini_image(prompt: str, project_id: str, asset_id: str,
                          model: str = "gemini-2.5-flash-image", seed: int = 42,
                          output_kind: str = "images", dependency_hash: str = "",
                          reference_paths: list[str] | None = None,
                          negative_prompt: str | None = None,
                          **unused: object) -> dict[str, object]:
    from google import genai
    from google.genai import types

    project_id, asset_id = safe_id(project_id), safe_asset(asset_id)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("NON_RETRYABLE: GEMINI_API_KEY or GOOGLE_API_KEY is required")
    response = genai.Client(api_key=api_key).models.generate_content(
        model=model,
        contents=[prompt],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    data = next((part.inline_data.data for candidate in response.candidates
                 for part in candidate.content.parts if part.inline_data), None)
    if not data:
        raise RuntimeError("Gemini returned no image payload")
    output = Path("/production") / project_id / "images" / f"{asset_id}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    image = Image.open(io.BytesIO(data)).convert("RGB")
    target_ratio = 864 / 1536
    current_ratio = image.width / image.height
    if current_ratio > target_ratio:
        new_width = round(image.height * target_ratio)
        left = (image.width - new_width) // 2
        image = image.crop((left, 0, left + new_width, image.height))
    else:
        new_height = round(image.width / target_ratio)
        top = (image.height - new_height) // 2
        image = image.crop((0, top, image.width, top + new_height))
    image = image.resize((864, 1536), Image.Resampling.LANCZOS)
    image.save(output, format="PNG")
    normalized = output.read_bytes()
    production_volume.commit()
    return {"path": str(output), "model": model, "provider": "gemini",
            "sha256": hashlib.sha256(normalized).hexdigest()}
