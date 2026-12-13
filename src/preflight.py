from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import yaml

from .creative import creative_endpoints


def _check(url: str, *, headers: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        response = httpx.get(url, headers=headers, timeout=20, follow_redirects=True)
        return {"ok": response.status_code < 400, "status": response.status_code,
                "detail": response.text[:200] if response.status_code >= 400 else "accessible"}
    except Exception as exc:
        return {"ok": False, "status": None, "detail": f"{type(exc).__name__}: {exc}"}


def provider_preflight(settings: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    hf_token = os.getenv("HF_TOKEN", "")
    hf_headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None
    repositories = [settings["image_generation"]["model"], "openai/whisper-small"]
    providers_path = Path(__file__).resolve().parents[1] / "config" / "providers.yaml"
    providers = yaml.safe_load(providers_path.read_text()) if providers_path.is_file() else {}
    configured_images = {mode.get("image") for mode in providers.get("modes", {}).values()}
    conditioning = settings["image_generation"].get("reference_conditioning", {})
    selected_conditioners = set(configured_images)
    if conditioning.get("enabled"):
        selected_conditioners.add(conditioning.get("provider"))
    if "flux_kontext" in selected_conditioners:
        repositories.append("black-forest-labs/FLUX.1-Kontext-dev")
    if "sdxl_ip_adapter" in selected_conditioners:
        repositories.extend(["stabilityai/stable-diffusion-xl-base-1.0", "h94/IP-Adapter"])
    if settings.get("video_generation", {}).get("enabled"):
        repositories.append(settings["video_generation"]["model"])
    for repository in repositories:
        results[f"huggingface:{repository}"] = _check(
            f"https://huggingface.co/api/models/{repository}", headers=hf_headers
        )
    eleven_key = os.getenv("ELEVENLABS_API_KEY")
    if settings.get("elevenlabs", {}).get("enabled") and eleven_key:
        results["elevenlabs:voices"] = _check(
            "https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": eleven_key}
        )
        results["elevenlabs:models"] = _check(
            "https://api.elevenlabs.io/v1/models", headers={"xi-api-key": eleven_key}
        )
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if settings.get("external_providers", {}).get("gemini", {}).get("enabled") and gemini_key:
        results["gemini:models"] = _check(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={gemini_key}"
        )
    creative_key = os.getenv("CREATIVE_LLM_API_KEY")
    if creative_key:
        for name, endpoint in creative_endpoints().items():
            results[f"creative:{name}"] = _check(
                f"{endpoint.base_endpoint}/models",
                headers={"Authorization": f"Bearer {creative_key}"},
            )
    return results
