from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ENV_KEYS = {
    "huggingface": ("HF_TOKEN",),
    "elevenlabs": ("ELEVENLABS_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "kling": ("KLING_ACCESS_KEY", "KLING_SECRET_KEY"),
    "seedance": ("SEEDANCE_API_KEY",),
    "creative_llm": ("CREATIVE_LLM_API_KEY",),
}


def load_project_env(root: Path, *, override: bool = False) -> Path:
    """Load the ignored project .env once; values are never copied into images."""
    path = root / ".env"
    load_dotenv(path, override=override)
    return path


def load_settings(root: Path) -> dict[str, Any]:
    import os

    load_project_env(root)
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    overrides = {
        ("elevenlabs", "voice_id"): os.getenv("ELEVENLABS_VOICE_ID"),
        ("elevenlabs", "model_id"): os.getenv("ELEVENLABS_MODEL_ID"),
        ("external_providers", "gemini", "model"): os.getenv("GEMINI_IMAGE_MODEL"),
        ("external_providers", "kling", "model"): os.getenv("KLING_MODEL"),
        ("external_providers", "seedance", "model"): os.getenv("SEEDANCE_MODEL"),
    }
    for path, value in overrides.items():
        if not value:
            continue
        target = settings
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return settings


def configured_provider_credentials(provider: str) -> bool:
    """Return whether all required environment variables for a provider are present."""
    import os

    keys = ENV_KEYS.get(provider, ())
    if provider == "gemini":
        return any(os.getenv(key) for key in keys)
    return bool(keys) and all(os.getenv(key) for key in keys)


def billable_authorized(settings: dict[str, Any], environment_value: str | None) -> bool:
    return (settings["budget"].get("billable_execution_authorized") is True
            and (environment_value or "false").lower() == "true")
