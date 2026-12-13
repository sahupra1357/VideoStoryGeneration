from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def build_provenance(root: Path, selected: dict[str, Any]) -> dict[str, Any]:
    with (root / "config" / "licenses.yaml").open(encoding="utf-8") as handle:
        catalog = yaml.safe_load(handle)
    names = {str(selected.get(key)) for key in ("image", "animation", "alignment", "tts")}
    models = {name: catalog["models"][name] for name in names if name in catalog["models"]}
    services = {name: catalog["services"][name] for name in names if name in catalog["services"]}
    return {
        "selected_providers": selected,
        "models": models,
        "services": services,
        "fonts": catalog["fonts"],
        "audio": catalog["audio"],
        "notice": "Verify current upstream terms for the intended territory and commercial use; this report is not legal advice.",
    }
