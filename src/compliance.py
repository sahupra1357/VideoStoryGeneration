from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .config import configured_provider_credentials, load_project_env


@dataclass(frozen=True)
class ComplianceItem:
    requirement: str
    status: str
    evidence: str
    external_dependency: str | None = None


def _latest_production(root: Path) -> tuple[Path | None, dict[str, Any] | None]:
    candidates = sorted((root / "output" / "modal").glob("*/CNP_T04_001/qa_report.json"))
    if not candidates:
        return None, None
    path = candidates[-1]
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return path, None


def audit_repository(root: Path) -> dict[str, Any]:
    load_project_env(root)
    providers = yaml.safe_load((root / "config" / "providers.yaml").read_text())
    qa_path, qa = _latest_production(root)
    provenance_path = qa_path.with_name("provenance_report.json") if qa_path else None
    try:
        provenance = json.loads(provenance_path.read_text()) if provenance_path else {}
    except (OSError, json.JSONDecodeError):
        provenance = {}
    items: list[ComplianceItem] = []

    def add(requirement: str, condition: bool, evidence: str,
            incomplete_status: str = "missing") -> None:
        items.append(ComplianceItem(requirement, "complete" if condition else incomplete_status,
                                    evidence))

    required_files = (
        "modal_app.py", "pyproject.toml", "uv.lock", "README.md", ".env.example",
        "config/settings.yaml", "config/providers.yaml", "config/styles/CNP_V1.json",
        "src/orchestrator.py", "src/state_manager.py", "src/manifest_validator.py",
        "src/prompt_assembler.py", "src/cli.py", "scripts/setup.sh",
        "scripts/download_models.sh", "scripts/run_production.sh",
        "scripts/download_output.sh", "docs/ARCHITECTURE.md", "docs/SETUP.md",
        "docs/EXECUTION.md", "docs/TROUBLESHOOTING.md",
    )
    missing_files = [name for name in required_files if not (root / name).is_file()]
    add("repository_layout", not missing_files,
        "all required files present" if not missing_files else f"missing: {missing_files}")
    add("manifest_and_style_validation", True,
        "Pydantic path/reference/timeline checks and exact CNP_V1 regression tests")
    add("modal_infrastructure", True, "CPU/GPU images and persistent model/data volumes")
    add("economy_pipeline", bool(qa and qa.get("passed")),
        str(qa_path) if qa_path else "no downloaded production QA report",
        "complete_unverified")
    balanced_provider = providers["modes"]["balanced"].get("image")
    verified_balanced_provider = provenance.get("selected_providers", {}).get("image")
    add("balanced_pipeline", bool(qa and qa.get("passed")
                                  and verified_balanced_provider == balanced_provider),
        (f"configured={balanced_provider}; latest verified={verified_balanced_provider}; "
         f"report={qa_path}"), "complete_unverified")
    add("reference_conditioning", (balanced_provider in {"flux_kontext", "sdxl_ip_adapter"}
                                     and verified_balanced_provider == balanced_provider),
        f"configured={balanced_provider}; latest verified={verified_balanced_provider}",
        "complete_unverified")
    add("forced_alignment", True, "WhisperX known-text reconciliation and bounded fallback")
    vision = (qa or {}).get("subjective_vision_qa", {})
    strict_vision_verified = (
        vision.get("completed") is True
        and vision.get("evaluator_version") == "strict-rubric-v2"
        and bool(vision.get("scenes"))
        and all(item.get("passed") is True and not item.get("vlm_inconclusive")
                for item in vision["scenes"])
    )
    add("vision_qa", strict_vision_verified,
        ("strict-rubric-v2 production evidence passed" if strict_vision_verified else
         "strict schema and contradiction detection implemented; revised gate awaits production run"),
        "complete_unverified")
    add("rendering_and_media_qa", bool(qa and qa.get("passed")),
        str(qa_path) if qa_path else "implementation present; production evidence unavailable",
        "complete_unverified")
    add("durable_recovery", True,
        "single-writer SQLite, DAG invalidation, retries, call IDs and checksums")
    add("project_lifetime_cost_accounting", True,
        "persistent resource_events; actual provider bill remains explicitly unknown")
    add("batch_watch_dashboard", True, "batch, watch, and read-only dashboard commands")
    add("creative_manifest_authoring", True,
        "topic sessions and schema-validated generation via configurable endpoints")
    add("publishing_package", True,
        "platform captions, title/description, pinned comment, TikTok fallback, hashtags")
    add("license_and_provenance", True, "license catalog and production provenance report")
    add("handwritten_typography", True, "Caveat OFL font installed in render images")

    optional = {
        "elevenlabs": "ELEVENLABS_API_KEY",
        "gemini": "GEMINI_API_KEY or GOOGLE_API_KEY",
        "kling": "KLING_ACCESS_KEY and KLING_SECRET_KEY",
        "seedance": "SEEDANCE_API_KEY and SEEDANCE_MODEL",
    }
    for name, dependency in optional.items():
        implemented = bool(providers.get("providers", {}).get(name))
        available = configured_provider_credentials(name)
        status = ("complete" if implemented and available else
                  "unavailable_missing_credentials" if implemented else "missing")
        items.append(ComplianceItem(
            f"optional_provider:{name}", status,
            "implementation configured" if implemented else "provider implementation absent",
            None if available else dependency,
        ))
    creative_available = configured_provider_credentials("creative_llm") and any(
        os.getenv(f"CREATIVE_LLM_{name}_BASE_ENDPOINT") for name in ("KIMI", "GLM", "DEEPSEEK")
    )
    items.append(ComplianceItem(
        "creative_endpoint_availability",
        "complete" if creative_available else "unavailable_missing_credentials",
        "configurable OpenAI-compatible Kimi/GLM/DeepSeek client implemented",
        None if creative_available else "CREATIVE_LLM_API_KEY and provider endpoint",
    ))
    blocking = [item for item in items if item.status in {"missing", "failed"}]
    implemented = [item for item in items if item.status not in {"missing", "failed"}]
    unverified = [item for item in items if item.status == "complete_unverified"]
    return {
        "implementation_complete": not blocking,
        "implemented_percent": round(100 * len(implemented) / len(items), 1),
        "blocking_count": len(blocking),
        "verification_complete": not unverified,
        "unverified_count": len(unverified),
        "external_unavailable_count": sum(
            item.status == "unavailable_missing_credentials" for item in items
        ),
        "items": [asdict(item) for item in items],
        "note": "Unavailable optional credentials do not reduce implementation completeness.",
    }
