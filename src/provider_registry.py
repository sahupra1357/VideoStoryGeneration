from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str
    implementation: str | None
    factory: bool
    resource: str
    configuration: dict[str, Any]


class ProviderRegistry:
    """Allow-listed YAML registry; arbitrary imports are never accepted from manifests."""

    def __init__(self, specs: dict[str, ProviderSpec]) -> None:
        self.specs = specs

    @classmethod
    def load(cls, path: Path) -> ProviderRegistry:
        config = yaml.safe_load(path.read_text())
        specs = {}
        for name, item in config.get("providers", {}).items():
            specs[name] = ProviderSpec(
                name=name, kind=str(item.get("kind", "service")),
                implementation=item.get("implementation"),
                factory=bool(item.get("factory", False)),
                resource=str(item.get("resource", "cpu")), configuration=dict(item),
            )
        return cls(specs)

    def require(self, name: str, kind: str | None = None) -> ProviderSpec:
        if name not in self.specs:
            raise ValueError(f"unknown configured provider: {name}")
        spec = self.specs[name]
        if kind and spec.kind != kind:
            raise ValueError(f"provider {name} has kind {spec.kind}, expected {kind}")
        return spec

    def callable(self, name: str, kind: str) -> Any:
        spec = self.require(name, kind)
        if not spec.implementation:
            raise ValueError(f"provider {name} has no callable implementation")
        module_name, object_path = spec.implementation.split(":", 1)
        module = importlib.import_module(module_name)
        parts = object_path.split(".")
        value = getattr(module, parts[0])
        if spec.factory:
            value = value()
        for part in parts[1:]:
            value = getattr(value, part)
        return value

    def validate_modes(self, config: dict[str, Any]) -> list[str]:
        """Return configuration errors without importing heavyweight worker modules."""
        errors: list[str] = []
        special = {
            ("animation", "ffmpeg"),
            ("alignment", "whisper"),
            ("alignment", "whisperx"),
        }
        for mode, selections in config.get("modes", {}).items():
            for kind in ("image", "tts", "animation", "alignment", "renderer"):
                name = selections.get(kind)
                if not name:
                    errors.append(f"{mode}.{kind} is not configured")
                    continue
                if (kind, name) in special:
                    continue
                spec = self.specs.get(name)
                if spec is None:
                    errors.append(f"{mode}.{kind} references unknown provider {name}")
                elif spec.kind != kind:
                    errors.append(
                        f"{mode}.{kind} provider {name} has kind {spec.kind}"
                    )
                elif kind in {"image", "animation"} and not spec.implementation:
                    errors.append(f"{mode}.{kind} provider {name} has no implementation")
        return errors
