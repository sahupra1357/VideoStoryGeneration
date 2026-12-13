from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProviderResult:
    path: Path
    metadata: dict[str, Any]


class ImageProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, output: Path, *, seed: int, **kwargs: Any) -> ProviderResult: ...


class TTSProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, output: Path, **kwargs: Any) -> ProviderResult: ...


class AlignmentProvider(ABC):
    @abstractmethod
    def align(self, text: str, audio: Path, **kwargs: Any) -> dict[str, Any]: ...


class MotionProvider(ABC):
    @abstractmethod
    def animate(self, image: Path, output: Path, *, duration: float, fps: int, **kwargs: Any) -> ProviderResult: ...


class RendererProvider(ABC):
    @abstractmethod
    def render(self, clips: list[Path], narration: Path, output: Path, **kwargs: Any) -> ProviderResult: ...


class MusicProvider(ABC):
    @abstractmethod
    def compose(self, direction: dict[str, Any], output: Path, **kwargs: Any) -> ProviderResult: ...


class SFXProvider(ABC):
    @abstractmethod
    def create(self, cue: dict[str, Any], output: Path, **kwargs: Any) -> ProviderResult: ...


class VisionQAProvider(ABC):
    @abstractmethod
    def inspect(self, asset: Path, rubric: dict[str, Any], **kwargs: Any) -> dict[str, Any]: ...


class ThumbnailProvider(ABC):
    @abstractmethod
    def create(self, artwork: Path, text: list[str], output: Path, **kwargs: Any) -> ProviderResult: ...
