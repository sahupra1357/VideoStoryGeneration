from pathlib import Path

import pytest

from src.providers.base_provider import ImageProvider


class FailingProvider(ImageProvider):
    def generate(self, prompt: str, output: Path, *, seed: int, **kwargs):
        raise RuntimeError("provider failed")


def test_provider_failure_is_not_hidden(tmp_path):
    with pytest.raises(RuntimeError, match="provider failed"):
        FailingProvider().generate("prompt", tmp_path / "x.png", seed=1)
