from pathlib import Path

from src.config import configured_provider_credentials, load_project_env
from src.modal_workers.alignment_worker import transcript_similarity
from src.provenance import build_provenance
from src.state_manager import StateManager


def test_transcript_similarity_normalizes_punctuation():
    assert transcript_similarity("The ocean—waits.", "the ocean waits") == 1.0
    assert transcript_similarity("completely different", "the ocean waits") < 0.5


def test_project_env_is_loaded_without_override(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GEMINI_API_KEY=from-file\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    load_project_env(tmp_path)
    assert configured_provider_credentials("gemini")


def test_cache_round_trip(tmp_path):
    state = StateManager(tmp_path / "state.sqlite3")
    state.cache_put("key", "/production/file", "abc")
    assert state.cache_get("key")["checksum"] == "abc"


def test_provenance_selects_only_active_providers(root: Path):
    report = build_provenance(root, {
        "image": "flux", "animation": "wan", "alignment": "whisperx", "tts": "elevenlabs"
    })
    assert "flux" in report["models"]
    assert "elevenlabs" in report["services"]
    assert "legal advice" in report["notice"]
