
import pytest

from src.cost_control import estimate_mode
from src.manifest_validator import load_manifest
from src.modal_workers.render_worker import _artistic_ass
from src.orchestrator import ProductionOrchestrator
from src.state_manager import StateManager


def test_artistic_ass_contains_timed_styled_captions(root):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    ass = _artistic_ass([item.model_dump() for item in manifest.captions])
    assert "Caveat" in ass
    assert "Dialogue: 0,0:00:00.50,0:00:04.50" in ass
    assert r"\fad(200,180)" in ass
    assert r"\pos(540,300)" in ass
    assert "A THOUSAND STORMS" in ass


def test_project_registration_and_selective_invalidation(tmp_path):
    state = StateManager(tmp_path / "state.sqlite3")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    state.register_project("PROJECT_001", manifest, "economy")
    state.set_task("PROJECT_001", "image:SCENE_001", "completed", "hash")
    state.set_task("PROJECT_001", "animation:SCENE_001", "completed", "hash")
    assert state.project("PROJECT_001")["mode"] == "economy"
    assert state.invalidate_from("PROJECT_001", ("image:SCENE_001",)) == 1
    assert state.task("PROJECT_001", "image:SCENE_001")["state"] == "pending"


def test_all_modes_resolve_without_source_changes(root, tmp_path):
    orchestrator = ProductionOrchestrator(tmp_path)
    orchestrator.root = root
    economy = orchestrator._resolve_mode("economy")
    balanced = orchestrator._resolve_mode("balanced")
    premium = orchestrator._resolve_mode("premium")
    custom = orchestrator._resolve_mode("custom")
    assert economy["animation"] == "ffmpeg"
    assert balanced["alignment"] == "whisperx"
    assert premium["tts"] in {"kokoro", "elevenlabs"}
    if premium["tts"] == "kokoro":
        assert premium["tts_requested"] == "elevenlabs"
    else:
        assert premium["elevenlabs"]["voice_id"]
    assert custom["image"] == "flux"


def test_mode_costs_are_conservative():
    economy = estimate_mode(12, "economy").total
    balanced = estimate_mode(12, "balanced").total
    premium = estimate_mode(12, "premium").total
    assert economy < balanced < premium


def test_whisper_word_boundaries_drive_resolved_timeline(root, tmp_path):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    words = manifest.narration.clean.split()
    alignment = {"method": "whisper-word-timestamps", "words": [
        {"word": word, "start": index * 0.4, "end": (index + 1) * 0.4}
        for index, word in enumerate(words)
    ]}
    resolved = ProductionOrchestrator(tmp_path)._resolve_timeline(
        manifest, len(words) * 0.4, alignment
    )
    first_words = len(manifest.scenes[0].narration_text.split())
    assert resolved.scenes[0].end_seconds == pytest.approx(first_words * 0.4)
    assert "whisper-word-timestamps" in resolved.assumptions[-1]
