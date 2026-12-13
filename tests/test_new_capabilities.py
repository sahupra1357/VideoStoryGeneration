from pathlib import Path

from src.creative import CreativeEndpoint, CreativeStudio
from src.manifest_validator import load_manifest
from src.modal_workers.alignment_worker import reconcile_known_text
from src.modal_workers.vision_qa_worker import assess_scene_rubric
from src.orchestrator import ProductionOrchestrator
from src.provider_registry import ProviderRegistry
from src.state_manager import StateManager


def test_known_text_reconciliation_reports_and_interpolates_missing_words():
    result = reconcile_known_text(
        "the quiet ocean waits",
        [{"word": "the", "start": 0.0, "end": 0.2, "score": 0.9},
         {"word": "ocean", "start": 0.5, "end": 0.8, "score": 0.8},
         {"word": "waits", "start": 0.9, "end": 1.2, "score": 0.9}],
        1.2,
    )
    assert [word["word"] for word in result["words"]] == ["the", "quiet", "ocean", "waits"]
    assert result["interpolated_word_count"] == 1
    assert result["mismatches"][0]["operation"] == "delete"


def test_provider_registry_loads_allowlisted_image_worker(root: Path):
    registry = ProviderRegistry.load(root / "config" / "providers.yaml")
    assert registry.require("flux", "image").factory
    assert registry.require("gemini", "image").resource == "external"
    wan = registry.require("wan", "animation")
    assert wan.factory
    assert wan.implementation == "src.modal_workers.video_worker:WanWorker.animate"
    import yaml
    config = yaml.safe_load((root / "config" / "providers.yaml").read_text())
    assert registry.validate_modes(config) == []


def test_provider_registry_reports_bad_mode_configuration(root: Path):
    import yaml
    registry = ProviderRegistry.load(root / "config" / "providers.yaml")
    config = yaml.safe_load((root / "config" / "providers.yaml").read_text())
    config["modes"]["balanced"]["animation"] = "missing-provider"
    assert "unknown provider" in registry.validate_modes(config)[0]


def test_modal_images_install_caveat_without_unavailable_debian_package(root: Path):
    common = (root / "src" / "modal_workers" / "common.py").read_text()
    remotion = (root / "src" / "modal_workers" / "remotion_worker.py").read_text()
    for source in (common, remotion):
        assert '"fonts-caveat"' not in source
        assert "59745e818ef7973e11e70cb1358d0e902b56c5fc" in source
        assert "Caveat-Bold.ttf" in source


def test_optional_provider_sdks_are_not_imported_at_module_startup(root: Path):
    external_video = (
        root / "src" / "modal_workers" / "external_video_worker.py"
    ).read_text().splitlines()
    assert "import httpx" not in external_video[:15]
    assert "import jwt" not in external_video[:15]


def test_visual_qa_failures_produce_concrete_zero_count_corrections():
    prompt = ProductionOrchestrator._corrective_image_prompt(
        "A wide ocean wave",
        {"vlm_assessment": {"failed_fields": ["character_count_ok", "object_count_ok"]},
         "vlm": {"issues": []}},
        expected_characters=0,
        expected_objects=0,
    )
    assert "zero people" in prompt
    assert "zero boats" in prompt


def test_vision_rubric_rejects_boolean_issue_contradiction():
    payload = {
        "scene_relevant": True,
        "composition_matches": True,
        "character_count_ok": True,
        "object_count_ok": True,
        "anatomy_ok": True,
        "no_watermark": True,
        "no_generated_text": True,
        "style_adherent": True,
        "prohibited_objects_absent": True,
        "issues": ["This does not align with the requested scene and contains a sailboat."],
    }
    result = assess_scene_rubric(payload, ["sailboat"])
    assert result["passed"] is False
    assert result["contradiction_patterns"]


def test_vision_rubric_requires_complete_schema():
    result = assess_scene_rubric({"scene_relevant": True, "issues": []})
    assert result["passed"] is False
    assert "composition_matches" in result["missing_fields"]


def test_vision_rubric_marks_unexplained_negative_booleans_inconclusive():
    payload = {field: True for field in (
        "scene_relevant", "composition_matches", "character_count_ok", "object_count_ok",
        "anatomy_ok", "no_watermark", "no_generated_text", "style_adherent",
        "prohibited_objects_absent",
    )}
    payload.update({"character_count_ok": False, "anatomy_ok": False, "issues": []})
    result = assess_scene_rubric(payload)
    assert result["passed"] is True
    assert result["inconclusive"] is True
    assert result["failed_fields"] == ["character_count_ok", "anatomy_ok"]


def test_dependency_graph_invalidates_transitively(tmp_path):
    state = StateManager(tmp_path / "state.sqlite3")
    for task in ("image:1", "animation:1", "render"):
        state.set_task("PROJECT_1", task, "completed", task)
    state.add_dependencies("PROJECT_1", "animation:1", ["image:1"])
    state.add_dependencies("PROJECT_1", "render", ["animation:1"])
    assert state.invalidate_dependents("PROJECT_1", ["image:1"]) == 3
    assert {item["state"] for item in state.tasks("PROJECT_1")} == {"pending"}


def test_resource_events_and_provider_jobs_survive_restart(tmp_path):
    path = tmp_path / "state.sqlite3"
    state = StateManager(path)
    state.record_resource_event("PROJECT_1", "image:1", "gpu:A100-80GB", 2.5,
                                "completed", "fc-123")
    state.save_provider_job("PROJECT_1", "animation:1", "kling", "job-123",
                            "submitted", {"scene": "SCENE_001"})
    reopened = StateManager(path)
    assert reopened.resource_events("PROJECT_1")[0]["duration_seconds"] == 2.5
    job = reopened.provider_jobs("PROJECT_1")[0]
    assert job["provider_job_id"] == "job-123"
    assert job["status"] == "submitted"


def test_watcher_fingerprint_state_survives_restart(tmp_path):
    path = tmp_path / "state.sqlite3"
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    state = StateManager(path)
    assert state.automation_input_needs_processing(manifest, "hash-1")
    state.set_automation_input(manifest, "hash-1", "completed", "PROJECT_1")
    assert not StateManager(path).automation_input_needs_processing(manifest, "hash-1")
    assert StateManager(path).automation_input_needs_processing(manifest, "hash-2")
    StateManager(path).set_automation_input(manifest, "hash-2", "failed", "PROJECT_1")
    assert StateManager(path).automation_input_needs_processing(manifest, "hash-2")


class _FakeCreativeClient:
    endpoint = CreativeEndpoint("fake", "fake-model", "https://example.invalid/v1")

    def __init__(self, responses):
        self.responses = iter(responses)

    def complete_json(self, system, prompt):
        return next(self.responses)


def test_creative_topics_and_manifest_are_persisted(root: Path, tmp_path):
    topics = [{
        "topic_id": f"T{i:02}", "title": f"Title {i}", "opening_hook": f"Hook {i}",
        "core_insight": "Insight", "emotional_mood": "Hopeful",
        "storytelling_format": "Reflection", "visual_metaphor": "Ocean",
        "engagement_potential": "High", "originality_assessment": "Original",
        "creative_potential_score": 8,
    } for i in range(1, 11)]
    manifest = load_manifest(root / "input" / "production_manifest.json")
    payload = manifest.model_dump(mode="json")
    payload["project_id"] = "CNP_TEST_001"
    (tmp_path / "config" / "styles").mkdir(parents=True)
    (tmp_path / "config" / "styles" / "CNP_V1.json").write_text(
        (root / "config" / "styles" / "CNP_V1.json").read_text()
    )
    studio = CreativeStudio(tmp_path, _FakeCreativeClient([topics, payload]))
    session, returned = studio.topics("C13", "M15")
    assert len(returned) == 10
    generated = studio.generate_manifest(session, "T01", "CNP_TEST_001")
    assert generated.project_id == "CNP_TEST_001"
