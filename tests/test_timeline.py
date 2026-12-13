from src.manifest_validator import ProductionManifest, load_manifest
from src.orchestrator import ProductionOrchestrator


def test_timeline_resolves_to_measured_audio_duration(root, tmp_path):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    resolved = ProductionOrchestrator(tmp_path)._resolve_timeline(
        manifest, 63.217, {"method": "proportional-fallback", "words": []}
    )
    assert resolved.target_duration_seconds == 63.217
    assert resolved.scenes[-1].end_seconds == 63.217
    assert all(a.end_seconds == b.start_seconds for a, b in zip(resolved.scenes, resolved.scenes[1:]))
    assert ProductionManifest.model_validate(resolved.model_dump())
