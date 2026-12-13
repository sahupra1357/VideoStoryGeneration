from src.manifest_validator import load_manifest
from src.prompt_assembler import assemble_scene_prompt


def test_flux_effective_prompt_prioritizes_style_identity_and_exclusions(root):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    result = assemble_scene_prompt(manifest, manifest.scenes[0], supports_negative_prompt=False)
    assert result.source == manifest.scenes[0].image_prompt
    assert "CNP_V1" in result.effective
    assert "No words, captions, logos" in result.effective
    assert manifest.character_bible[0].description in result.effective
    assert len(result.effective.split()) < 220
    assert result.negative is None


def test_negative_capable_provider_keeps_separate_negative(root):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    result = assemble_scene_prompt(manifest, manifest.scenes[0], supports_negative_prompt=True)
    assert result.negative == manifest.scenes[0].negative_prompt
