import json

import pytest
from pydantic import ValidationError

from src.manifest_validator import ProductionManifest, load_manifest


def test_t04_roundtrip_and_style_lock(root):
    manifest = load_manifest(root / "input" / "production_manifest.json")
    style = json.loads((root / "config" / "styles" / "CNP_V1.json").read_text())
    assert manifest.project_id == "CNP_T04_001"
    assert len(manifest.scenes) == 12
    assert manifest.master_style_prompt == style["master_style_prompt"]
    assert manifest.master_negative_prompt == style["master_negative_prompt"]
    assert ProductionManifest.model_validate_json(manifest.model_dump_json()) == manifest


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(project_id="../../bad"),
    lambda d: d["scenes"][1].update(scene_id="SCENE_001"),
    lambda d: d["scenes"][0].update(image_filename="../escape.png"),
    lambda d: d["scenes"][3].update(start_seconds=20),
    lambda d: d["scenes"][0].update(character_ids=["CHAR_MISSING"]),
])
def test_rejects_malformed_or_unsafe_manifest(root, mutation):
    data = json.loads((root / "input" / "production_manifest.json").read_text())
    mutation(data)
    with pytest.raises((ValidationError, ValueError)):
        ProductionManifest.model_validate(data)


def test_rejects_missing_asset_reference(root):
    data = json.loads((root / "input" / "production_manifest.json").read_text())
    data["scenes"][0]["environment_id"] = "ENV_MISSING"
    with pytest.raises(ValidationError, match="unknown environment"):
        ProductionManifest.model_validate(data)


def test_load_rejects_modified_cnp_style_lock(root, tmp_path):
    data = json.loads((root / "input" / "production_manifest.json").read_text())
    data["master_style_prompt"] += " changed"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="immutable style lock mismatch"):
        load_manifest(path)


@pytest.mark.parametrize(("field", "mutation"), [
    ("thumbnail", lambda value: value.pop("primary")),
    ("publishing_metadata", lambda value: value.pop("youtube_title")),
    ("hashtags", lambda value: value.pop("youtube")),
    ("asset_status", lambda value: value.pop("final_video")),
    ("output", lambda value: value.pop("qa_report")),
])
def test_rejects_incomplete_delivery_contract(root, field, mutation):
    data = json.loads((root / "input" / "production_manifest.json").read_text())
    mutation(data[field])
    with pytest.raises(ValidationError):
        ProductionManifest.model_validate(data)
