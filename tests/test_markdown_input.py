import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src import cli
from src.creative import CreativeEndpoint, CreativeStudio
from src.manifest_validator import load_manifest
from src.markdown_input import (
    MarkdownInputError,
    build_script_manifest,
    load_markdown_input,
    load_style,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "input" / "examples"


class _FakeCreativeClient:
    endpoint = CreativeEndpoint("fake", "fake-model", "https://example.invalid/v1")

    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts: list[str] = []

    def complete_json(self, system, prompt):
        self.prompts.append(prompt)
        return next(self.responses)


def _llm_payload(root: Path) -> dict:
    payload = load_manifest(root / "input" / "production_manifest.json").model_dump(mode="json")
    payload["project_id"] = "WRONG_ID"  # the model is not trusted to keep fixed fields
    payload["master_style_prompt"] = "drifted style"
    payload["output"] = {"project_dir": "elsewhere"}
    return payload


def test_detects_brief_and_script_formats():
    assert load_markdown_input(EXAMPLES / "brief_example.md").kind == "brief"
    assert load_markdown_input(EXAMPLES / "script_example.md").kind == "script"


def test_script_example_builds_valid_continuous_manifest(root: Path):
    doc = load_markdown_input(EXAMPLES / "script_example.md")
    manifest = build_script_manifest(doc, load_style(root))
    assert manifest.project_id == "CNP_T07_001"
    assert manifest.video_title == "The Seed Doesn't See the Tree"
    assert [s.scene_id for s in manifest.scenes] == [f"SCENE_{i:03}" for i in range(1, 7)]
    assert manifest.scenes[1].start_seconds == manifest.scenes[0].end_seconds
    assert manifest.target_duration_seconds == 45
    assert manifest.narration.clean.startswith("A seed has no idea")
    assert manifest.scenes[-1].transition == "fade_to_black_0.3s"
    assert manifest.thumbnail.primary.text == ["KEEP", "GROWING"]
    assert manifest.sound_effects[1] == {"name": "wind", "start": 0.0, "end": 45.0,
                                         "level_dbfs": -34.0, "fade_out_seconds": 4.0}
    assert manifest.output.final_video == "output/CNP_T07_001/output/final_video.mp4"


def test_script_fills_defaults_for_omitted_optional_fields(root: Path, tmp_path: Path):
    source = tmp_path / "minimal.md"
    source.write_text("""---
project_id: MINIMAL_001
---
# Minimal

## Environments
### ENV_001
An empty beach at dawn.

## Scene 1
- duration: 4
- narration: The tide always returns.
- image: Wide empty beach at dawn.
- motion: Slow push.
""", encoding="utf-8")
    manifest = build_script_manifest(load_markdown_input(source), load_style(root))
    scene = manifest.scenes[0]
    assert scene.environment_id == "ENV_001"
    assert scene.caption_text == "THE TIDE ALWAYS RETURNS."
    assert scene.negative_prompt == manifest.master_negative_prompt
    assert manifest.hashtags["youtube"][0] == "#Shorts"


def test_rejects_scene_without_duration(root: Path, tmp_path: Path):
    source = tmp_path / "bad.md"
    source.write_text("---\nproject_id: BAD_001\n---\n# Bad\n## Environments\n### ENV_001\nSea.\n"
                      "## Scene 1\n- narration: Hi.\n- image: Sea.\n- motion: Drift.\n",
                      encoding="utf-8")
    with pytest.raises(MarkdownInputError, match="duration"):
        build_script_manifest(load_markdown_input(source), load_style(root))


def test_rejects_markdown_without_front_matter(tmp_path: Path):
    source = tmp_path / "plain.md"
    source.write_text("# Just a title\n", encoding="utf-8")
    with pytest.raises(MarkdownInputError, match="front matter"):
        load_markdown_input(source)


def test_brief_forces_fixed_fields_over_llm_output(root: Path):
    client = _FakeCreativeClient([_llm_payload(root)])
    doc = load_markdown_input(EXAMPLES / "brief_example.md")
    manifest = CreativeStudio(root, client).generate_manifest_from_brief(
        doc.body, doc.project_id, {"duration": 55})
    assert manifest.project_id == "CNP_T06_001"
    assert manifest.master_style_prompt == load_style(root)["master_style_prompt"]
    assert manifest.output.workspace == "output/CNP_T06_001"
    assert "The River Doesn't Argue With the Rock" in client.prompts[0]


def test_brief_retries_invalid_llm_output(root: Path):
    broken = _llm_payload(root)
    broken["scenes"] = []
    client = _FakeCreativeClient([broken, _llm_payload(root)])
    manifest = CreativeStudio(root, client).generate_manifest_from_brief("idea", "CNP_RETRY_001")
    assert manifest.project_id == "CNP_RETRY_001"
    assert "revision 1 of 2" in client.prompts[1]


def test_cli_from_md_writes_reuses_and_protects_manifest(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "produce", lambda **kwargs: calls.append(kwargs))
    source = tmp_path / "story.md"
    source.write_text((EXAMPLES / "script_example.md").read_text(), encoding="utf-8")
    output = tmp_path / "story.json"
    runner = CliRunner()
    args = ["from-md", "--input", str(source), "--output", str(output)]

    first = runner.invoke(cli.app, [*args, "--generate-only"])
    assert first.exit_code == 0, first.output
    assert json.loads((tmp_path / "story.source.json").read_text())["format"] == "script"
    assert calls == []

    second = runner.invoke(cli.app, [*args, "--fixture"])
    assert second.exit_code == 0, second.output
    assert "reusing" in second.output
    assert calls == [{"manifest": output, "mode": "economy", "fixture": True}]

    source.write_text(source.read_text().replace("NO IDEA", "NOTHING YET"), encoding="utf-8")
    changed = runner.invoke(cli.app, [*args, "--generate-only"])
    assert changed.exit_code != 0
    assert "--regenerate" in changed.output

    rebuilt = runner.invoke(cli.app, [*args, "--generate-only", "--regenerate"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "NOTHING YET" in output.read_text()


def test_cli_from_md_asks_before_billable_run(tmp_path: Path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "produce", lambda **kwargs: calls.append(kwargs))
    source = tmp_path / "story.md"
    source.write_text((EXAMPLES / "script_example.md").read_text(), encoding="utf-8")
    args = ["from-md", "--input", str(source), "--output", str(tmp_path / "story.json"),
            "--mode", "balanced"]
    declined = CliRunner().invoke(cli.app, args, input="n\n")
    assert declined.exit_code != 0
    assert calls == []
    accepted = CliRunner().invoke(cli.app, [*args, "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert calls[0]["mode"] == "balanced" and calls[0]["fixture"] is False
