"""Markdown authoring input for production manifests.

Two formats are accepted. An optional YAML front-matter block (``--- ... ---``) holds
settings; ``project_id`` is derived from the file name or title when it is not set there.

* ``brief`` (Format A): a free-text idea. A creative LLM expands it into a full manifest
  (see ``CreativeStudio.generate_manifest_from_brief``).
* ``script`` (Format B): scenes, bibles and narration written by the author. It is converted
  to a manifest deterministically, with no LLM call; omitted optional sections get defaults.

The format is taken from ``format:`` in the front matter, otherwise it is ``script`` when the
body contains a ``## Scene ...`` heading and ``brief`` when it does not.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from .manifest_validator import ID_RE, ProductionManifest

FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
SCENE_HEADING_RE = re.compile(r"^scene\b", re.IGNORECASE)
BULLET_RE = re.compile(r"^[-*][ \t]+([A-Za-z][A-Za-z0-9 _-]*?)[ \t]*:[ \t]*(.*)$")
SOUND_EFFECT_RE = re.compile(
    r"^(?P<start>\d+(?:\.\d+)?)\s*-\s*(?P<end>\d+(?:\.\d+)?)"
    r"(?:\s*,\s*(?P<level>-?\d+(?:\.\d+)?)\s*(?:dB(?:FS)?)?)?"
    r"(?:\s*,\s*fade\s*(?P<fade>\d+(?:\.\d+)?))?\s*$",
    re.IGNORECASE,
)

DEFAULT_CAPTION_COLOR = "#D1C0A3"
DEFAULT_ANIMATION_ALTERNATIVE = "Slow zoom 1.00 to 1.05."
GENERIC_FILE_NAMES = {
    "brief", "idea", "ideas", "story", "script", "input", "untitled", "new", "draft", "notes",
    "readme", "video", "test", "temp", "tmp", "my_idea", "my_story", "my_video",
}
ASSET_STAGES = ("references", "images", "narration", "music", "sound_effects",
                "animations", "thumbnails", "final_video")


class MarkdownInputError(ValueError):
    """Raised when a Markdown input cannot be turned into a valid manifest."""


@dataclass
class Section:
    level: int
    title: str
    lines: list[str] = field(default_factory=list)
    children: list[Section] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()


@dataclass
class MarkdownInput:
    path: Path
    kind: str
    meta: dict[str, Any]
    body: str
    title: str | None
    sections: list[Section]
    sha256: str

    @property
    def project_id(self) -> str:
        return self.resolve_project_id()[0]

    def resolve_project_id(self) -> tuple[str, str]:
        """Return (project_id, where it came from).

        Order: ``project_id`` in the front matter (used as written), then the file name, then
        the ``# Title`` heading, then the first words of the text. Generic file names such as
        ``brief.md`` or ``idea.md`` are skipped so they do not all map to the same project.
        """
        explicit = str(self.meta.get("project_id") or "").strip()
        if explicit:
            if not ID_RE.fullmatch(explicit):
                raise MarkdownInputError(
                    f"{self.path}: project_id {explicit!r} must start with a capital letter and use "
                    "only capitals, digits and underscores (3-64 characters)")
            return explicit, "front matter"
        stem = self.path.stem
        candidates = []
        if _key(stem) not in GENERIC_FILE_NAMES:
            candidates.append((stem, "file name"))
        title = str(self.meta.get("video_title") or self.meta.get("title") or self.title or "")
        candidates.append((title, "title"))
        candidates.append((" ".join(re.findall(r"[A-Za-z0-9]+", self.body)[:6]), "text"))
        for value, origin in candidates:
            derived = derive_project_id(value)
            if derived:
                return derived, origin
        raise MarkdownInputError(
            f"{self.path}: could not derive a project_id; add 'project_id: MY_VIDEO_001' "
            "in a --- block at the top")

    def section(self, *names: str) -> Section | None:
        wanted = {_key(name) for name in names}
        return next((s for s in self.sections if _key(s.title) in wanted), None)


def derive_project_id(value: str) -> str:
    """Turn free text into a valid project ID, or return '' if it has no usable characters."""
    words = re.findall(r"[A-Za-z0-9]+", value)
    if not words:
        return ""
    derived = "_".join(words).upper()
    if not derived[0].isalpha():
        derived = f"VID_{derived}"
    derived = derived[:64].rstrip("_")
    return derived if ID_RE.fullmatch(derived) else ""


def _key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_markdown_input(path: Path) -> MarkdownInput:
    raw = path.read_text(encoding="utf-8")
    match = FRONT_MATTER_RE.match(raw)
    meta: Any = {}
    if match:  # the settings block is optional
        try:
            meta = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError as exc:
            raise MarkdownInputError(f"{path}: invalid front matter: {exc}") from None
        if not isinstance(meta, dict):
            raise MarkdownInputError(f"{path}: front matter must be a key: value mapping")
    meta = {_key(str(k)): v for k, v in meta.items()}
    body = raw[match.end():] if match else raw
    if not body.strip():
        raise MarkdownInputError(f"{path}: the file has no text after the settings block")
    title, sections = _parse_sections(body)
    kind = str(meta.get("format") or "").strip().lower()
    if not kind:
        kind = "script" if any(SCENE_HEADING_RE.match(s.title) for s in sections) else "brief"
    if kind not in {"brief", "script"}:
        raise MarkdownInputError(f"{path}: format must be 'brief' or 'script', got {kind!r}")
    return MarkdownInput(path, kind, meta, body.strip(), title, sections,
                         hashlib.sha256(raw.encode("utf-8")).hexdigest())


def _parse_sections(body: str) -> tuple[str | None, list[Section]]:
    """Split the body into level-2 sections, each holding its level-3 children."""
    title: str | None = None
    sections: list[Section] = []
    current: Section | None = None
    child: Section | None = None
    in_fence = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            level, text = len(match.group(1)), match.group(2).strip()
            if level == 1:
                title = title or text
                current = child = None
                continue
            if level == 2:
                current, child = Section(2, text), None
                sections.append(current)
                continue
            if level == 3 and current is not None:
                child = Section(3, text)
                current.children.append(child)
                continue
        target = child or current
        if target is not None:
            target.lines.append(line)
    return title, sections


def _fields(text: str) -> tuple[dict[str, str], str]:
    """Read '- key: value' bullets (with indented continuation lines) and leftover prose."""
    fields: dict[str, str] = {}
    prose: list[str] = []
    last: str | None = None
    for line in text.splitlines():
        match = BULLET_RE.match(line.strip()) if not line.startswith((" ", "\t")) else None
        if match:
            last = _key(match.group(1))
            fields[last] = match.group(2).strip()
        elif last and line.startswith((" ", "\t")) and line.strip():
            fields[last] = f"{fields[last]} {line.strip()}".strip()
        else:
            last = None
            if line.strip():
                prose.append(line.strip())
    return fields, " ".join(prose).strip()


def _first(fields: dict[str, str], *names: str) -> str:
    for name in names:
        value = fields.get(name, "").strip()
        if value:
            return value
    return ""


def _id_list(value: str) -> list[str]:
    return [item.strip() for item in re.split(r"[,\s]+", value) if item.strip()]


def _palette(value: str) -> list[str]:
    return re.findall(r"#[0-9A-Fa-f]{6}\b", value)


def _number(value: Any, label: str) -> float:
    try:
        return float(str(value).strip().removesuffix("s"))
    except ValueError:
        raise MarkdownInputError(f"{label} must be a number of seconds, got {value!r}") from None


def _bible(doc: MarkdownInput, names: tuple[str, ...]) -> list[dict[str, Any]]:
    section = doc.section(*names)
    if section is None:
        return []
    entries = []
    for child in section.children:
        fields, prose = _fields(child.text)
        description = _first(fields, "description") or prose
        if not description:
            raise MarkdownInputError(f"{names[0]} entry {child.title!r} has no description")
        entries.append({
            "id": child.title.split()[0].strip(),
            "description": description,
            "reference_prompt": _first(fields, "reference", "reference_prompt") or None,
            "palette": _palette(_first(fields, "palette")),
        })
    return entries


def build_script_manifest(doc: MarkdownInput, style: dict[str, Any]) -> ProductionManifest:
    """Convert a Format B script into a validated manifest without any model call."""
    meta = doc.meta
    project_id = doc.project_id
    title = str(meta.get("video_title") or meta.get("title") or doc.title or "").strip()
    if not title:
        raise MarkdownInputError("script needs a title: '# Title' heading or video_title in front matter")
    characters = _bible(doc, ("characters", "character_bible"))
    objects = _bible(doc, ("objects", "object_bible"))
    environments = _bible(doc, ("environments", "environment_bible"))
    if not environments:
        raise MarkdownInputError("script needs an '## Environments' section with at least one '### ENV_...' entry")
    default_env = environments[0]["id"] if len(environments) == 1 else ""

    scene_sections = [s for s in doc.sections if SCENE_HEADING_RE.match(s.title)]
    if not scene_sections:
        raise MarkdownInputError("script has no '## Scene ...' sections")
    scenes: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    clock = 0.0
    for index, section in enumerate(scene_sections, start=1):
        fields, _ = _fields(section.text)
        label = f"{section.title!r}"
        scene_id = f"SCENE_{index:03}"
        if "duration" not in fields:
            raise MarkdownInputError(f"{label} is missing '- duration: <seconds>'")
        duration = _number(fields["duration"], f"{label} duration")
        narration = _first(fields, "narration")
        image = _first(fields, "image", "image_prompt")
        motion = _first(fields, "motion", "motion_prompt")
        environment = _first(fields, "environment", "environment_id") or default_env
        missing = [name for name, value in (("narration", narration), ("image", image),
                                            ("motion", motion), ("environment", environment))
                   if not value]
        if missing:
            raise MarkdownInputError(f"{label} is missing: {', '.join(missing)}")
        caption = _first(fields, "caption", "caption_text") or " ".join(narration.split()[:4]).upper()
        start, end = round(clock, 3), round(clock + duration, 3)
        scenes.append({
            "scene_id": scene_id,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": duration,
            "narration_text": narration,
            "emotional_purpose": _first(fields, "purpose", "emotional_purpose") or "Advance the story.",
            "character_ids": _id_list(_first(fields, "characters", "character_ids")),
            "object_ids": _id_list(_first(fields, "objects", "object_ids")),
            "environment_id": environment,
            "image_prompt": image,
            "effective_image_prompt": None,
            "negative_prompt": _first(fields, "negative", "negative_prompt") or style["master_negative_prompt"],
            "image_filename": f"images/scene_{index:03}.png",
            "motion_prompt": motion,
            "animation_alternative": _first(fields, "alternative", "animation_alternative") or DEFAULT_ANIMATION_ALTERNATIVE,
            "caption_text": caption,
            "transition": _first(fields, "transition") or "cut",
        })
        inset = 0.5 if duration > 1.5 else 0.0
        captions.append({
            "caption_id": f"CAP_{index:03}", "start_seconds": round(start + inset, 3),
            "end_seconds": round(end - inset, 3), "text": caption,
            "color": DEFAULT_CAPTION_COLOR, "font_size": 85, "position": "upper-middle",
            "rotation": 0, "animation": "fade",
        })
        clock += duration
    narration_text = " ".join(scene["narration_text"] for scene in scenes)

    music_fields, music_prose = _fields(doc.section("music").text if doc.section("music") else "")
    music: dict[str, Any] = {
        "description": _first(music_fields, "description") or music_prose
        or "Original minimalist felt piano and soft ambient pads; no vocals.",
        "license_requirement": "original or appropriately licensed",
    }
    if _first(music_fields, "tempo", "tempo_bpm"):
        music["tempo_bpm"] = _number(_first(music_fields, "tempo", "tempo_bpm"), "music tempo")
    music["starting_level_dbfs"] = (_number(_first(music_fields, "level", "starting_level_dbfs"), "music level")
                                    if _first(music_fields, "level", "starting_level_dbfs") else -24)

    sound_effects = []
    effects_section = doc.section("sound_effects", "sound effects", "sfx")
    for name, value in (_fields(effects_section.text)[0] if effects_section else {}).items():
        match = SOUND_EFFECT_RE.match(value)
        if not match:
            raise MarkdownInputError(
                f"sound effect {name!r}: expected '<start>-<end>[, <level>dB][, fade <s>]', got {value!r}")
        effect: dict[str, Any] = {"name": name, "start": float(match["start"]),
                                  "end": float(match["end"]),
                                  "level_dbfs": float(match["level"]) if match["level"] else -30.0}
        if match["fade"]:
            effect["fade_out_seconds"] = float(match["fade"])
        sound_effects.append(effect)

    thumb_fields, _ = _fields(doc.section("thumbnail").text if doc.section("thumbnail") else "")
    thumb_text = [part.strip() for part in (_first(thumb_fields, "text") or title.upper()).split("/")
                  if part.strip()]
    alternative_text = _first(thumb_fields, "alternative_text", "alternative") or title.upper()
    thumbnail = {
        "primary": {"concept": _first(thumb_fields, "concept") or scenes[0]["image_prompt"],
                    "text": thumb_text if len(thumb_text) > 1 else thumb_text[0]},
        "alternatives": [{"concept": _first(thumb_fields, "alternative_concept") or scenes[-1]["image_prompt"],
                          "text": alternative_text}],
        "generate_art_without_text": True,
        "central_crop_safe": True,
    }
    colors = _palette(_first(thumb_fields, "colors", "text_colors"))
    if colors:
        thumbnail["primary"]["text_colors"] = colors

    pub_fields, _ = _fields(doc.section("publishing").text if doc.section("publishing") else "")
    summary = " ".join(scene["narration_text"] for scene in scenes[-2:])
    publishing = {
        "facebook": _first(pub_fields, "facebook") or narration_text,
        "facebook_short": _first(pub_fields, "facebook_short") or summary,
        "instagram": _first(pub_fields, "instagram") or narration_text,
        "youtube_title": _first(pub_fields, "youtube_title") or title,
        "youtube_description": _first(pub_fields, "youtube_description") or narration_text,
        "pinned_comment": _first(pub_fields, "pinned_comment") or f"What does \"{title}\" mean to you?",
    }

    tag_fields, _ = _fields(doc.section("hashtags").text if doc.section("hashtags") else "")
    defaults = {"facebook": "#LifeLessons #Philosophy #InnerPeace",
                "instagram": "#PhilosophicalStories #SelfGrowth #VisualStorytelling",
                "youtube": "#Shorts #Philosophy #LifeLessons"}
    hashtags = {}
    for platform, fallback in defaults.items():
        tags = re.findall(r"#\w+", tag_fields.get(platform) or tag_fields.get("all") or fallback)
        hashtags[platform] = tags or re.findall(r"#\w+", fallback)

    voice = {"provider": str(meta.get("voice_provider") or "kokoro"),
             "voice": str(meta.get("voice") or "am_michael"),
             "language": str(meta.get("language") or "en-US"),
             "wpm": int(meta.get("wpm") or 130),
             "delivery": str(meta.get("delivery") or "warm, restrained")}
    workspace = f"output/{project_id}"
    payload = {
        "schema_version": "1.0",
        "project_id": project_id,
        "video_title": title,
        "topic_category": str(meta.get("topic_category") or meta.get("category") or "Custom"),
        "emotional_mood": str(meta.get("emotional_mood") or meta.get("mood") or "Custom"),
        "storytelling_format": str(meta.get("storytelling_format") or "F12 Automatic format selection"),
        "target_duration_seconds": round(clock, 3),
        "aspect_ratio": "9:16",
        "resolution": {"width": 1080, "height": 1920},
        "fps": int(meta.get("fps") or 30),
        "visual_style_id": style["style_id"],
        "visual_style_version": style["version"],
        "master_style_prompt": style["master_style_prompt"],
        "master_negative_prompt": style["master_negative_prompt"],
        "narration": {"clean": narration_text, "expressive": narration_text},
        "voice_settings": voice,
        "character_bible": characters,
        "object_bible": objects,
        "environment_bible": environments,
        "scenes": scenes,
        "captions": captions,
        "music_direction": music,
        "sound_effects": sound_effects,
        "thumbnail": thumbnail,
        "publishing_metadata": publishing,
        "hashtags": hashtags,
        "quality_assessment": {"score_is_subjective": True, "media_qa_completed": False,
                               "source": "markdown script"},
        "assumptions": [f"Authored as a Markdown script: {doc.path.name}.",
                        "Fields not written in the script use documented defaults."],
        "asset_status": dict.fromkeys(ASSET_STAGES, "pending"),
        "output": {"workspace": workspace,
                   "final_video": f"{workspace}/output/final_video.mp4",
                   "qa_report": f"{workspace}/qa_report.json",
                   "cost_report": f"{workspace}/cost_report.json"},
    }
    return validate_payload(payload)


def apply_fixed_fields(payload: dict[str, Any], project_id: str,
                       style: dict[str, Any]) -> dict[str, Any]:
    """Overwrite fields an LLM must not choose: project id, style lock, paths and statuses."""
    if not isinstance(payload, dict):
        raise MarkdownInputError("creative provider did not return a JSON object manifest")
    workspace = f"output/{project_id}"
    payload = dict(payload)
    payload.update({
        "schema_version": "1.0",
        "project_id": project_id,
        "aspect_ratio": "9:16",
        "resolution": {"width": 1080, "height": 1920},
        "visual_style_id": style["style_id"],
        "visual_style_version": style["version"],
        "master_style_prompt": style["master_style_prompt"],
        "master_negative_prompt": style["master_negative_prompt"],
        "asset_status": dict.fromkeys(ASSET_STAGES, "pending"),
        "output": {"workspace": workspace,
                   "final_video": f"{workspace}/output/final_video.mp4",
                   "qa_report": f"{workspace}/qa_report.json",
                   "cost_report": f"{workspace}/cost_report.json"},
    })
    return payload


def validate_payload(payload: dict[str, Any]) -> ProductionManifest:
    try:
        return ProductionManifest.model_validate(payload)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in error['loc']) or 'manifest'}: {error['msg']}"
            for error in exc.errors()
        )
        raise MarkdownInputError(f"generated manifest is invalid: {problems}") from None


def load_style(root: Path, style_id: str = "CNP_V1") -> dict[str, Any]:
    return json.loads((root / "config" / "styles" / f"{style_id}.json").read_text(encoding="utf-8"))
