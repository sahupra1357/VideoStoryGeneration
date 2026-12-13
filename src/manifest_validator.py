from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ID_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")


def safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value or "\\" in value:
        raise ValueError(f"unsafe relative path: {value!r}")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Resolution(StrictModel):
    width: int = Field(ge=64, le=8192)
    height: int = Field(ge=64, le=8192)


class Narration(StrictModel):
    clean: str = Field(min_length=1)
    expressive: str = Field(min_length=1)


class BibleEntry(StrictModel):
    id: str
    description: str = Field(min_length=1)
    reference_prompt: str | None = None
    palette: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_id(self) -> BibleEntry:
        if not ID_RE.fullmatch(self.id):
            raise ValueError(f"invalid bible id: {self.id}")
        return self


class Scene(StrictModel):
    scene_id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    narration_text: str = Field(min_length=1)
    emotional_purpose: str = Field(min_length=1)
    character_ids: list[str] = Field(default_factory=list)
    object_ids: list[str] = Field(default_factory=list)
    environment_id: str
    image_prompt: str = Field(min_length=1)
    effective_image_prompt: str | None = None
    negative_prompt: str = Field(min_length=1)
    image_filename: str
    motion_prompt: str = Field(min_length=1)
    animation_alternative: str = Field(min_length=1)
    caption_text: str = Field(min_length=1)
    transition: str

    @model_validator(mode="after")
    def validate_scene(self) -> Scene:
        if not re.fullmatch(r"SCENE_\d{3}", self.scene_id):
            raise ValueError("scene_id must match SCENE_NNN")
        if abs((self.end_seconds - self.start_seconds) - self.duration_seconds) > 0.01:
            raise ValueError(f"duration mismatch for {self.scene_id}")
        safe_relative_path(self.image_filename)
        return self


class Caption(StrictModel):
    caption_id: str
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    text: str = Field(min_length=1)
    color: str
    font_size: int = Field(ge=10, le=300)
    position: str
    rotation: float = Field(ge=-45, le=45)
    animation: str


class ThumbnailConcept(StrictModel):
    concept: str = Field(min_length=1)
    text: str | list[str]
    text_colors: list[str] | None = None

    @model_validator(mode="after")
    def validate_text(self) -> ThumbnailConcept:
        values = self.text if isinstance(self.text, list) else [self.text]
        if not values or any(not value.strip() for value in values):
            raise ValueError("thumbnail text must not be empty")
        if self.text_colors is not None and len(self.text_colors) not in {1, len(values)}:
            raise ValueError("thumbnail text_colors must contain one color or one per line")
        return self


class Thumbnail(StrictModel):
    primary: ThumbnailConcept
    alternatives: list[ThumbnailConcept] = Field(min_length=1)
    generate_art_without_text: bool
    central_crop_safe: bool


class PublishingMetadata(StrictModel):
    facebook: str = Field(min_length=1)
    facebook_short: str = Field(min_length=1)
    instagram: str = Field(min_length=1)
    youtube_title: str = Field(min_length=1)
    youtube_description: str = Field(min_length=1)
    pinned_comment: str = Field(min_length=1)


class OutputPaths(StrictModel):
    workspace: str
    final_video: str
    qa_report: str
    cost_report: str


class ProductionManifest(StrictModel):
    schema_version: Literal["1.0"]
    project_id: str
    video_title: str
    topic_category: str
    emotional_mood: str
    storytelling_format: str
    target_duration_seconds: float = Field(gt=0, le=3600)
    aspect_ratio: Literal["9:16"]
    resolution: Resolution
    fps: int = Field(ge=1, le=120)
    visual_style_id: Literal["CNP_V1"]
    visual_style_version: Literal["1.0"]
    master_style_prompt: str
    master_negative_prompt: str
    narration: Narration
    voice_settings: dict[str, Any]
    character_bible: list[BibleEntry]
    object_bible: list[BibleEntry]
    environment_bible: list[BibleEntry]
    scenes: list[Scene] = Field(min_length=1)
    captions: list[Caption]
    music_direction: dict[str, Any]
    sound_effects: list[dict[str, Any]]
    thumbnail: Thumbnail
    publishing_metadata: PublishingMetadata
    hashtags: dict[str, list[str]]
    quality_assessment: dict[str, Any]
    assumptions: list[str]
    asset_status: dict[str, str]
    output: OutputPaths

    @model_validator(mode="after")
    def validate_manifest(self) -> ProductionManifest:
        if not ID_RE.fullmatch(self.project_id):
            raise ValueError("invalid project_id")
        if len({s.scene_id for s in self.scenes}) != len(self.scenes):
            raise ValueError("duplicate scene IDs")
        known_characters = {x.id for x in self.character_bible}
        known_objects = {x.id for x in self.object_bible}
        known_environments = {x.id for x in self.environment_bible}
        previous_end = 0.0
        covered_text: list[str] = []
        for scene in self.scenes:
            if abs(scene.start_seconds - previous_end) > 0.01:
                raise ValueError(f"scene timeline gap/overlap before {scene.scene_id}")
            previous_end = scene.end_seconds
            if not set(scene.character_ids) <= known_characters:
                raise ValueError(f"unknown character reference in {scene.scene_id}")
            if not set(scene.object_ids) <= known_objects:
                raise ValueError(f"unknown object reference in {scene.scene_id}")
            if scene.environment_id not in known_environments:
                raise ValueError(f"unknown environment in {scene.scene_id}")
            covered_text.append(scene.narration_text.strip())
        if abs(previous_end - self.target_duration_seconds) > 0.01:
            raise ValueError("scene timeline does not match target duration")
        normalized = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
        if normalized(" ".join(covered_text)) != normalized(self.narration.clean):
            raise ValueError("scene narration does not cover clean narration exactly")
        for caption in self.captions:
            if caption.end_seconds <= caption.start_seconds:
                raise ValueError(f"invalid caption range: {caption.caption_id}")
            if caption.end_seconds > self.target_duration_seconds + 0.01:
                raise ValueError(f"caption exceeds duration: {caption.caption_id}")
        required_statuses = {
            "references", "images", "narration", "music", "sound_effects",
            "animations", "thumbnails", "final_video",
        }
        if not required_statuses <= self.asset_status.keys():
            raise ValueError("asset_status is missing required production stages")
        allowed_statuses = {"pending", "running", "validating", "completed", "failed",
                            "retrying", "blocked"}
        if any(value not in allowed_statuses for value in self.asset_status.values()):
            raise ValueError("asset_status contains an unsupported workflow state")
        required_hashtags = {"facebook", "instagram", "youtube"}
        if not required_hashtags <= self.hashtags.keys():
            raise ValueError("hashtags must include facebook, instagram, and youtube")
        if any(not tags or any(not tag.startswith("#") for tag in tags)
               for tags in self.hashtags.values()):
            raise ValueError("hashtag groups must contain non-empty #tags")
        for value in self.output.model_dump().values():
            safe_relative_path(value)
        return self


def load_manifest(path: Path) -> ProductionManifest:
    with path.open(encoding="utf-8") as handle:
        manifest = ProductionManifest.model_validate(json.load(handle))
    style_path = Path(__file__).resolve().parents[1] / "config" / "styles" / f"{manifest.visual_style_id}.json"
    if not style_path.is_file():
        raise ValueError(f"style lock not found: {manifest.visual_style_id}")
    style = json.loads(style_path.read_text(encoding="utf-8"))
    locked = {
        "visual_style_id": style.get("style_id"),
        "visual_style_version": style.get("version"),
        "master_style_prompt": style.get("master_style_prompt"),
        "master_negative_prompt": style.get("master_negative_prompt"),
    }
    actual = {key: getattr(manifest, key) for key in locked}
    if actual != locked:
        changed = [key for key in locked if actual[key] != locked[key]]
        raise ValueError(f"immutable style lock mismatch for {manifest.visual_style_id}: {', '.join(changed)}")
    return manifest
