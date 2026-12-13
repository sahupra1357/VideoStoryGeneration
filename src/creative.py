from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .manifest_validator import ProductionManifest
from .state_manager import StateManager

CATEGORIES = {
    "C01": "Life Lessons and Wisdom", "C02": "Silence, Solitude and Inner Peace",
    "C03": "Human Psychology and Behavior", "C04": "Relationships and Human Connection",
    "C05": "Time, Memories and Nostalgia", "C06": "Personal Growth and Self-Discovery",
    "C07": "Adversity, Resilience and Healing", "C08": "Spirituality, Faith and Hope",
    "C09": "Stoicism and Practical Philosophy", "C10": "Gratitude and Appreciation",
    "C11": "Happiness and Meaningful Living", "C12": "Letting Go and Moving Forward",
    "C13": "Nature-Based Philosophical Metaphors", "C14": "Untold Human Stories",
    "C15": "Modern Life and Existential Reflection",
    "C16": "Self-Respect and Emotional Boundaries", "C17": "Aging, Regret and Perspective",
    "C18": "Quiet Motivation and Discipline",
}
MOODS = {
    "M01": "Peaceful and calming", "M02": "Deeply philosophical",
    "M03": "Melancholic and nostalgic", "M04": "Bittersweet",
    "M05": "Hopeful and healing", "M06": "Thought-provoking",
    "M07": "Quietly motivational", "M08": "Emotionally powerful",
    "M09": "Spiritual and reflective", "M10": "Lonely and introspective",
    "M11": "Warm and comforting", "M12": "Mysterious and contemplative",
    "M13": "Dark but meaningful", "M14": "Heartwarming",
    "M15": "Profound and transformative",
}
FORMATS = {
    "F01": "Direct philosophical reflection", "F02": "Short fictional emotional story",
    "F03": "Nature-based metaphor", "F04": "Conversation between two characters",
    "F05": "An elderly person's reflection", "F06": "A surprising psychological observation",
    "F07": "A question followed by a meaningful answer", "F08": "A letter or message",
    "F09": "A childhood memory", "F10": "A contrast between two perspectives",
    "F11": "An unexpected realization", "F12": "Automatic format selection",
}


@dataclass(frozen=True)
class CreativeEndpoint:
    name: str
    model: str
    base_endpoint: str


def creative_endpoints() -> dict[str, CreativeEndpoint]:
    result = {}
    for name in ("kimi", "glm", "deepseek"):
        prefix = f"CREATIVE_LLM_{name.upper()}"
        model, endpoint = os.getenv(f"{prefix}_MODEL"), os.getenv(f"{prefix}_BASE_ENDPOINT")
        if model and endpoint:
            result[name] = CreativeEndpoint(name, model, endpoint.rstrip("/"))
    return result


class CreativeClient:
    def __init__(self, endpoint: CreativeEndpoint, api_key: str, timeout: float = 300,
                 fallbacks: list[CreativeEndpoint] | None = None) -> None:
        self.endpoint = endpoint
        self.endpoints = [endpoint, *(fallbacks or [])]
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_environment(cls, provider: str | None = None) -> CreativeClient:
        provider = provider or os.getenv("CREATIVE_LLM_PROVIDER", "kimi")
        endpoints = creative_endpoints()
        if provider not in endpoints:
            raise ValueError(f"creative provider {provider!r} is not configured")
        api_key = os.getenv("CREATIVE_LLM_API_KEY", "")
        if not api_key:
            raise ValueError("CREATIVE_LLM_API_KEY is required in .env")
        fallback_order = [item.strip() for item in
                          os.getenv("CREATIVE_LLM_FALLBACK_ORDER", "kimi,glm,deepseek").split(",")]
        fallbacks = [endpoints[name] for name in fallback_order
                     if name in endpoints and name != provider]
        return cls(endpoints[provider], api_key,
                   float(os.getenv("CREATIVE_LLM_TIMEOUT_SECONDS", "300")), fallbacks)

    def complete_json(self, system: str, prompt: str) -> Any:
        failures = []
        for endpoint in self.endpoints:
            try:
                response = httpx.post(
                    f"{endpoint.base_endpoint}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"model": endpoint.model, "temperature": 0.7,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": prompt}]},
                    timeout=self.timeout,
                )
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"HTTP {response.status_code}: {response.text[:500]}"
                    )
                content = response.json()["choices"][0]["message"]["content"]
                match = re.search(r"```(?:json)?\s*(.*?)```", content, re.DOTALL)
                self.endpoint = endpoint
                return json.loads(match.group(1) if match else content)
            except (httpx.HTTPError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
                failures.append(f"{endpoint.name}: {type(exc).__name__}: {exc}")
        raise RuntimeError("all creative endpoints failed: " + " | ".join(failures))


class CreativeStudio:
    def __init__(self, root: Path, client: CreativeClient) -> None:
        self.root = root
        self.client = client
        self.state = StateManager(root / "output" / ".state" / "production.sqlite3")

    def topics(self, category: str, mood: str) -> tuple[str, list[dict[str, Any]]]:
        session_id = f"creative_{uuid.uuid4().hex[:12]}"
        system = "You create original philosophical short-video concepts. Return strict JSON only."
        history = self.state.creative_history()
        prior = [{"title": item.get("title"), "opening_hook": item.get("opening_hook"),
                  "visual_metaphor": item.get("visual_metaphor")}
                 for item in history[-100:]]
        prompt = f"""Generate exactly 10 distinct topics for category {category} and mood {mood}.
Return a JSON array. Every item must have: topic_id (T01..T10), title, opening_hook,
core_insight, emotional_mood, storytelling_format, visual_metaphor,
engagement_potential, originality_assessment, and creative_potential_score (1..10).
Do not quote or imitate existing creators. Do not repeat these prior concepts: {json.dumps(prior)}"""
        topics = self.client.complete_json(system, prompt)
        if not isinstance(topics, list) or len(topics) != 10:
            raise ValueError("creative endpoint must return exactly 10 topics")
        required = {"topic_id", "title", "opening_hook", "core_insight", "emotional_mood",
                    "storytelling_format", "visual_metaphor", "engagement_potential",
                    "originality_assessment", "creative_potential_score"}
        if any(not required <= set(item) for item in topics):
            raise ValueError("one or more topics are missing required fields")
        normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()  # noqa: E731
        existing_titles = {normalize(item.get("title")) for item in history}
        existing_hooks = {normalize(item.get("opening_hook")) for item in history}
        new_titles = [normalize(item["title"]) for item in topics]
        new_hooks = [normalize(item["opening_hook"]) for item in topics]
        if (len(set(new_titles)) != 10 or len(set(new_hooks)) != 10
                or set(new_titles) & existing_titles or set(new_hooks) & existing_hooks):
            raise ValueError("creative provider returned duplicate title or opening hook")
        self.state.create_creative_session(session_id, self.client.endpoint.name, category, mood)
        self.state.save_topics(session_id, topics)
        return session_id, topics

    def more_topics(self, session_id: str) -> tuple[str, list[dict[str, Any]]]:
        session = self.state.creative_session(session_id)
        if not session:
            raise ValueError(f"unknown creative session: {session_id}")
        return self.topics(str(session.get("category") or "automatic"),
                           str(session.get("mood") or "automatic"))

    def generate_manifest(self, session_id: str, topic_id: str,
                          project_id: str) -> ProductionManifest:
        topic = self.state.select_topic(session_id, topic_id)
        schema = ProductionManifest.model_json_schema()
        style = (self.root / "config" / "styles" / "CNP_V1.json").read_text()
        system = "You are a production-manifest author. Return one strict JSON object only."
        prompt = f"""Create a complete 45-60 second production manifest for this topic:
{json.dumps(topic)}
Project ID must be {project_id}. Preserve CNP_V1 exactly using this style lock: {style}
The object must validate against this JSON Schema: {json.dumps(schema)}
Use 10-16 continuous scenes, exact narration coverage, safe relative output paths,
complete bibles, captions, thumbnails, publishing metadata, hashtags and QA assumptions."""
        payload = self.client.complete_json(system, prompt)
        error: Exception | None = None
        for revision in range(3):
            try:
                return ProductionManifest.model_validate(payload)
            except Exception as exc:
                error = exc
                if revision == 2:
                    break
                payload = self.client.complete_json(
                    system,
                    "Correct this manifest without changing its creative intent. This is bounded "
                    f"revision {revision + 1} of 2. Validation error: {exc}. "
                    f"Schema: {json.dumps(schema)}. Manifest: {json.dumps(payload)}",
                )
        assert error is not None
        raise error

    def generate_manifest_from_brief(self, brief: str, project_id: str,
                                     hints: dict[str, Any] | None = None) -> ProductionManifest:
        """Format A: expand a free-text Markdown brief into a schema-valid manifest.

        Unlike ``generate_manifest`` this needs no topic session. The project ID, the CNP_V1
        style lock, output paths and asset statuses are fixed by code, not chosen by the model.
        """
        from .markdown_input import apply_fixed_fields, load_style

        style = load_style(self.root)
        schema = ProductionManifest.model_json_schema()
        hints = {key: value for key, value in (hints or {}).items() if value not in (None, "")}
        duration = hints.pop("duration", None) or "45-60"
        system = "You are a production-manifest author. Return one strict JSON object only."
        prompt = f"""Create a complete {duration} second production manifest from this author brief.
Follow the brief's idea, tone and notes closely; do not change its core message.
Author settings: {json.dumps(hints, default=str)}
Brief (Markdown):
{brief}

Project ID must be {project_id}. Preserve CNP_V1 exactly using this style lock: {json.dumps(style)}
The object must validate against this JSON Schema: {json.dumps(schema)}
Use 10-16 continuous scenes, exact narration coverage, safe relative output paths,
complete bibles, captions, thumbnails, publishing metadata, hashtags and QA assumptions.
asset_status values must all be "pending"."""
        payload = apply_fixed_fields(self.client.complete_json(system, prompt), project_id, style)
        for revision in range(3):
            try:
                return ProductionManifest.model_validate(payload)
            except Exception as exc:
                if revision == 2:
                    raise
                corrected = self.client.complete_json(
                    system,
                    "Correct this manifest without changing its creative intent. This is bounded "
                    f"revision {revision + 1} of 2. Validation error: {exc}. "
                    f"Schema: {json.dumps(schema)}. Manifest: {json.dumps(payload)}",
                )
                payload = apply_fixed_fields(corrected, project_id, style)
        raise AssertionError("unreachable")
