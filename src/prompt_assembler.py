from __future__ import annotations

from dataclasses import dataclass

from .manifest_validator import ProductionManifest, Scene

FLUX_STYLE_CORE = (
    "CNP_V1 cinematic nostalgic philosophy illustration, hand-painted gouache and subtle "
    "watercolor paper texture, sophisticated semi-realistic adult character, natural anatomy, "
    "understated facial features and restrained emotion, muted desaturated cinematic palette, "
    "atmospheric perspective, soft natural light, meaningful negative space, matte 35mm grain, "
    "quiet visual poetry, vertical 9:16 composition"
)
FLUX_EXCLUSIONS = (
    "No words, captions, logos, signatures or watermark. No photorealism, glossy 3D, chibi, "
    "large anime eyes, neon saturation, thick outlines, anatomy errors, extra fingers, duplicate "
    "people, changed clothing, changed boat, melodramatic expression or clutter"
)


@dataclass(frozen=True)
class AssembledPrompt:
    source: str
    effective: str
    negative: str | None


def assemble_scene_prompt(
    manifest: ProductionManifest, scene: Scene, *, supports_negative_prompt: bool
) -> AssembledPrompt:
    characters = {x.id: x.description for x in manifest.character_bible}
    objects = {x.id: x.description for x in manifest.object_bible}
    environments = {x.id: x.description for x in manifest.environment_bible}
    references = [*(characters[x] for x in scene.character_ids), *(objects[x] for x in scene.object_ids)]
    references.append(environments[scene.environment_id])
    # FLUX has a 256-token conditioning limit. Preserve the authoritative full prompts in the
    # source manifest and prompt sidecar, while prioritizing identity, composition, environment,
    # core style, and exclusions in the effective model prompt.
    positive = ". ".join([scene.image_prompt, *references, FLUX_STYLE_CORE])
    if supports_negative_prompt:
        return AssembledPrompt(scene.image_prompt, positive, manifest.master_negative_prompt)
    return AssembledPrompt(scene.image_prompt, positive + ". " + FLUX_EXCLUSIONS, None)
