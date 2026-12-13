from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont

from .config import configured_provider_credentials, load_settings
from .manifest_validator import ProductionManifest, load_manifest
from .prompt_assembler import assemble_scene_prompt
from .provenance import build_provenance
from .provider_registry import ProviderRegistry
from .providers.audio_provider import ProceduralMusicProvider, ProceduralSFXProvider
from .providers.ffmpeg_provider import FFmpegMotionProvider, FFmpegRenderer, probe_media
from .providers.fixture_provider import FixtureImageProvider, FixtureTTSProvider
from .state_manager import StateManager, file_checksum, stable_hash


class ProductionOrchestrator:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.config_root = (root if (root / "config" / "settings.yaml").is_file()
                            else Path(__file__).resolve().parents[1])
        self.output_root = root / "output"
        self.state = StateManager(self.output_root / ".state" / "production.sqlite3")
        self.settings = load_settings(self.config_root)
        self.registry = ProviderRegistry.load(self.config_root / "config" / "providers.yaml")
        self.metrics: dict[str, Any] = {"calls": [], "retry_count": 0}

    def produce_fixture(self, manifest_path: Path) -> Path:
        manifest = load_manifest(manifest_path)
        workspace = self.output_root / manifest.project_id
        self._initialize_workspace(workspace, manifest_path, manifest)
        image_provider, tts_provider = FixtureImageProvider(), FixtureTTSProvider()
        motion_provider, renderer = FFmpegMotionProvider(), FFmpegRenderer()
        dependency = stable_hash(manifest.model_dump(mode="json"))

        narration_path = workspace / "audio" / "narration.wav"
        self._run_task(manifest, "narration", dependency, lambda: tts_provider.synthesize(
            manifest.narration.clean, narration_path, duration=manifest.target_duration_seconds).path)

        clips: list[Path] = []
        for index, scene in enumerate(manifest.scenes, start=1):
            prompt = assemble_scene_prompt(manifest, scene, supports_negative_prompt=False)
            image_path = workspace / scene.image_filename
            clip_path = workspace / "animation" / f"scene_{index:03}.mp4"
            scene_hash = stable_hash({"prompt": prompt.effective, "scene": scene.model_dump()})
            self._run_task(manifest, f"image:{scene.scene_id}", scene_hash,
                           lambda p=image_path, s=index, q=prompt: image_provider.generate(
                               q.effective, p, seed=42 + s, size=(540, 960)).path)
            self._run_task(manifest, f"animation:{scene.scene_id}", scene_hash,
                           lambda i=image_path, o=clip_path, d=scene.duration_seconds: motion_provider.animate(
                               i, o, duration=d, fps=manifest.fps, fixture=True).path)
            clips.append(clip_path)

        music_path = workspace / "audio" / "background_music.wav"
        sfx_path = workspace / "audio" / "sound_effects" / "environment.wav"
        ProceduralMusicProvider().compose(manifest.music_direction, music_path,
                                          duration=manifest.target_duration_seconds)
        ProceduralSFXProvider().create({"cues": manifest.sound_effects}, sfx_path,
                                       duration=manifest.target_duration_seconds)
        final_path = workspace / "output" / "final_video.mp4"
        self._run_task(manifest, "render", stable_hash([file_checksum(x) for x in clips]),
                       lambda: renderer.render(
                           clips, narration_path, final_path,
                           artistic_ass=workspace / "captions" / "artistic.ass",
                           caption_overlays=self._caption_overlays(workspace, manifest),
                           music=music_path, sfx=sfx_path,
                       ).path)
        self._write_qa(workspace, manifest, final_path)
        self._write_cost(workspace)
        return final_path

    def produce_modal(self, manifest_path: Path, mode: str = "economy") -> str:
        """Submit the economy production graph. Caller must enforce spend authorization."""
        # Importing the application module registers every worker on the shared App before the
        # context starts. Calls to .remote() outside this context are not hydrated by Modal.
        import modal_app

        manifest = load_manifest(manifest_path)
        providers = self._resolve_mode(mode)
        if providers.get("tts") == "elevenlabs":
            # Register the paid-provider function only for an explicitly enabled premium run.
            from .modal_workers import elevenlabs_worker  # noqa: F401
        self.state.register_project(manifest.project_id, manifest_path, mode)
        self.state.reconcile_stale(manifest.project_id)
        self.metrics = {"calls": [], "retry_count": 0, "mode": mode,
                        "vision_evaluator_version": "strict-rubric-v2",
                        "selected_providers": providers, "external_api_cost_usd": 0.0}
        self.metrics["external_api_cost_usd"] = self._estimate_external_cost(manifest, providers)
        try:
            with self._project_lock(manifest.project_id):
                with modal_app.app.run():
                    result = self._produce_modal_in_running_app(manifest_path, mode)
                self.state.set_project_state(manifest.project_id, "completed")
                return result
        except Exception:
            self.state.set_project_state(manifest.project_id, "failed")
            raise

    @contextmanager
    def _project_lock(self, project_id: str):
        """Prevent two local controllers from writing the same Modal project concurrently."""
        import fcntl

        path = self.output_root / ".state" / f"{project_id}.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"project {project_id} is already being produced") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _produce_modal_in_running_app(self, manifest_path: Path, mode: str) -> str:
        manifest = load_manifest(manifest_path)
        from .modal_workers.alignment_worker import (
            WhisperAlignmentWorker,
            WhisperXAlignmentWorker,
            proportional_alignment,
        )
        from .modal_workers.image_worker import FluxWorker
        from .modal_workers.layer_worker import DepthLayerWorker
        from .modal_workers.qa_worker import (
            finalize_reports,
            hash_project_assets,
            probe_output,
            validate_image,
        )
        from .modal_workers.render_worker import (
            animate_layered_scene,
            animate_scene,
            create_original_audio_bed,
            initialize_project,
            overlay_thumbnail_text,
            render_project,
        )
        from .modal_workers.tts_worker import KokoroWorker
        from .modal_workers.video_worker import WanWorker
        from .modal_workers.vision_qa_worker import VisionQAWorker

        manifest_hash = stable_hash(manifest.model_dump(mode="json"))
        selected_providers = self.metrics["selected_providers"]
        self._remote(manifest, "initialize", manifest_hash, initialize_project,
                     manifest.project_id, manifest.model_dump_json(indent=2), resource="cpu")
        legacy_narration_hash = stable_hash({"text": manifest.narration.clean,
                                             "voice": manifest.voice_settings,
                                             "provider": selected_providers["tts"],
                                             "provider_version": "kokoro-v2-speed-0.85"})
        narration_hash = stable_hash({"text": manifest.narration.clean,
                                      "voice": manifest.voice_settings,
                                      "provider": selected_providers["tts"],
                                      "provider_config": selected_providers.get("elevenlabs"),
                                      "provider_version": "v3"})
        if selected_providers["tts"] == "elevenlabs":
            from .modal_workers.elevenlabs_worker import synthesize_elevenlabs

            eleven = selected_providers["elevenlabs"]
            prior_narration = self.state.task(manifest.project_id, "narration")
            reuse_existing = bool(prior_narration
                                  and prior_narration["state"] == "completed"
                                  and prior_narration["dependency_hash"] in {
                                      narration_hash, legacy_narration_hash})
            tts = self._remote(
                manifest, "narration", narration_hash, synthesize_elevenlabs,
                manifest.project_id,
                (manifest.narration.expressive if eleven["model_id"] == "eleven_v3"
                 else manifest.narration.clean), eleven["voice_id"],
                eleven["model_id"], narration_hash, reuse_existing, resource="cpu",
            )
        elif selected_providers["tts"] == "kokoro":
            tts = self._remote(
                manifest, "narration", narration_hash,
                KokoroWorker().synthesize, text=manifest.narration.clean,
                project_id=manifest.project_id,
                voice=manifest.voice_settings.get("voice", "am_michael"),
                dependency_hash=narration_hash, speed=0.85, resource="cpu",
            )
        else:
            tts_spec = self.registry.require(selected_providers["tts"], "tts")
            tts = self._remote(
                manifest, "narration", narration_hash,
                self.registry.callable(selected_providers["tts"], "tts"),
                text=manifest.narration.clean, project_id=manifest.project_id,
                voice=manifest.voice_settings.get("voice", ""),
                dependency_hash=narration_hash, speed=0.98, resource=tts_spec.resource,
            )
        duration = float(tts["duration"])
        try:
            if selected_providers["alignment"] == "whisperx":
                alignment_worker = WhisperXAlignmentWorker().align
                alignment_resource = "gpu:L4"
            elif selected_providers["alignment"] == "whisper":
                alignment_worker = WhisperAlignmentWorker().align
                alignment_resource = "gpu:L4"
            else:
                alignment_spec = self.registry.require(selected_providers["alignment"],
                                                       "alignment")
                alignment_worker = self.registry.callable(selected_providers["alignment"],
                                                          "alignment")
                alignment_resource = alignment_spec.resource
            alignment = self._remote(
                manifest, "alignment", stable_hash({
                    "audio": tts, "provider": selected_providers["alignment"],
                    "model": "whisper-small",
                }),
                alignment_worker, manifest.project_id, manifest.narration.clean,
                resource=alignment_resource,
            )
        except Exception:
            alignment = self._remote(
                manifest, "alignment:fallback", stable_hash({"text": manifest.narration.clean,
                                                               "duration": duration}),
                proportional_alignment, manifest.narration.clean, duration, manifest.project_id,
                resource="cpu",
            )
        resolved = self._resolve_timeline(manifest, duration, alignment)
        # Republish the resolved timeline before dependent rendering tasks.
        self._remote(manifest, "initialize:resolved", stable_hash(resolved.model_dump(mode="json")),
                     initialize_project, manifest.project_id,
                     resolved.model_dump_json(indent=2), True, resource="cpu")

        flux = FluxWorker()
        reference_specs = [
            *((f"character_{i:03}", item.description + " " + (item.reference_prompt or ""))
              for i, item in enumerate(manifest.character_bible, start=1)),
            *((f"object_{i:03}", item.description + " " + (item.reference_prompt or ""))
              for i, item in enumerate(manifest.object_bible, start=1)),
            *((f"environment_{i:03}", item.description + " " + (item.reference_prompt or ""))
              for i, item in enumerate(manifest.environment_bible, start=1)),
        ]
        reference_by_id = {
            **{item.id: f"references/character_{i:03}.png"
               for i, item in enumerate(manifest.character_bible, start=1)},
            **{item.id: f"references/object_{i:03}.png"
               for i, item in enumerate(manifest.object_bible, start=1)},
            **{item.id: f"references/environment_{i:03}.png"
               for i, item in enumerate(manifest.environment_bible, start=1)},
        }
        for index, (asset_id, prompt) in enumerate(reference_specs):
            reference_seed = 4242 if asset_id.startswith("character_") else 100 + index
            dep_hash = stable_hash({"prompt": prompt, "style": manifest.master_style_prompt,
                                    "model": "FLUX.1-schnell", "seed": reference_seed,
                                    "quality_version": "v2-compact-consistency"})
            self._remote(manifest, f"reference:{asset_id}", dep_hash, flux.generate,
                         prompt=prompt + " " + manifest.master_style_prompt,
                         project_id=manifest.project_id, asset_id=asset_id,
                         seed=reference_seed, output_kind="references",
                         dependency_hash=dep_hash, resource="gpu:A100-80GB",
                         reuse_completed=True)
            self._remote(manifest, f"validate:reference:{asset_id}", dep_hash, validate_image,
                         manifest.project_id, f"references/{asset_id}.png", 864, 1536,
                         resource="cpu", reuse_completed=True)
        reference_paths = [f"references/{asset_id}.png" for asset_id, _ in reference_specs]
        reference_hashes = self._remote(
            manifest, "reference:hashes", stable_hash(reference_specs), hash_project_assets,
            manifest.project_id, reference_paths, resource="cpu",
        )
        image_provider = selected_providers.get("image", "flux")
        image_spec = self.registry.require(image_provider, "image")
        image_callable = self.registry.callable(image_provider, "image")
        visual_qa = self.settings.get("quality", {}).get("vision", {})
        self.metrics["visual_qa"] = []
        animation_tasks = []
        animation_hashes: list[str] = []
        for index, scene in enumerate(resolved.scenes, start=1):
            prompt = assemble_scene_prompt(resolved, scene, supports_negative_prompt=False)
            scene_reference_paths = [reference_by_id[value] for value in (
                [*scene.character_ids, *scene.object_ids, scene.environment_id]
            )]
            scene_reference_hashes = {
                path: reference_hashes[path] for path in scene_reference_paths
            }
            image_seed = 4242 if scene.character_ids else 4200 + index
            image_hash = stable_hash({"prompt": prompt.effective, "provider": image_provider,
                                      "seed": image_seed, "style": resolved.visual_style_version,
                                      "reference_hashes": scene_reference_hashes,
                                      "quality_version": "v2-compact-consistency"})
            image_result = self._remote(
                manifest, f"image:{scene.scene_id}", image_hash, image_callable,
                prompt=prompt.effective, project_id=resolved.project_id,
                asset_id=f"scene_{index:03}", reference_paths=scene_reference_paths,
                seed=image_seed, output_kind="images", dependency_hash=image_hash,
                negative_prompt=(resolved.master_negative_prompt
                                 if image_provider == "sdxl_ip_adapter" else None),
                model=self.settings.get("external_providers", {}).get(image_provider, {})
                .get("model"), resource=image_spec.resource,
                # This hash includes the provider, prompt, seed, style version, and every
                # reference checksum, so conditioned outputs are safe to reuse on resume.
                reuse_completed=True,
                dependencies=[f"reference:{Path(path).stem}" for path in scene_reference_paths],
            )
            self._remote(manifest, f"validate:image:{scene.scene_id}", image_hash,
                         validate_image, resolved.project_id, f"images/scene_{index:03}.png",
                         864, 1536, resource="cpu", reuse_completed=True)
            if visual_qa.get("enabled"):
                qa_result = self._remote(
                    manifest, f"vision-qa:{scene.scene_id}", stable_hash(image_result),
                    VisionQAWorker().evaluate_scene, resolved.project_id, index,
                    prompt.effective, scene_reference_paths,
                    visual_qa.get("prohibited_objects", []),
                    float(self.settings["image_generation"]["reference_conditioning"]
                          .get("minimum_similarity", 0.20)), resource="gpu:L4",
                )
                self.metrics["visual_qa"].append(qa_result)
                regeneration_limit = (int(visual_qa.get("max_regenerations", 2))
                                      if visual_qa.get("regenerate_failed_scenes") else 0)
                for regeneration in range(1, regeneration_limit + 1):
                    if qa_result.get("passed"):
                        break
                    corrective_prompt = self._corrective_image_prompt(
                        prompt.effective, qa_result, len(scene.character_ids),
                        len(scene.object_ids),
                    )
                    regenerated_hash = stable_hash({
                        "original": image_hash, "visual_qa_regeneration": regeneration,
                        "corrective_prompt": corrective_prompt,
                        "evaluator": "strict-rubric-v3-corrective",
                    })
                    regenerated_seed = image_seed + regeneration * 10_000
                    image_result = self._remote(
                        manifest, f"image:{scene.scene_id}:regen:{regeneration}",
                        regenerated_hash, image_callable, prompt=corrective_prompt,
                        project_id=resolved.project_id, asset_id=f"scene_{index:03}",
                        reference_paths=scene_reference_paths, seed=regenerated_seed,
                        output_kind="images", dependency_hash=regenerated_hash,
                        negative_prompt=(resolved.master_negative_prompt
                                         if image_provider == "sdxl_ip_adapter" else None),
                        model=self.settings.get("external_providers", {}).get(image_provider, {})
                        .get("model"), resource=image_spec.resource,
                    )
                    qa_result = self._remote(
                        manifest, f"vision-qa:{scene.scene_id}:regen:{regeneration}",
                        stable_hash(image_result), VisionQAWorker().evaluate_scene,
                        resolved.project_id, index, corrective_prompt, scene_reference_paths,
                        visual_qa.get("prohibited_objects", []),
                        float(self.settings["image_generation"]["reference_conditioning"]
                              .get("minimum_similarity", 0.20)), resource="gpu:L4",
                    )
                    self.metrics["visual_qa"].append(qa_result)
                    image_hash = regenerated_hash
                if not qa_result.get("passed"):
                    raise RuntimeError(f"Visual QA rejected {scene.scene_id}: {qa_result}")
            animation_hash = stable_hash({"image": image_hash, "duration": scene.duration_seconds,
                                          "fps": resolved.fps,
                                          "motion": scene.animation_alternative,
                                          "transition": scene.transition,
                                          "provider": selected_providers["animation"]})
            animation_hashes.append(animation_hash)
            layered = self.settings.get("motion", {}).get("layered", {})
            layered_selected = layered.get("selected_scenes", [])
            use_layered = (layered.get("enabled")
                           and (not layered_selected or scene.scene_id in layered_selected))
            if use_layered:
                layer_hash = stable_hash({"image": image_hash,
                                          "model": layered.get("depth_model")})
                self._remote(
                    manifest, f"layers:{scene.scene_id}", layer_hash,
                    DepthLayerWorker().prepare, resolved.project_id, index, layer_hash,
                    resource="gpu:A100-80GB",
                )
            use_wan = (selected_providers["animation"] == "wan"
                       and scene.scene_id in selected_providers.get("selected_scenes", []))
            if selected_providers["animation"] in {"kling", "seedance"}:
                from .modal_workers.external_video_worker import animate_kling, animate_seedance

                provider = selected_providers["animation"]
                external_config = self.settings["external_providers"][provider]
                selected = external_config.get("selected_scenes", [])
                if not selected or scene.scene_id in selected:
                    animation_tasks.append({
                        "task_id": f"animation:{scene.scene_id}", "dep_hash": animation_hash,
                        "callable": animate_kling if provider == "kling" else animate_seedance,
                        "args": (resolved.project_id, index, scene.motion_prompt,
                                 scene.duration_seconds, external_config.get("model", "")),
                        "kwargs": {}, "resource": "external",
                    "dependencies": [f"image:{scene.scene_id}", "alignment"],
                    })
                    continue
            if use_wan:
                animation_tasks.append({
                    "task_id": f"animation:{scene.scene_id}", "dep_hash": animation_hash,
                    "callable": WanWorker().animate,
                    "args": (resolved.project_id, index, scene.motion_prompt,
                             scene.duration_seconds, 400 + index, animation_hash),
                    "kwargs": {}, "resource": "gpu:A100-80GB",
                    "dependencies": [f"image:{scene.scene_id}", "alignment"],
                })
            elif use_layered:
                animation_tasks.append({
                    "task_id": f"animation:{scene.scene_id}", "dep_hash": animation_hash,
                    "callable": animate_layered_scene,
                    "args": (resolved.project_id, index, scene.duration_seconds, resolved.fps,
                             animation_hash, scene.animation_alternative, scene.transition),
                    "kwargs": {}, "resource": "cpu",
                    "dependencies": [f"image:{scene.scene_id}", "alignment"],
                })
            # Hybrid modes use the configured generative provider only for selected scenes;
            # every other scene follows the complete deterministic FFmpeg path.
            elif selected_providers["animation"] in {"ffmpeg", "wan"}:
                animation_tasks.append({
                    "task_id": f"animation:{scene.scene_id}", "dep_hash": animation_hash,
                    "callable": animate_scene,
                    "args": (resolved.project_id, index, scene.duration_seconds, resolved.fps,
                             animation_hash, scene.animation_alternative, scene.transition),
                    "kwargs": {}, "resource": "cpu",
                    "dependencies": [f"image:{scene.scene_id}", "alignment"],
                })
            else:
                animation_spec = self.registry.require(selected_providers["animation"],
                                                       "animation")
                animation_tasks.append({
                    "task_id": f"animation:{scene.scene_id}", "dep_hash": animation_hash,
                    "callable": self.registry.callable(selected_providers["animation"],
                                                       "animation"),
                    "args": (resolved.project_id, index, scene.duration_seconds, resolved.fps,
                             animation_hash, scene.animation_alternative, scene.transition),
                    "kwargs": {}, "resource": animation_spec.resource,
                    "dependencies": [f"image:{scene.scene_id}", "alignment"],
                })
        self._remote_batch(manifest, animation_tasks)

        self._remote(manifest, "audio-bed", stable_hash(resolved.music_direction),
                     create_original_audio_bed, resolved.project_id,
                     resolved.target_duration_seconds,
                     json.dumps(resolved.music_direction), json.dumps(resolved.sound_effects),
                     resource="cpu", dependencies=["narration", "alignment"])
        concepts = [resolved.thumbnail.primary, *resolved.thumbnail.alternatives]
        ids = ["thumbnail_primary", "thumbnail_alternative_01", "thumbnail_alternative_02"]
        for index, (asset_id, concept) in enumerate(zip(ids, concepts)):
            prompt = concept.concept + " Artwork only, no embedded text. " + resolved.master_style_prompt
            thumb_hash = stable_hash({"prompt": prompt, "seed": 800 + index,
                                      "quality_version": "v2-safe-typography"})
            self._remote(manifest, f"thumbnail-art:{asset_id}", thumb_hash, flux.generate,
                         prompt=prompt, project_id=resolved.project_id, asset_id=asset_id,
                         seed=800 + index, output_kind="thumbnail",
                         dependency_hash=thumb_hash, resource="gpu:A100-80GB",
                         reuse_completed=True)
            raw_text = concept.text
            lines = raw_text if isinstance(raw_text, list) else [raw_text]
            typography_hash = stable_hash({"lines": lines, "layout": "safe-typography-v3"})
            self._remote(manifest, f"thumbnail-text:{asset_id}", typography_hash,
                         overlay_thumbnail_text, resolved.project_id, asset_id, lines,
                         resource="cpu", reuse_completed=True)
            self._remote(manifest, f"validate:thumbnail:{asset_id}", typography_hash,
                         validate_image, resolved.project_id, f"thumbnail/{asset_id}.png",
                         1080, 1920, resource="cpu", reuse_completed=True)
            if visual_qa.get("enabled"):
                thumbnail_qa = self._remote(
                    manifest, f"vision-qa:thumbnail:{asset_id}",
                    stable_hash({"asset": asset_id, "text": lines,
                                 "evaluator": "measured-typography-v3"}),
                    VisionQAWorker().evaluate_thumbnail, resolved.project_id, asset_id, lines,
                    resource="gpu:L4",
                )
                self.metrics["visual_qa"].append(thumbnail_qa)
                if not thumbnail_qa.get("passed"):
                    raise RuntimeError(f"Thumbnail QA rejected {asset_id}: {thumbnail_qa}")
        render_callable = render_project
        render_args: tuple[Any, ...] = (resolved.project_id,)
        render_resource = "cpu"
        if selected_providers.get("renderer") == "remotion":
            from .modal_workers.remotion_worker import render_remotion

            render_callable = render_remotion
            render_args = (resolved.project_id, resolved.model_dump_json())
        elif selected_providers.get("renderer") != "ffmpeg":
            renderer_spec = self.registry.require(selected_providers["renderer"], "renderer")
            render_callable = self.registry.callable(selected_providers["renderer"], "renderer")
            render_args = (resolved.project_id, resolved.model_dump_json())
            render_resource = renderer_spec.resource
        output = self._remote(manifest, "render", stable_hash({
            "manifest": manifest_hash, "duration": duration,
            "renderer": selected_providers.get("renderer", "ffmpeg"),
            "animations": animation_hashes,
        }), render_callable, *render_args, resource=render_resource,
            dependencies=["narration", "audio-bed",
                          *[f"animation:{scene.scene_id}" for scene in resolved.scenes]])
        qa = self._remote(manifest, "qa:probe", stable_hash(output), probe_output,
                          resolved.project_id, resource="cpu", dependencies=["render"])
        self.metrics["cumulative_calls"] = self.state.resource_events(resolved.project_id)
        reports = self._remote(
            manifest, "qa:finalize", stable_hash({"output": output, "manifest": manifest_hash}),
            finalize_reports, resolved.project_id, resolved.model_dump_json(indent=2),
            json.dumps(self.metrics),
            json.dumps(build_provenance(self.config_root, selected_providers)),
            resource="cpu", dependencies=["render", "qa:probe"],
        )
        if not reports.get("qa_passed"):
            raise RuntimeError(
                f"Production rendered but failed QA; inspect {reports.get('qa_report')}: "
                f"{reports.get('checks')}"
            )
        return json.dumps({"project_id": resolved.project_id, "remote_output": output,
                           "duration": duration, "alignment": alignment["method"], "probe": qa,
                           "reports": reports, "metrics": self.metrics})

    def regenerate_modal(self, project_id: str, scene_id: str) -> str:
        project = self.state.project(project_id)
        if not project:
            raise ValueError(f"unknown project: {project_id}")
        if not scene_id.startswith("SCENE_") or not scene_id[6:].isdigit():
            raise ValueError("scene must match SCENE_NNN")
        scene_number = int(scene_id[6:])
        import modal_app

        from .modal_workers.render_worker import invalidate_scene

        with modal_app.app.run():
            invalidate_scene.remote(project_id, scene_number)
        self.state.invalidate_from(project_id, (f"image:{scene_id}",
                                                 f"animation:{scene_id}", "render", "qa:"))
        self.state.invalidate_dependents(project_id, [f"image:{scene_id}"])
        return self.produce_modal(Path(project["manifest_path"]), project["mode"])

    def _resolve_mode(self, mode: str) -> dict[str, Any]:
        with (self.config_root / "config" / "providers.yaml").open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        settings = self.settings
        if mode == "custom":
            selected = dict(settings["providers"])
        else:
            if mode not in config["modes"]:
                raise ValueError("mode must be economy, balanced, premium, or custom")
            selected = dict(config["modes"][mode])
        conditioning = settings.get("image_generation", {}).get("reference_conditioning", {})
        if conditioning.get("enabled"):
            selected["image"] = conditioning.get("provider", "flux_kontext")
        # Optional providers fail closed and use the complete local-provider path unless enabled.
        eleven = settings.get("elevenlabs", {})
        paid_allowed = settings["execution"].get("allow_paid_external_apis", False)
        if (selected.get("tts") == "elevenlabs" and paid_allowed
                and eleven.get("enabled") and eleven.get("voice_id")):
            selected["elevenlabs"] = eleven
        elif selected.get("tts") == "elevenlabs":
            selected["tts_requested"] = "elevenlabs"
            selected["tts"] = "kokoro"
            selected["tts_fallback_reason"] = "ElevenLabs is not explicitly enabled and authorized"
        if selected.get("animation") == "wan" and not settings["video_generation"]["enabled"]:
            selected["animation_requested"] = "wan"
            selected["animation"] = "ffmpeg"
            selected["animation_fallback_reason"] = "Wan is disabled in settings"
        if selected.get("animation") == "wan":
            selected["selected_scenes"] = list(settings["video_generation"]["selected_scenes"])
        if selected.get("image") == "gemini":
            enabled = settings.get("external_providers", {}).get("gemini", {}).get("enabled")
            if not (paid_allowed and enabled and configured_provider_credentials("gemini")):
                raise RuntimeError(
                    "Gemini requires external_providers.gemini.enabled=true and a GEMINI_API_KEY "
                    "or GOOGLE_API_KEY in .env"
                )
        if selected.get("animation") in {"kling", "seedance"}:
            provider = selected["animation"]
            enabled = settings.get("external_providers", {}).get(provider, {}).get("enabled")
            if not (paid_allowed and enabled and configured_provider_credentials(provider)):
                raise RuntimeError(
                    f"{provider} requires external_providers.{provider}.enabled=true and its "
                    "credentials in .env"
                )
        known = {
            "image": {"flux", "flux_kontext", "sdxl_ip_adapter", "gemini"},
            "tts": {"kokoro", "elevenlabs"},
            "alignment": {"whisper", "whisperx"},
            "animation": {"ffmpeg", "wan", "kling", "seedance"},
            "renderer": {"ffmpeg", "remotion"},
        }
        for kind, builtins in known.items():
            name = selected.get(kind)
            if name not in builtins:
                self.registry.require(str(name), kind)
        return selected

    def _resolve_timeline(self, manifest: ProductionManifest, duration: float,
                          alignment: dict[str, Any]) -> ProductionManifest:
        data = manifest.model_dump(mode="json")
        weights = [max(1, len(scene.narration_text.split())) for scene in manifest.scenes]
        total = sum(weights)
        cursor = 0.0
        aligned_words = alignment.get("words", [])
        use_word_times = alignment.get("method") in {
            "whisper-word-timestamps", "whisperx-known-text-alignment"
        } and aligned_words
        consumed = 0
        for index, (scene, weight) in enumerate(zip(data["scenes"], weights)):
            consumed += weight
            if index == len(weights) - 1:
                end = duration
            elif use_word_times and consumed <= len(aligned_words):
                end = float(aligned_words[consumed - 1]["end"])
            else:
                end = cursor + duration * weight / total
            rounded_start, rounded_end = round(cursor, 3), round(end, 3)
            scene["start_seconds"] = rounded_start
            scene["end_seconds"] = rounded_end
            scene["duration_seconds"] = round(rounded_end - rounded_start, 3)
            cursor = end
        data["target_duration_seconds"] = round(duration, 3)
        # Map every caption into its original owning scene, preserving its relative placement
        # within that scene. A global scale drifts captions away from word-aligned boundaries.
        for caption in data["captions"]:
            midpoint = (caption["start_seconds"] + caption["end_seconds"]) / 2
            owner_index = next(
                (i for i, scene in enumerate(manifest.scenes)
                 if scene.start_seconds <= midpoint <= scene.end_seconds),
                len(manifest.scenes) - 1,
            )
            original_scene = manifest.scenes[owner_index]
            resolved_scene = data["scenes"][owner_index]
            relative_start = ((caption["start_seconds"] - original_scene.start_seconds)
                              / original_scene.duration_seconds)
            relative_end = ((caption["end_seconds"] - original_scene.start_seconds)
                            / original_scene.duration_seconds)
            new_duration = resolved_scene["duration_seconds"]
            caption["start_seconds"] = round(
                resolved_scene["start_seconds"] + max(0, relative_start) * new_duration, 3)
            caption["end_seconds"] = round(min(
                resolved_scene["end_seconds"],
                resolved_scene["start_seconds"] + min(1, relative_end) * new_duration,
            ), 3)
        data["assumptions"].append(
            f"Resolved timeline uses measured audio duration and {alignment.get('method')} alignment."
        )
        return ProductionManifest.model_validate(data)

    @staticmethod
    def _corrective_image_prompt(base_prompt: str, qa_result: dict[str, Any],
                                 expected_characters: int,
                                 expected_objects: int) -> str:
        """Convert failed visual-rubric fields into concrete regeneration constraints."""
        failed = set(qa_result.get("vlm_assessment", {}).get("failed_fields", []))
        corrections: list[str] = []
        if "character_count_ok" in failed:
            corrections.append(
                ("STRICT COUNT: show absolutely zero people, human figures, faces, silhouettes, "
                 "or body-like shapes") if expected_characters == 0 else
                f"STRICT COUNT: show exactly {expected_characters} person/people, no extras"
            )
        if "object_count_ok" in failed:
            corrections.append(
                ("STRICT COUNT: show zero boats, ships, vehicles, buildings, or other recurring "
                 "man-made objects") if expected_objects == 0 else
                f"STRICT COUNT: show exactly {expected_objects} required recurring object(s), no extras"
            )
        field_corrections = {
            "scene_relevant": "Follow the requested scene literally; do not substitute another event",
            "composition_matches": "Match the requested camera angle, framing, scale, and negative space",
            "anatomy_ok": "Use natural anatomy with complete, non-duplicated limbs and hands",
            "no_watermark": "No watermark, signature, logo, border, or branding",
            "no_generated_text": "No letters, words, captions, symbols, or pseudo-text",
            "style_adherent": "Use only the specified hand-painted CNP_V1 illustration style",
            "prohibited_objects_absent": "Exclude every prohibited object explicitly",
        }
        corrections.extend(value for field, value in field_corrections.items() if field in failed)
        issues = qa_result.get("vlm", {}).get("issues", [])
        if issues:
            corrections.append("Correct these detected issues: " + "; ".join(map(str, issues))[:500])
        if not corrections:
            corrections.append("Regenerate with literal prompt adherence and a simpler composition")
        return base_prompt + ". CORRECTIVE REGENERATION. " + ". ".join(corrections) + "."

    def _remote(self, manifest: ProductionManifest, task_id: str, dep_hash: str,
                callable_: Any, *args: Any, resource: str,
                reuse_completed: bool = False,
                dependencies: list[str] | None = None, **kwargs: Any) -> Any:
        if dependencies:
            self.state.add_dependencies(manifest.project_id, task_id, dependencies)
        existing = self.state.task(manifest.project_id, task_id)
        cache_enabled = bool(self.settings.get("execution", {}).get("cache_enabled", True))
        if (cache_enabled and reuse_completed and existing and existing["state"] == "completed"
                and existing["dependency_hash"] == dep_hash):
            cache = self.state.cache_get(dep_hash)
            if cache:
                from .modal_workers.qa_worker import verify_remote_artifact

                valid = verify_remote_artifact.remote(cache["output_path"], cache["checksum"])
                if valid:
                    self.metrics["calls"].append({"task": task_id, "resource": "cpu",
                                                  "duration_seconds": 0.0,
                                                  "cache": "verified-remote-artifact"})
                    return {"cached": True, "dependency_hash": dep_hash,
                            "path": cache["output_path"], "sha256": cache["checksum"]}
            # A database row without a remotely verified checksum is not a valid cache hit.
        last_error: Exception | None = None
        max_retries = int(self.settings.get("execution", {}).get("max_retries", 2))
        for attempt in range(max_retries + 1):
            state = "running" if attempt == 0 else "retrying"
            self.state.set_task(manifest.project_id, task_id, state, dep_hash,
                                increment_attempt=True)
            started = time.monotonic()
            call = None
            try:
                call = callable_.spawn(*args, **kwargs)
                self.state.set_task(manifest.project_id, task_id, state, dep_hash,
                                    remote_job_id=call.object_id)
                result = call.get()
                elapsed = time.monotonic() - started
                self.metrics["calls"].append({"task": task_id, "resource": resource,
                                              "duration_seconds": round(elapsed, 3),
                                              "remote_job_id": call.object_id})
                self.state.record_resource_event(
                    manifest.project_id, task_id, resource, elapsed, "completed", call.object_id
                )
                self.state.set_task(manifest.project_id, task_id, "completed", dep_hash,
                                    remote_job_id=call.object_id,
                                    output_checksum=(result.get("sha256")
                                                     if isinstance(result, dict) else None))
                if isinstance(result, dict) and result.get("path") and result.get("sha256"):
                    self.state.cache_put(dep_hash, str(result["path"]), str(result["sha256"]))
                if isinstance(result, dict) and result.get("provider_job_id"):
                    self.state.save_provider_job(
                        manifest.project_id, task_id, str(result.get("provider", "external")),
                        str(result["provider_job_id"]), "completed", result,
                    )
                return result
            except (PermissionError, ValueError) as exc:
                blocked_elapsed = time.monotonic() - started
                self.state.record_resource_event(
                    manifest.project_id, task_id, resource, blocked_elapsed, "blocked",
                    call.object_id if call else None,
                )
                self.state.set_task(manifest.project_id, task_id, "blocked", dep_hash,
                                    error=str(exc))
                raise
            except Exception as exc:
                last_error = exc
                failed_elapsed = time.monotonic() - started
                self.metrics["calls"].append({
                    "task": task_id, "resource": resource,
                    "duration_seconds": round(failed_elapsed, 3),
                    "failed": True,
                })
                self.state.record_resource_event(
                    manifest.project_id, task_id, resource, failed_elapsed, "failed",
                    call.object_id if call else None,
                )
                self.state.set_task(manifest.project_id, task_id, "failed", dep_hash,
                                    error=str(exc))
                if isinstance(exc, (ModuleNotFoundError, NameError)) or "NON_RETRYABLE:" in str(exc):
                    break
                if attempt < max_retries:
                    self.metrics["retry_count"] += 1
                    time.sleep(0.5 * (2 ** attempt))
        assert last_error is not None
        raise last_error

    @staticmethod
    def _estimate_external_cost(manifest: ProductionManifest,
                                providers: dict[str, Any]) -> float:
        total = 0.0
        if providers.get("tts") == "elevenlabs":
            total += (len(manifest.narration.clean) / 1000
                      * float(os.getenv("ELEVENLABS_USD_PER_1000_CHARS", "0")))
        if providers.get("image") == "gemini":
            total += ((len(manifest.scenes) + 3)
                      * float(os.getenv("GEMINI_USD_PER_IMAGE", "0")))
        if providers.get("animation") in {"kling", "seedance"}:
            key = f"{providers['animation'].upper()}_USD_PER_SECOND"
            total += manifest.target_duration_seconds * float(os.getenv(key, "0"))
        return round(total, 6)

    def _remote_batch(self, manifest: ProductionManifest,
                      tasks: list[dict[str, Any]]) -> list[Any]:
        pending = []
        for task in tasks:
            self.state.add_dependencies(manifest.project_id, task["task_id"],
                                        task.get("dependencies", []))
            existing = self.state.task(manifest.project_id, task["task_id"])
            cache_enabled = bool(self.settings.get("execution", {}).get("cache_enabled", True))
            if (cache_enabled and existing and existing["state"] == "completed"
                    and existing["dependency_hash"] == task["dep_hash"]
                    and existing.get("output_checksum")):
                self.metrics["calls"].append({"task": task["task_id"],
                                              "resource": task["resource"],
                                              "duration_seconds": 0.0,
                                              "cache": "local-checkpoint"})
                continue
            self.state.set_task(manifest.project_id, task["task_id"], "running",
                                task["dep_hash"], increment_attempt=True)
            started = time.monotonic()
            call = task["callable"].spawn(*task["args"], **task["kwargs"])
            self.state.set_task(manifest.project_id, task["task_id"], "running",
                                task["dep_hash"], remote_job_id=call.object_id)
            pending.append((task, call, started))
        results = []
        for pending_index, (task, call, started) in enumerate(pending):
            try:
                result = call.get()
                elapsed = time.monotonic() - started
                self.metrics["calls"].append({"task": task["task_id"],
                                              "resource": task["resource"],
                                              "duration_seconds": round(elapsed, 3),
                                              "remote_job_id": call.object_id})
                self.state.record_resource_event(
                    manifest.project_id, task["task_id"], task["resource"], elapsed,
                    "completed", call.object_id,
                )
                self.state.set_task(manifest.project_id, task["task_id"], "completed",
                                    task["dep_hash"], remote_job_id=call.object_id,
                                    output_checksum=(result.get("sha256")
                                                     if isinstance(result, dict) else None))
                if isinstance(result, dict) and result.get("path") and result.get("sha256"):
                    self.state.cache_put(task["dep_hash"], str(result["path"]),
                                         str(result["sha256"]))
                if isinstance(result, dict) and result.get("provider_job_id"):
                    self.state.save_provider_job(
                        manifest.project_id, task["task_id"],
                        str(result.get("provider", "external")),
                        str(result["provider_job_id"]), "completed", result,
                    )
                results.append(result)
            except Exception as exc:
                failed_elapsed = time.monotonic() - started
                self.state.record_resource_event(
                    manifest.project_id, task["task_id"], task["resource"], failed_elapsed,
                    "failed", call.object_id,
                )
                self.state.set_task(manifest.project_id, task["task_id"], "failed",
                                    task["dep_hash"], error=str(exc),
                                    remote_job_id=call.object_id)
                if isinstance(exc, (ModuleNotFoundError, NameError)):
                    raise
                self.metrics["retry_count"] += 1
                try:
                    results.append(self._remote(
                        manifest, task["task_id"], task["dep_hash"], task["callable"],
                        *task["args"], resource=task["resource"], **task["kwargs"]
                    ))
                except Exception:
                    for sibling, sibling_call, _ in pending[pending_index + 1:]:
                        try:
                            sibling_call.cancel(terminate_containers=True)
                        except Exception as cancel_error:
                            self.metrics["calls"].append({
                                "task": sibling["task_id"], "resource": sibling["resource"],
                                "duration_seconds": 0.0,
                                "cancellation_error": str(cancel_error),
                            })
                        self.state.set_task(
                            manifest.project_id, sibling["task_id"], "failed",
                            sibling["dep_hash"], error=f"cancelled after {task['task_id']} failed",
                            remote_job_id=sibling_call.object_id,
                        )
                    raise
        return results

    def _run_task(self, manifest: ProductionManifest, task_id: str, dep_hash: str, action: Any) -> Path:
        last_error: Exception | None = None
        for attempt in range(3):
            state = "running" if attempt == 0 else "retrying"
            self.state.set_task(manifest.project_id, task_id, state, dep_hash, increment_attempt=True)
            try:
                path = Path(action())
                self.state.set_task(manifest.project_id, task_id, "validating", dep_hash)
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"task produced no output: {path}")
                self.state.set_task(manifest.project_id, task_id, "completed", dep_hash,
                                    output_checksum=file_checksum(path))
                return path
            except (PermissionError, ValueError) as exc:
                self.state.set_task(manifest.project_id, task_id, "blocked", dep_hash, error=str(exc))
                raise
            except Exception as exc:
                last_error = exc
                self.state.set_task(manifest.project_id, task_id, "failed", dep_hash, error=str(exc))
                if attempt < 2:
                    time.sleep(0.1 * (2 ** attempt))
        assert last_error is not None
        raise last_error

    def _initialize_workspace(self, workspace: Path, source: Path, manifest: ProductionManifest) -> None:
        for name in ("script", "references", "images", "audio/sound_effects", "animation",
                     "captions", "thumbnail", "publishing", "output"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, workspace / "production_manifest.json")
        (workspace / "resolved_manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2), encoding="utf-8")
        (workspace / "script" / "narration_clean.txt").write_text(manifest.narration.clean + "\n", encoding="utf-8")
        (workspace / "script" / "narration_expressive.txt").write_text(manifest.narration.expressive + "\n", encoding="utf-8")
        (workspace / "script" / "voice_direction.json").write_text(
            json.dumps(manifest.voice_settings, indent=2), encoding="utf-8")
        self._write_captions(workspace, manifest)
        self._write_publishing(workspace, manifest)
        self._write_thumbnails(workspace, manifest)
        # Reference fixtures are labelled and cannot be mistaken for generated reference art.
        fixture = FixtureImageProvider()
        for idx, name in enumerate(("character_001.png", "boat_001.png", "environment_001.png",
                                    "environment_002.png", "environment_003.png")):
            fixture.generate(name, workspace / "references" / name, seed=100 + idx, size=(540, 960))

    def _write_captions(self, workspace: Path, manifest: ProductionManifest) -> None:
        from .modal_workers.render_worker import _artistic_ass

        payload = [caption.model_dump() for caption in manifest.captions]
        (workspace / "captions" / "captions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        lines: list[str] = []
        for idx, scene in enumerate(manifest.scenes, start=1):
            lines.extend([str(idx), f"{_srt(scene.start_seconds)} --> {_srt(scene.end_seconds)}",
                          scene.narration_text, ""])
        (workspace / "captions" / "subtitles.srt").write_text("\n".join(lines), encoding="utf-8")
        (workspace / "captions" / "artistic.ass").write_text(
            _artistic_ass(payload), encoding="utf-8"
        )
        overlay_root = workspace / "captions" / "overlays"
        overlay_root.mkdir(parents=True, exist_ok=True)
        for index, caption in enumerate(manifest.captions, start=1):
            canvas = Image.new("RGBA", (900, 260), (0, 0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            text = caption.text.replace(" / ", "\n")
            font_size = min(caption.font_size, 82)
            while font_size > 28:
                font = ImageFont.load_default(size=font_size)
                bounds = draw.multiline_textbbox((0, 0), text, font=font, align="center",
                                                  stroke_width=2)
                if bounds[2] - bounds[0] <= 760 and bounds[3] - bounds[1] <= 180:
                    break
                font_size -= 2
            font = ImageFont.load_default(size=font_size)
            draw.multiline_text((450, 130), text, font=font, fill=caption.color,
                                anchor="mm", align="center", stroke_width=2,
                                stroke_fill="#172831")
            if caption.rotation:
                canvas = canvas.rotate(caption.rotation, resample=Image.Resampling.BICUBIC,
                                       expand=False)
            canvas.save(overlay_root / f"caption_{index:03}.png")

    def _caption_overlays(self, workspace: Path,
                          manifest: ProductionManifest) -> list[dict[str, Any]]:
        return [{"path": workspace / "captions" / "overlays" / f"caption_{index:03}.png",
                 "start": caption.start_seconds, "end": caption.end_seconds}
                for index, caption in enumerate(manifest.captions, start=1)]

    def _write_publishing(self, workspace: Path, manifest: ProductionManifest) -> None:
        metadata = manifest.publishing_metadata
        (workspace / "publishing" / "facebook_caption.txt").write_text(metadata.facebook + "\n", encoding="utf-8")
        (workspace / "publishing" / "facebook_short.txt").write_text(metadata.facebook_short + "\n", encoding="utf-8")
        (workspace / "publishing" / "instagram_caption.txt").write_text(metadata.instagram + "\n", encoding="utf-8")
        (workspace / "publishing" / "youtube_title.txt").write_text(metadata.youtube_title + "\n", encoding="utf-8")
        (workspace / "publishing" / "youtube_description.txt").write_text(metadata.youtube_description + "\n", encoding="utf-8")
        (workspace / "publishing" / "pinned_comment.txt").write_text(metadata.pinned_comment + "\n", encoding="utf-8")
        (workspace / "publishing" / "tiktok_caption.txt").write_text(metadata.instagram + "\n", encoding="utf-8")
        youtube = f"{metadata.youtube_title}\n\n{metadata.youtube_description}\n\nPinned: {metadata.pinned_comment}\n"
        (workspace / "publishing" / "youtube_metadata.txt").write_text(youtube, encoding="utf-8")
        (workspace / "publishing" / "hashtags.json").write_text(json.dumps(manifest.hashtags, indent=2), encoding="utf-8")

    def _write_thumbnails(self, workspace: Path, manifest: ProductionManifest) -> None:
        labels = ["NOT THE\nSTORM", "YOU ARE THE OCEAN", "LET IT PASS"]
        names = ["thumbnail_primary.png", "thumbnail_alternative_01.png", "thumbnail_alternative_02.png"]
        for index, (name, label) in enumerate(zip(names, labels)):
            image = Image.new("RGB", (1080, 1920), (23 + index * 30, 40 + index * 25, 49 + index * 20))
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=90)
            draw.text((90, 480), label, fill=(209, 192, 163), font=font, spacing=20)
            draw.text((40, 40), "SYNTHETIC TEST FIXTURE", fill=(180, 80, 70))
            image.save(workspace / "thumbnail" / name)

    def _write_qa(self, workspace: Path, manifest: ProductionManifest, final_path: Path) -> None:
        probe = probe_media(final_path)
        video = next((s for s in probe["streams"] if s["codec_type"] == "video"), None)
        audio = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)
        checks = {
            "video_stream": video is not None,
            "audio_stream": audio is not None,
            "resolution": bool(video and int(video["width"]) == 1080 and int(video["height"]) == 1920),
            "pixel_format": bool(video and video.get("pix_fmt") == "yuv420p"),
            "video_codec": bool(video and video.get("codec_name") == "h264"),
            "audio_codec": bool(audio and audio.get("codec_name") == "aac"),
            "scene_coverage": len(list((workspace / "animation").glob("scene_*.mp4"))) == len(manifest.scenes),
            "fixture_only": True,
        }
        report = {"passed": all(v for k, v in checks.items() if k != "fixture_only"), "checks": checks,
                  "probe": probe, "limitations": ["Synthetic fixtures are not production art or narration.",
                  "The local fallback burns rasterized captions when FFmpeg lacks libass.",
                  "Loudness and true peak require production audio before meaningful measurement."]}
        (workspace / "qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _write_cost(self, workspace: Path) -> None:
        report = {"mode": "local-synthetic-fixture", "estimated_usd": 0.0, "actual_modal_usd": 0.0,
                  "billable_execution": False, "external_api_cost_usd": 0.0}
        (workspace / "cost_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _srt(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, rem = divmod(milliseconds, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"
