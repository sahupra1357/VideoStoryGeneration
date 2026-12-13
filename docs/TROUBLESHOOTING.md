# Troubleshooting

- **uv cannot reach PyPI:** confirm DNS/network access and set `UV_CACHE_DIR="$PWD/.uv-cache"`; then rerun `uv lock && uv sync --extra dev`.
- **Modal authentication failure:** run `uv run modal setup`, then `uv run modal app list`.
- **Missing volume:** create exactly `video-model-cache` and `video-production-data` once.
- **GPU call refused:** both spend-authorization switches must be true. Review the estimate first.
- **FLUX load fails:** check the model card, current Diffusers compatibility, model access, and free space in the model volume.
- **`fonts-caveat` package not found:** use the current image definitions. Caveat is fetched from a pinned Google Fonts commit under its SIL OFL license instead of relying on a Debian package.
- **`ModuleNotFoundError: httpx` while downloading models:** use the current worker definitions. Optional Kling/Seedance SDK imports are isolated inside their external-provider functions and no longer affect model-download containers.
- **Task interrupted:** run `video-studio resume --project PROJECT_ID`, then rerun the same produce command. Stale running tasks become retrying.
- **Regenerate one scene:** run `video-studio regenerate --project PROJECT_ID --scene SCENE_NNN`.
- **Cancel active work:** from another terminal run `video-studio cancel --project PROJECT_ID`.
- **Render failure:** inspect FFmpeg stderr, verify all 12 scene clips and narration exist, then use `ffprobe` on each suspect asset.
- **Downloads:** `video-studio download` writes under `output/modal/`, separate from fixtures.
- **Audit says complete but unverified:** download a newly completed production, then rerun `video-studio audit`. Old packages cannot prove newer provider or QA revisions.
- **Optional provider unavailable:** add its documented key to the ignored `.env`, enable it in settings/provider routing, and run `video-studio doctor --remote`. Missing optional credentials are not an implementation failure.
- **Visual QA rejects a scene:** rerun the same production command. Accepted conditioned images are checksum-verified and reused; only rejected scenes receive count/composition-specific corrective prompts with bounded regeneration.
- **VLM returns false fields but no issues:** current code records this internally inconsistent response as `vlm_inconclusive` instead of spending indefinitely on unexplained regenerations. Explicitly described defects still fail the gate.
- **Whisper failure:** the failure is recorded and the known-text proportional fallback is explicitly reported.
- **Wan cost or OOM:** leave `video_generation.enabled: false` to use FFmpeg. Wan 14B requires a separately authorized integration run.
- **Wan reports `ftfy` or BeautifulSoup missing:** use the current GPU image definition, which includes both Diffusers prompt-cleaning dependencies, then rerun the same production command. Completed assets are cached.
- **ElevenLabs HTTP 402:** the key was recognized, but the account lacks usable credits or the requested voice/model requires a paid plan. Add credits in ElevenLabs or disable paid external APIs to fall back to Kokoro. Payment and authentication failures are non-retryable.

Never delete remote assets during diagnosis. Use a new project ID for destructive experiments.
