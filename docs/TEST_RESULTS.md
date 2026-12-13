# Test Results

Validated locally on 2026-11-30 with Python 3.13, Modal SDK 1.5.3, FFmpeg/FFprobe 8.1, Pydantic 2.12.5, Pillow 11.3.0, and pytest 8.4.2.

## Automated checks

- `uv run pytest -q`: **42 passed**.
- `uv run ruff check .`: **passed**.
- Python compilation and AST parsing: **passed**.
- `video-studio validate` on T04: **passed**, 12 scenes and 60 seconds.
- Modal app definition import: **passed**, app name `video-story-generation`.
- Manifest JSON and CNP_V1 JSON parsing: **passed**.

Coverage includes malformed manifests, immutable style-lock enforcement, the delivery contract, traversal paths, duplicate IDs, missing references, prompt behavior, interrupted task reconciliation, durable resource/provider job records, watcher restart behavior, dependency invalidation, Whisper reconciliation, strict vision contradictions, creative sessions, artistic ASS captions, mode routing, cost ordering, provider failure propagation, and output integrity.

## T04 fixture acceptance

The non-billable local fixture pipeline completed its checkpointed graph and produced 12 images, 12 animated clips, three thumbnails, narration fixture audio, burned artistic captions, SRT subtitles, procedural music/SFX, publishing copy, QA/cost reports, and `final_video.mp4`.

FFprobe verified: 60.000 seconds, 1080×1920, 30 fps, H.264, `yuv420p`, and AAC audio. `qa_report.json` reports all objective fixture checks passed. The generated test images and audio are visibly labelled synthetic fixtures and are not production media.

## Modal production evidence

T04 completed on Modal with FLUX, Kokoro, hybrid Wan animation, WhisperX, thumbnails and a technically valid 1080×1920 H.264/AAC output. The dependency lockfile is present.

The latest downloaded production predates FLUX Kontext mode selection and the strict-rubric-v2 contradiction gate. Those revisions need one new authorized balanced production and download before the audit can mark production verification complete. No cloud media was generated during this implementation turn.
