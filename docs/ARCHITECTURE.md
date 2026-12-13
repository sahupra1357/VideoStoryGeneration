# Architecture

The versioned production manifest is the contract. Pydantic rejects unsafe paths, broken references, duplicate scenes, timeline gaps, incomplete narration coverage, and CNP_V1 drift. Source and resolved manifests are retained separately.

The Modal graph generates narration, measures duration, obtains Whisper word timestamps on L4, resolves scene timing, generates reference and scene art on A100, validates every image, fans out CPU animation, creates artistic ASS captions and full SRT subtitles, synthesizes original music and environmental effects, loudness-normalizes the mix, renders, validates, and publishes QA/cost reports. Workers exchange immutable assets through `video-production-data` using explicit commit/reload barriers. Models use `video-model-cache`.

SQLite is a local single-writer control database. It records projects, task states, attempts, dependency hashes, Modal call IDs, and errors. Remote calls use `spawn()` so another CLI process can inspect or cancel active IDs. Images, narration, and animation use dependency-hash sidecars; changed prompts, models, timing, or styles invalidate cached assets. Scene regeneration deletes only the selected scene and downstream render/QA artifacts.

Modes resolve through `config/providers.yaml`. Economy uses FLUX, Kokoro, Whisper and FFmpeg. Balanced and Premium safely fall back when Wan or ElevenLabs are disabled. Enabling either requires explicit configuration and spending authorization.
