# Extended Platform Status

The master-spec integrations are implemented behind explicit configuration gates:

- WhisperX character/word alignment with authoritative-text reconciliation, mismatch reporting,
  transcript similarity, and confidence.
- Scene-specific FLUX Kontext and SDXL IP-Adapter conditioning with reference hashes.
- Qwen/CLIP scene and thumbnail QA, calibration, motion checks, and bounded regeneration.
- FLUX, SDXL, Gemini, Wan, Kling, Seedance, FFmpeg, and Remotion adapters.
- Manifest-driven procedural music/SFX and interpreted motion/transition effects.
- Batch production, directory watching, project registry, and a read-only dashboard API.
- Retry configuration, stale-task reconciliation, cache/checksum storage, observed failed-call cost, external cost inputs, and provenance reports.
- Depth Anything layer preparation and FFmpeg 2.5D parallax rendering.
- YAML allow-listed provider registry and configurable creative LLM authoring through the supplied
  OpenAI-compatible Modal endpoints.

## Completion semantics

`uv run video-studio audit` is the machine-readable completion check. All master-spec capability adapters are implemented. Optional providers without credentials are classified as `unavailable_missing_credentials` and do not reduce implementation completeness. A capability is `complete_unverified` when its code and tests pass but the latest downloaded production predates that implementation.

## External verification boundaries

Local static and synthetic tests do not prove gated model access, provider account entitlements,
current API quotas, or visual quality. FLUX Kontext, SDXL, WhisperX, Qwen, Wan,
Remotion-on-Modal, Gemini, and the creative endpoints require their own authorized integration run.
Kling and Seedance remain intentionally excluded until their credentials are configured.

FFmpeg effects create 2D zoom/pan, fades, grain, stylized rain/cloud/water treatments, but do not claim genuine depth parallax without separately generated depth layers. VLM/CLIP results are heuristics, not objective guarantees. Actual Modal billing must be read from Modal; local reports are estimates.

VLM negative booleans must include a concrete visible issue. Complete responses with unexplained negative booleans are retained as `vlm_inconclusive` advisory evidence; they do not trigger unlimited regeneration. Explicit defects, prohibited-object mentions, incomplete schemas, and failed reference similarity remain blocking.
