# Setup

## Local prerequisites

Install Python 3.11–3.13, uv, and FFmpeg:

```bash
brew install uv ffmpeg
cd VideoStoryGeneration
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --extra dev
bash scripts/setup.sh
```

## One-time Modal setup

These commands require your Modal login but do not launch GPU inference:

```bash
uv run modal setup
uv run modal app list
uv run modal volume create video-model-cache
uv run modal volume create video-production-data
```

Copy the persistent local environment template once. The application loads this ignored file on every CLI run and passes populated values to Modal as ephemeral secrets; you do not need to recreate Modal secrets or export keys each time.

```bash
cp .env.example .env
chmod 600 .env
# Edit .env and set HF_TOKEN plus only the optional provider keys you use.
```

FLUX.1-schnell is Apache-2.0, but its Hugging Face repository requires accepting its repository terms. A named `huggingface-secret` remains supported as a fallback when `HF_TOKEN` is absent from `.env`. The same fallback exists for the existing `elevenlabs-secret`; Gemini, Kling, and Seedance use `.env` only and remain disabled by default.

Provider activation is separate from credentials:

- Reference locking: balanced and premium select `flux_kontext` in `config/providers.yaml`; custom/economy can opt in with `image_generation.reference_conditioning` or select `sdxl_ip_adapter`.
- Gemini: set `external_providers.gemini.enabled: true` and select `image: gemini` in the desired mode/custom configuration.
- Kling or Seedance: enable its `external_providers` entry and select it as the animation provider.
- Vision QA: set `quality.vision.enabled: true`; rejected scenes are regenerated up to the configured bound.
- Remotion: select `renderer: remotion` in the desired mode.
- Creative authoring: configure `CREATIVE_LLM_*` endpoint/model values and the proxy key in `.env`.
- Layered parallax: set `motion.layered.enabled: true`; optionally restrict `selected_scenes`.

Every optional provider may incur compute or external API charges. Review its current license/terms and populate the per-unit cost variables in `.env` before estimating.

Run non-generating remote entitlement checks explicitly (creative endpoint checks may wake their
Modal applications):

```bash
uv run video-studio doctor --remote
```

Real execution requires both `budget.billable_execution_authorized: true` in `config/settings.yaml` and `VIDEO_STUDIO_BILLABLE_AUTHORIZED=true`. This deliberate two-key gate prevents accidental spend.

Run `uv run video-studio audit` at any time. Credential-free optional providers are reported as unavailable rather than as incomplete implementation.
