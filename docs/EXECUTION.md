# Execution

## Validate and test without cloud spend

```bash
uv run pytest
uv run video-studio audit
uv run video-studio produce --manifest input/production_manifest.json --mode economy --fixture
uv run video-studio status --project CNP_T04_001
```

The fixture path exercises artistic captions, subtitles, procedural music/SFX, audio mixing, animation, rendering, state, QA and cost reporting. Artwork and narration remain visibly synthetic.

## Production

After reviewing `estimate`, authenticating Modal, and explicitly authorizing spend:

```bash
# Put VIDEO_STUDIO_BILLABLE_AUTHORIZED=true in .env after approving the estimate.
# Also set billable_execution_authorized: true in config/settings.yaml.
uv run video-studio produce --manifest input/production_manifest.json --mode economy
```

Valid modes are `economy`, `balanced`, `premium`, and `custom`. Wan, reference-conditioned models, VLM QA, Remotion, and paid external providers are independently configurable. ElevenLabs v3 receives expressive tagged narration; other ElevenLabs models automatically receive clean narration.

Operational commands:

```bash
uv run video-studio status --project CNP_T04_001
uv run video-studio resume --project CNP_T04_001
uv run video-studio regenerate --project CNP_T04_001 --scene SCENE_005
uv run video-studio cancel --project CNP_T04_001
uv run video-studio batch --input-dir input/batch --mode economy
uv run video-studio watch --input-dir input/queue --mode economy
uv run video-studio dashboard --host 127.0.0.1 --port 8080
```

Creative manifest authoring through the configured OpenAI-compatible Modal endpoints:

```bash
uv run video-studio creative-options
uv run video-studio creative-topics --category C13 --mood M15 --provider kimi
uv run video-studio creative-more --session creative_XXXXXXXXXXXX --provider kimi
uv run video-studio creative-generate \
  --session creative_XXXXXXXXXXXX --topic T01 --project CNP_T05_001 --provider kimi
uv run video-studio validate --manifest input/cnp_t05_001_production_manifest.json
```

Bounded Modal integration checks (billable authorization is required):

```bash
uv run video-studio validate-integrations --provider whisperx --project CNP_T04_001
uv run video-studio validate-integrations --provider remotion
uv run video-studio validate-integrations --provider vision --project CNP_T04_001
```

Vision calibration datasets are JSON arrays with `reference`, `candidate`, and boolean `accepted`
fields, all relative to the project directory on the production volume:

```bash
uv run video-studio calibrate-vision \
  --project CNP_T04_001 --dataset input/vision_calibration.json
```

For each subsequent video, copy the manifest, assign a new safe `project_id`, replace all creative data, validate, estimate, and produce. Monitor the Modal dashboard during execution.

## Download

```bash
uv run video-studio download --project CNP_T04_001
# Equivalent direct command:
uv run modal volume get video-production-data /CNP_T04_001 ./output/modal
```

The production package is downloaded to a new timestamped directory such as
`output/modal/CNP_T04_001_20261127_153045/`, so an older run is never merged or overwritten.
Use `--no-timestamped` only when an exact non-existing project directory is desired.

Each package includes `qa_report.json`, `cost_report.json`, `provenance_report.json`, publishing files, thumbnails, captions, audio, intermediate scenes, and the final MP4.

After downloading a new production, rerun `uv run video-studio audit`. Verification becomes complete only when the latest package proves the configured reference-conditioned provider and the `strict-rubric-v2` vision gate. Missing optional Kling or Seedance credentials do not reduce implementation completeness.
