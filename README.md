# VideoStoryGeneration

Manifest-driven production of vertical philosophical videos with Modal-hosted inference and rendering. The Mac acts as the control and download client. `CNP_V1` is locked in `config/styles/CNP_V1.json`; scene source prompts remain distinct from provider-effective prompts.

## Quick start

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --extra dev
bash scripts/setup.sh
uv run video-studio validate --manifest input/production_manifest.json
uv run video-studio estimate --manifest input/production_manifest.json --mode economy
```

Run the free local acceptance path:

```bash
uv run video-studio produce --manifest input/production_manifest.json --mode economy --fixture
```

Fixture media is visibly labelled and is never represented as production output. Real Modal execution is locked by two independent switches. See [setup](docs/SETUP.md), [execution](docs/EXECUTION.md), and the [implementation report](docs/IMPLEMENTATION_REPORT.md).

## Markdown input (optional)

The JSON manifest and the `creative-*` commands work exactly as before. As an extra option, you can write a `.md` file instead; `from-md` turns it into the JSON manifest and then runs the same `validate` → `estimate` → `produce` steps.

```bash
uv run video-studio from-md --input input/examples/script_example.md --generate-only  # write JSON, stop
uv run video-studio from-md --input input/examples/script_example.md --fixture        # free local run
uv run video-studio from-md --input input/examples/brief_example.md --mode balanced   # real Modal run
```

Two formats are accepted. Both can start with an optional settings block (front matter) between two `---` lines, for example `project_id`, `mode` or `duration`. A brief can also be plain English with no settings block at all:

```markdown
A short video about how the moon has no light of its own and still lights up the night.
Calm and hopeful. End on the line "Reflect what you were given."
```

**Project ID.** `project_id` names the video: its manifest file, its `output/<project_id>/` folder, and what `status`, `resume` and `regenerate` refer to. If you don't set it, it is derived and printed in this order:

1. the file name: `input/moon_story.md` becomes `MOON_STORY`;
2. the `# Title` heading, when the file name is generic (`brief.md`, `idea.md`, `story.md`, `notes.md` and similar);
3. the first words of the text.

An ID you set yourself must start with a capital letter and use only capitals, digits and underscores. A derived ID that starts with a digit gets a `VID_` prefix. Give each video a distinct file name, or set `project_id` yourself, so that two videos never share an ID.

The formats compare as follows:

| | Format A: brief | Format B: script |
|---|---|---|
| You write | The idea, tone and notes in free text | Every scene: narration, image, motion, caption |
| JSON is built by | The creative LLM (`kimi`, falling back to `glm`, then `deepseek`) | Code, with no LLM call |
| Needs | `CREATIVE_LLM_*` settings in `.env` | Nothing extra |
| Example | [`input/examples/brief_example.md`](input/examples/brief_example.md) | [`input/examples/script_example.md`](input/examples/script_example.md) |

The format comes from `format: brief|script` in the front matter. Without that key, a file with a `## Scene ...` heading is a script, and any other file is a brief.

**Script layout (Format B).**

- **Title:** a `# Title` heading.
- **Bibles:** `## Characters`, `## Objects` and `## Environments` sections, with one `### CHAR_001`, `### OBJ_001` or `### ENV_001` entry per item.
- **Scenes:** one `## Scene N` section per scene, written as `- key: value` bullets:
  - required: `duration`, `narration`, `image`, `motion`, and `environment` (optional when there is only one environment);
  - optional: `characters`, `objects`, `purpose`, `caption`, `alternative`, `negative`, `transition`.
- **Optional sections:** `## Music`, `## Sound Effects` (`- rain: 0-43, -30dB, fade 5`), `## Thumbnail` (`- text: LINE ONE / LINE TWO`), `## Publishing` and `## Hashtags`. Defaults are used when they are missing.
- **Timings:** scene times are added up from the durations, so the timeline is always continuous.

**Fixed fields.** In both formats, code sets the project ID, the `CNP_V1` style lock, the output paths and the asset statuses. The LLM cannot change them.

**Outputs and reruns.**

- **Manifest:** the JSON is written to `input/<project_id>_production_manifest.json`, or to the path given with `--output`.
- **Source record:** a `.source.json` file next to the manifest records which Markdown file built it, and that file's hash.
- **Unchanged Markdown:** a rerun reuses the JSON, with no new LLM call.
- **Changed Markdown:** `from-md` refuses to continue until you pass `--regenerate`.
- **Hand edits:** you can review or edit the JSON before production, but `--regenerate` overwrites those edits.

**Before a billable run.**

- `from-md` asks for confirmation before a billable Modal run. Pass `--yes` to skip the question.
- The two spend locks below still apply.
- The `mode:` key in the front matter sets the mode, and `--mode` overrides it.

## Safety defaults

- No automatic publishing or uploads.
- Paid external APIs disabled by default.
- Remote billable calls require both configuration and environment authorization.
- Credentials stay in the ignored `.env` file and are injected as ephemeral Modal secrets; existing named Hugging Face and ElevenLabs secrets remain supported fallbacks.
- State is written by one local SQLite writer; Modal Volume assets are atomically published.

## Commands

Use `uv run video-studio --help`. Core commands are `doctor`, `audit`, `validate`, `estimate`, `produce`, `from-md`, `batch`, `watch`, `dashboard`, `status`, `resume`, `regenerate`, `download`, and `cancel`. Creative commands include `creative-options`, `creative-topics`, `creative-more`, and `creative-generate`.

`video-studio audit` distinguishes implementation completeness from production verification. Optional providers whose credentials are absent are reported as unavailable, not as missing code.
