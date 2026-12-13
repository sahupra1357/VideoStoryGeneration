from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated

import modal
import typer
from rich.console import Console
from rich.table import Table

from .compliance import audit_repository
from .config import billable_authorized, configured_provider_credentials, load_settings
from .cost_control import estimate_mode
from .creative import CATEGORIES, FORMATS, MOODS, CreativeClient, CreativeStudio
from .manifest_validator import load_manifest
from .markdown_input import (
    MarkdownInputError,
    build_script_manifest,
    load_markdown_input,
    load_style,
)
from .orchestrator import ProductionOrchestrator
from .preflight import provider_preflight
from .provider_registry import ProviderRegistry
from .state_manager import StateManager

app = typer.Typer(no_args_is_help=True, help="Manifest-driven Modal video production.")
console = Console()
ROOT = Path(__file__).resolve().parents[1]


@app.command()
def validate(manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    value = load_manifest(manifest)
    console.print(f"[green]Valid[/green] {value.project_id}: {len(value.scenes)} scenes, {value.target_duration_seconds:g}s")


@app.command()
def audit() -> None:
    """Report master-spec implementation status; absent optional credentials are non-blocking."""
    report = audit_repository(ROOT)
    console.print_json(data=report)
    if not report["implementation_complete"]:
        raise typer.Exit(1)


@app.command()
def estimate(manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
             mode: Annotated[str, typer.Option()] = "economy") -> None:
    value = load_manifest(manifest)
    if mode not in {"economy", "balanced", "premium", "custom"}:
        raise typer.BadParameter("mode must be economy, balanced, premium, or custom")
    result = estimate_mode(len(value.scenes), mode)
    console.print_json(data={"mode": mode, "currency": "USD", "estimate": result.__dict__,
                             "total": round(result.total, 4),
                             "warning": "Planning estimate only; not a Modal billing cap."})


@app.command()
def doctor(remote: Annotated[
    bool, typer.Option(help="Call non-generating provider/model metadata endpoints.")
] = False) -> None:
    settings = load_settings(ROOT)
    profile = _command_output(["modal", "profile", "current"])
    volumes = _command_output(["modal", "volume", "list", "--json"])
    secrets = _command_output(["modal", "secret", "list", "--json"])
    providers_path = ROOT / "config" / "providers.yaml"
    import yaml
    provider_config = yaml.safe_load(providers_path.read_text(encoding="utf-8"))
    provider_errors = ProviderRegistry.load(providers_path).validate_modes(provider_config)
    checks = {
        "python_supported": (3, 11) <= tuple(os.sys.version_info[:2]) < (3, 14),
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "modal_cli": shutil.which("modal") is not None,
        "modal_authenticated": bool(profile),
        "model_volume": "video-model-cache" in volumes,
        "production_volume": "video-production-data" in volumes,
        "huggingface_credential": bool(os.getenv("HF_TOKEN")) or "huggingface-secret" in secrets,
        "elevenlabs_credential": (configured_provider_credentials("elevenlabs")
                                  or "elevenlabs-secret" in secrets
                                  or not settings.get("elevenlabs", {}).get("enabled")),
        "gemini_credential_if_enabled": (configured_provider_credentials("gemini")
                                          or not settings.get("external_providers", {})
                                          .get("gemini", {}).get("enabled")),
        "kling_credential_if_enabled": (configured_provider_credentials("kling")
                                         or not settings.get("external_providers", {})
                                         .get("kling", {}).get("enabled")),
        "seedance_credential_if_enabled": (configured_provider_credentials("seedance")
                                            or not settings.get("external_providers", {})
                                            .get("seedance", {}).get("enabled")),
        "creative_llm_credential": (
            configured_provider_credentials("creative_llm")
            or not any(os.getenv(f"CREATIVE_LLM_{name}_BASE_ENDPOINT")
                       for name in ("KIMI", "GLM", "DEEPSEEK"))
        ),
        "configured_gpu": settings["image_generation"].get("gpu") in {
            "L4", "A10G", "A100", "A100-40GB", "A100-80GB", "H100", "H200"
        },
        "provider_mode_configuration": not provider_errors,
        "license_catalog": (ROOT / "config" / "licenses.yaml").is_file(),
        "elevenlabs_voice_and_model_configured": (
            not settings.get("elevenlabs", {}).get("enabled")
            or (bool(settings.get("elevenlabs", {}).get("voice_id"))
                and bool(settings.get("elevenlabs", {}).get("model_id")))
        ),
        "pydantic": importlib.util.find_spec("pydantic") is not None,
        "pillow": importlib.util.find_spec("PIL") is not None,
        "yaml": importlib.util.find_spec("yaml") is not None,
        "manifest": (ROOT / "input" / "production_manifest.json").is_file(),
        "style_lock": (ROOT / "config" / "styles" / "CNP_V1.json").is_file(),
        "billable_authorized": billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")),
    }
    table = Table("Check", "Result")
    for key, value in checks.items():
        table.add_row(key, "OK" if value else ("NOT AUTHORIZED" if key == "billable_authorized" else "FAIL"))
    console.print(table)
    required = [key for key in (
        "python_supported", "ffmpeg", "ffprobe", "modal_cli", "modal_authenticated",
        "model_volume", "production_volume", "manifest", "style_lock",
        "huggingface_credential", "configured_gpu", "license_catalog",
        "provider_mode_configuration",
        "elevenlabs_credential", "gemini_credential_if_enabled",
        "kling_credential_if_enabled", "seedance_credential_if_enabled",
        "creative_llm_credential", "elevenlabs_voice_and_model_configured",
    ) if not checks[key]]
    if remote:
        preflight = provider_preflight(settings)
        console.print_json(data={"remote_preflight": preflight,
                                 "warning": "Creative endpoint checks may wake their Modal apps."})
        if any(not result["ok"] for result in preflight.values()):
            required.append("remote_preflight")
    if provider_errors:
        console.print_json(data={"provider_configuration_errors": provider_errors})
    if required:
        raise typer.Exit(1)


@app.command()
def produce(manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
            mode: Annotated[str, typer.Option()] = "economy",
            fixture: Annotated[bool, typer.Option(help="Run non-billable local synthetic acceptance production.")] = False) -> None:
    load_manifest(manifest)
    if fixture:
        path = ProductionOrchestrator(ROOT).produce_fixture(manifest)
        console.print(f"[green]Fixture production complete[/green]: {path}")
        return
    settings = load_settings(ROOT)
    if not billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")):
        raise typer.BadParameter(
            "Billable Modal execution is locked. Set budget.billable_execution_authorized=true and "
            "VIDEO_STUDIO_BILLABLE_AUTHORIZED=true only after explicit spending authorization."
        )
    estimate_result = estimate_mode(len(load_manifest(manifest).scenes), mode)
    if (settings["budget"].get("stop_on_budget_exceeded", True)
            and estimate_result.total > float(settings["budget"]["max_estimated_cost_usd"])):
        raise typer.BadParameter(
            f"Estimated cost ${estimate_result.total:.2f} exceeds configured budget "
            f"${settings['budget']['max_estimated_cost_usd']:.2f}."
        )
    result = ProductionOrchestrator(ROOT).produce_modal(manifest, mode)
    console.print_json(result)


@app.command()
def status(project: Annotated[str, typer.Option()]) -> None:
    state = StateManager(ROOT / "output" / ".state" / "production.sqlite3")
    console.print_json(data={"project_id": project, "project": state.project(project),
                             "tasks": state.tasks(project),
                             "provider_jobs": state.provider_jobs(project),
                             "resource_events": state.resource_events(project),
                             "active_remote_jobs": state.active_remote_jobs(project)})


@app.command()
def resume(project: Annotated[str, typer.Option()]) -> None:
    state = StateManager(ROOT / "output" / ".state" / "production.sqlite3")
    count = state.reconcile_stale(project)
    record = state.project(project)
    if not record:
        raise typer.BadParameter(f"unknown project: {project}")
    console.print(f"Reconciled {count} stale tasks; resuming {project}.")
    result = ProductionOrchestrator(ROOT).produce_modal(Path(record["manifest_path"]), record["mode"])
    console.print_json(result)


@app.command()
def regenerate(project: Annotated[str, typer.Option()], scene: Annotated[str, typer.Option()]) -> None:
    if not scene.startswith("SCENE_"):
        raise typer.BadParameter("scene must match SCENE_NNN")
    result = ProductionOrchestrator(ROOT).regenerate_modal(project, scene)
    console.print_json(result)


@app.command()
def download(
    project: Annotated[str, typer.Option()],
    timestamped: Annotated[
        bool, typer.Option(help="Download into a new PROJECT_YYYYMMDD_HHMMSS directory.")
    ] = True,
) -> None:
    run_name = (f"{project}_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}"
                if timestamped else project)
    destination = ROOT / "output" / "modal" / run_name
    if destination.exists():
        raise typer.BadParameter(f"download destination already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "video-production-data", f"/{project}", str(destination)], check=True)
    console.print(f"[green]Downloaded[/green] {project} to {destination}")


@app.command()
def cancel(project: Annotated[str, typer.Option()]) -> None:
    state = StateManager(ROOT / "output" / ".state" / "production.sqlite3")
    jobs = state.active_remote_jobs(project)
    cancelled = []
    for job_id in jobs:
        try:
            modal.FunctionCall.from_id(job_id).cancel(terminate_containers=True)
            cancelled.append(job_id)
        except Exception as exc:
            console.print(f"[yellow]Could not cancel {job_id}: {exc}[/yellow]")
    state.set_project_state(project, "blocked")
    provider_jobs = state.provider_jobs(project)
    console.print_json(data={
        "project_id": project,
        "cancelled_modal_calls": cancelled,
        "provider_jobs": provider_jobs,
        "provider_cancellation": (
            "No documented provider-side cancellation endpoint is configured; completed IDs "
            "are retained for audit. Active Modal polling containers were terminated."
        ),
    })


@app.command()
def batch(input_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
          mode: Annotated[str, typer.Option()] = "economy",
          pattern: Annotated[str, typer.Option()] = "*.json") -> None:
    """Produce every manifest in a directory sequentially with checkpoint resume."""
    settings = load_settings(ROOT)
    if not billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")):
        raise typer.BadParameter("Billable execution is not authorized")
    manifests = sorted(input_dir.glob(pattern))
    if not manifests:
        raise typer.BadParameter(f"no manifests matching {pattern!r} in {input_dir}")
    outcomes = []
    for manifest in manifests:
        try:
            load_manifest(manifest)
            result = ProductionOrchestrator(ROOT).produce_modal(manifest, mode)
            outcomes.append({"manifest": str(manifest), "status": "completed", "result": result})
        except Exception as exc:
            outcomes.append({"manifest": str(manifest), "status": "failed", "error": str(exc)})
    console.print_json(data=outcomes)
    if any(item["status"] == "failed" for item in outcomes):
        raise typer.Exit(1)


@app.command()
def watch(input_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
          mode: Annotated[str, typer.Option()] = "economy",
          once: Annotated[bool, typer.Option(help="Scan once, useful for cron and tests.")] = False) -> None:
    """Watch an input directory and produce newly observed valid manifests."""
    settings = load_settings(ROOT)
    if not billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")):
        raise typer.BadParameter("Billable execution is not authorized")
    state = StateManager(ROOT / "output" / ".state" / "production.sqlite3")
    delay = int(settings.get("automation", {}).get("watch_poll_seconds", 10))
    while True:
        for manifest in sorted(input_dir.glob("*.json")):
            fingerprint = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if not state.automation_input_needs_processing(manifest, fingerprint):
                continue
            value = load_manifest(manifest)
            state.set_automation_input(manifest, fingerprint, "running", value.project_id)
            try:
                ProductionOrchestrator(ROOT).produce_modal(manifest, mode)
                state.set_automation_input(manifest, fingerprint, "completed", value.project_id)
            except Exception:
                state.set_automation_input(manifest, fingerprint, "failed", value.project_id)
                raise
        if once:
            return
        time.sleep(delay)


@app.command()
def dashboard(host: Annotated[str, typer.Option()] = "127.0.0.1",
              port: Annotated[int, typer.Option()] = 8080) -> None:
    """Run the local read-only project/task dashboard API."""
    import uvicorn

    from .dashboard import create_app

    uvicorn.run(create_app(ROOT), host=host, port=port)


@app.command("creative-topics")
def creative_topics(category: Annotated[str, typer.Option()],
                    mood: Annotated[str, typer.Option()],
                    provider: Annotated[str | None, typer.Option()] = None) -> None:
    """Generate and persist exactly ten original topic candidates."""
    load_settings(ROOT)
    client = CreativeClient.from_environment(provider)
    session_id, topics = CreativeStudio(ROOT, client).topics(category, mood)
    console.print_json(data={"session_id": session_id, "provider": client.endpoint.name,
                             "topics": topics})


@app.command("creative-options")
def creative_options() -> None:
    """Display the master-prompt category, mood, and format catalogs."""
    console.print_json(data={
        "categories": CATEGORIES,
        "moods": MOODS,
        "formats": FORMATS,
        "recommended": ["C13 + M15 + F03", "C07 + M05 + F01", "C05 + M04 + F05"],
    })


@app.command("creative-more")
def creative_more(session: Annotated[str, typer.Option()],
                  provider: Annotated[str | None, typer.Option()] = None) -> None:
    """Generate ten additional non-duplicate topics for an existing session."""
    load_settings(ROOT)
    client = CreativeClient.from_environment(provider)
    session_id, topics = CreativeStudio(ROOT, client).more_topics(session)
    console.print_json(data={"session_id": session_id, "provider": client.endpoint.name,
                             "topics": topics})


@app.command("creative-generate")
def creative_generate(session: Annotated[str, typer.Option()],
                      topic: Annotated[str, typer.Option()],
                      project: Annotated[str, typer.Option()],
                      provider: Annotated[str | None, typer.Option()] = None,
                      output: Annotated[Path | None, typer.Option()] = None) -> None:
    """Generate a schema-valid production manifest from a selected creative topic."""
    load_settings(ROOT)
    client = CreativeClient.from_environment(provider)
    manifest = CreativeStudio(ROOT, client).generate_manifest(session, topic, project)
    destination = output or ROOT / "input" / f"{project.lower()}_production_manifest.json"
    if destination.exists():
        raise typer.BadParameter(f"refusing to overwrite existing manifest: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    console.print(f"[green]Created[/green] {destination}")


@app.command("from-md")
def from_md(
    source: Annotated[Path, typer.Option("--input", exists=True, dir_okay=False,
                                         help="Markdown brief (Format A) or script (Format B).")],
    mode: Annotated[str | None, typer.Option(help="Overrides 'mode' in the front matter.")] = None,
    provider: Annotated[str | None, typer.Option(help="Creative LLM for briefs (kimi, glm, deepseek).")] = None,
    output: Annotated[Path | None, typer.Option(help="Manifest path to write.")] = None,
    regenerate: Annotated[bool, typer.Option(help="Rebuild and overwrite an existing manifest.")] = False,
    generate_only: Annotated[bool, typer.Option(help="Write and validate the manifest, then stop.")] = False,
    fixture: Annotated[bool, typer.Option(help="Run the free local fixture production.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the billable-run confirmation.")] = False,
) -> None:
    """Build a manifest from Markdown, then run the existing validate/estimate/produce steps."""
    load_settings(ROOT)
    try:
        doc = load_markdown_input(source)
        project, project_origin = doc.resolve_project_id()
    except MarkdownInputError as exc:
        raise typer.BadParameter(str(exc)) from None
    if project_origin != "front matter":
        console.print(f"[cyan]Project ID[/cyan] {project} (from the {project_origin}; "
                      "set project_id at the top of the file to choose your own)")
    destination = output or ROOT / "input" / f"{project.lower()}_production_manifest.json"
    record_path = destination.with_name(f"{destination.stem}.source.json")
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    reuse = destination.exists() and not regenerate and record.get("sha256") == doc.sha256
    if destination.exists() and not regenerate and not reuse:
        raise typer.BadParameter(
            f"{destination} exists and was not built from this version of {source.name}; "
            "pass --regenerate to overwrite it."
        )
    if reuse:
        console.print(f"[cyan]Unchanged Markdown[/cyan]: reusing {destination}")
    else:
        used_provider = None
        try:
            if doc.kind == "script":
                manifest = build_script_manifest(doc, load_style(ROOT))
            else:
                client = CreativeClient.from_environment(provider or doc.meta.get("provider"))
                hints = {key: doc.meta.get(key) for key in (
                    "duration", "category", "topic_category", "mood", "emotional_mood",
                    "storytelling_format", "voice", "video_title")}
                hints["title"] = doc.meta.get("title") or doc.title
                manifest = CreativeStudio(ROOT, client).generate_manifest_from_brief(
                    doc.body, project, hints)
                used_provider = client.endpoint.name
        except MarkdownInputError as exc:
            raise typer.BadParameter(str(exc)) from None
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        record_path.write_text(json.dumps({
            "source": str(source), "sha256": doc.sha256, "format": doc.kind,
            "provider": used_provider, "created_at": datetime.now().astimezone().isoformat(),
        }, indent=2), encoding="utf-8")
        console.print(f"[green]Created[/green] {destination} from {doc.kind} {source.name}")
    validate(destination)
    mode = mode or str(doc.meta.get("mode") or "economy")
    estimate(destination, mode)
    if generate_only:
        return
    if not fixture and not yes:
        typer.confirm(f"Start billable Modal production of {project} in {mode} mode?", abort=True)
    produce(manifest=destination, mode=mode, fixture=fixture)


@app.command("validate-integrations")
def validate_integrations(
    provider: Annotated[str, typer.Option(help="whisperx, remotion, or vision")],
    project: Annotated[str, typer.Option()] = "CNP_T04_001",
    timeout_seconds: Annotated[int, typer.Option(min=60, max=7200)] = 1800,
) -> None:
    """Run one bounded integration test inside Modal; this may incur Modal compute."""
    settings = load_settings(ROOT)
    if not billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")):
        raise typer.BadParameter("Billable Modal integration validation is not authorized")
    # Import only the requested worker. Importing modal_app registers every image and can make a
    # small smoke test wait on unrelated heavyweight builds.
    if provider == "whisperx":
        from .modal_workers.alignment_worker import WhisperXAlignmentWorker
        from .modal_workers.common import app as integration_app

        manifest = load_manifest(ROOT / "input" / "production_manifest.json")
        callable_ = WhisperXAlignmentWorker().align
        args = (project, manifest.narration.clean)
    elif provider == "remotion":
        from .modal_workers.common import app as integration_app
        from .modal_workers.remotion_worker import smoke_test_remotion

        callable_ = smoke_test_remotion
        args = ()
    elif provider == "vision":
        from .modal_workers.common import app as integration_app
        from .modal_workers.vision_qa_worker import VisionQAWorker

        manifest = load_manifest(ROOT / "input" / "production_manifest.json")
        scene = manifest.scenes[0]
        callable_ = VisionQAWorker().evaluate_scene
        args = (
            project, 1, scene.image_prompt,
            ["references/character_001.png", "references/object_001.png",
             "references/boat_001.png",
             "references/environment_001.png"],
            settings["quality"]["vision"].get("prohibited_objects", []),
            settings["image_generation"]["reference_conditioning"]
            .get("minimum_similarity", 0.20),
            True,
        )
    else:
        raise typer.BadParameter("provider must be whisperx, remotion, or vision")
    console.print(f"Submitting isolated {provider} validation (timeout {timeout_seconds}s)...")
    call = None
    with integration_app.run():
        call = callable_.spawn(*args)
        console.print(f"Modal call: {call.object_id}")
        try:
            result = call.get(timeout=timeout_seconds)
        except Exception:
            call.cancel(terminate_containers=True)
            raise
    console.print_json(data={"provider": provider, "project": project, "result": result})


@app.command("calibrate-vision")
def calibrate_vision(project: Annotated[str, typer.Option()],
                     dataset: Annotated[Path, typer.Option(exists=True, dir_okay=False)]) -> None:
    """Calibrate CLIP identity threshold from accepted/rejected examples on Modal."""
    settings = load_settings(ROOT)
    if not billable_authorized(settings, os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED")):
        raise typer.BadParameter("Billable Modal vision calibration is not authorized")
    cases = json.loads(dataset.read_text())
    if not isinstance(cases, list):
        raise typer.BadParameter("dataset must be a JSON array")
    import modal_app

    from .modal_workers.vision_qa_worker import VisionQAWorker

    with modal_app.app.run():
        result = VisionQAWorker().calibrate_identity.remote(project, cases)
    console.print_json(data=result)


def _command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=20)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


if __name__ == "__main__":
    app()
