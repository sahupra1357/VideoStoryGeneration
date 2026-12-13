from __future__ import annotations

import os

from src.modal_workers.alignment_worker import (
    WhisperXAlignmentWorker,  # noqa: F401
    proportional_alignment,  # noqa: F401
)
from src.modal_workers.common import app, gpu_image, huggingface_secret, model_volume
from src.modal_workers.external_image_worker import generate_gemini_image  # noqa: F401
from src.modal_workers.external_video_worker import animate_kling, animate_seedance  # noqa: F401
from src.modal_workers.image_worker import (  # noqa: F401
    FluxKontextWorker,
    FluxWorker,  # noqa: F401
    SDXLIPAdapterWorker,
)
from src.modal_workers.layer_worker import DepthLayerWorker  # noqa: F401
from src.modal_workers.qa_worker import (
    validate_image,  # noqa: F401
)
from src.modal_workers.remotion_worker import render_remotion, smoke_test_remotion  # noqa: F401
from src.modal_workers.render_worker import (  # noqa: F401
    animate_layered_scene,
    invalidate_scene,
    render_project,
)
from src.modal_workers.tts_worker import KokoroWorker  # noqa: F401
from src.modal_workers.video_worker import WanWorker  # noqa: F401
from src.modal_workers.vision_qa_worker import VisionQAWorker  # noqa: F401


@app.function(image=gpu_image, gpu="A100-80GB", volumes={"/models": model_volume},
              secrets=[huggingface_secret], timeout=1800)
def _download_models(repositories: list[str] | None = None) -> None:
    from huggingface_hub import snapshot_download
    try:
        for repository in repositories or ["black-forest-labs/FLUX.1-schnell"]:
            snapshot_download(repository, cache_dir="/models/huggingface",
                              token=os.environ.get("HF_TOKEN"))
    except Exception as exc:
        # Raise a built-in exception so Modal can deserialize it even when the local environment
        # does not have huggingface_hub installed.
        raise RuntimeError(
            "FLUX download failed. Accept the model terms for your Hugging Face account and "
            "ensure Modal secret 'huggingface-secret' contains a valid read-token as HF_TOKEN. "
            f"Remote error: {type(exc).__name__}: {exc}"
        ) from None
    model_volume.commit()


@app.local_entrypoint()
def download_models() -> None:
    if os.getenv("VIDEO_STUDIO_BILLABLE_AUTHORIZED", "false").lower() != "true":
        raise RuntimeError("Set VIDEO_STUDIO_BILLABLE_AUTHORIZED=true only after explicit spend authorization")
    from pathlib import Path

    import yaml

    from src.config import load_settings

    settings = load_settings(Path(__file__).resolve().parent)
    repositories = ["black-forest-labs/FLUX.1-schnell", "openai/whisper-small"]
    provider_config = yaml.safe_load(
        (Path(__file__).resolve().parent / "config" / "providers.yaml").read_text()
    )
    configured_images = {mode.get("image") for mode in provider_config.get("modes", {}).values()}
    conditioning = settings["image_generation"].get("reference_conditioning", {})
    if ("flux_kontext" in configured_images
            or (conditioning.get("enabled") and conditioning.get("provider") == "flux_kontext")):
        repositories.append("black-forest-labs/FLUX.1-Kontext-dev")
    if ("sdxl_ip_adapter" in configured_images
            or (conditioning.get("enabled") and conditioning.get("provider") == "sdxl_ip_adapter")):
        repositories.extend(["stabilityai/stable-diffusion-xl-base-1.0", "h94/IP-Adapter"])
    if settings.get("video_generation", {}).get("enabled"):
        repositories.append(settings["video_generation"]["model"])
    if settings.get("quality", {}).get("vision", {}).get("enabled"):
        repositories.append("Qwen/Qwen2.5-VL-3B-Instruct")
    _download_models.remote(sorted(set(repositories)))
