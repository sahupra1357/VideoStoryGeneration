from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

import modal
import yaml
from dotenv import load_dotenv

APP_NAME = "video-story-generation"
MODEL_ROOT = "/models"
PRODUCTION_ROOT = "/production"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)
_settings_path = PROJECT_ROOT / "config" / "settings.yaml"
if _settings_path.is_file():
    with _settings_path.open(encoding="utf-8") as _settings_file:
        SETTINGS = yaml.safe_load(_settings_file)
else:
    # Remote images contain the src package, not the repository config directory. These values
    # mirror safe defaults; decorator resources are resolved locally before Modal serializes them.
    SETTINGS = {
        "image_generation": {"gpu": "A100-80GB", "max_containers": 1,
                             "width": 864, "height": 1536, "inference_steps": 4,
                             "model": "black-forest-labs/FLUX.1-schnell"},
        "video_generation": {"gpu": "A100-80GB", "max_containers": 1,
                             "model": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"},
        "motion": {"layered": {
            "depth_model": "depth-anything/Depth-Anything-V2-Small-hf"
        }},
        "alignment": {"whisper_model": "small"},
    }
IMAGE_GPU = SETTINGS["image_generation"].get("gpu", "A100-80GB")
VIDEO_GPU = SETTINGS["video_generation"].get("gpu", "A100-80GB")
IMAGE_MAX_CONTAINERS = int(SETTINGS["image_generation"].get("max_containers", 1))
VIDEO_MAX_CONTAINERS = int(SETTINGS["video_generation"].get("max_containers", 1))

app = modal.App(APP_NAME)
model_volume = modal.Volume.from_name("video-model-cache", create_if_missing=True)
production_volume = modal.Volume.from_name("video-production-data", create_if_missing=True)

def secret_from_env_or_name(name: str, keys: tuple[str, ...]) -> modal.Secret:
    """Use project .env values for this run, falling back to a persistent Modal secret."""
    values = {key: os.environ[key] for key in keys if os.getenv(key)}
    return modal.Secret.from_dict(values) if values else modal.Secret.from_name(name)


def optional_secret_from_env(keys: tuple[str, ...]) -> modal.Secret:
    """Create an always-hydratable secret for disabled optional providers."""
    values = {key: os.environ[key] for key in keys if os.getenv(key)}
    return modal.Secret.from_dict(values or {"VIDEO_STUDIO_OPTIONAL_SECRET": "unset"})


huggingface_secret = secret_from_env_or_name("huggingface-secret", ("HF_TOKEN",))
elevenlabs_secret = secret_from_env_or_name(
    "elevenlabs-secret", ("ELEVENLABS_API_KEY",)
)
gemini_secret = optional_secret_from_env(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
kling_secret = optional_secret_from_env(
    ("KLING_ACCESS_KEY", "KLING_SECRET_KEY", "KLING_BASE_URL")
)
seedance_secret = optional_secret_from_env(
    ("SEEDANCE_API_KEY", "SEEDANCE_BASE_URL", "SEEDANCE_MODEL")
)

cpu_base_image = (modal.Image.debian_slim(python_version="3.11")
                  .apt_install("ffmpeg", "fonts-dejavu-core", "fonts-urw-base35",
                               "curl", "ca-certificates", "fontconfig")
                  .run_commands(
                      "mkdir -p /usr/local/share/fonts/caveat && "
                      "curl -fsSL "
                      "https://raw.githubusercontent.com/googlefonts/caveat/"
                      "59745e818ef7973e11e70cb1358d0e902b56c5fc/"
                      "fonts/ttf/Caveat-Bold.ttf "
                      "-o /usr/local/share/fonts/caveat/Caveat-Bold.ttf && fc-cache -f"
                  )
                  .uv_pip_install("pydantic>=2.11,<3", "pillow>=11,<13", "numpy<3",
                                  "soundfile>=0.13,<1", "httpx>=0.28,<1",
                                  "opencv-python-headless>=4.11,<5",
                                  "python-dotenv>=1.1,<2", "pyyaml>=6,<7"))

# Local source must be the final image operation unless copy=True is used. Keep a source-free
# base for specialized images (for example Kokoro) that add dependencies before source mounting.
cpu_image = cpu_base_image.add_local_python_source("src")

external_image = (cpu_base_image
                  .uv_pip_install("google-genai>=1.50,<2", "pyjwt>=2.10,<3")
                  .add_local_python_source("src"))

gpu_image = (modal.Image.debian_slim(python_version="3.11")
             .apt_install("ffmpeg")
             .uv_pip_install("torch==2.7.1", "torchvision==0.22.1", "diffusers==0.35.2",
                             "transformers==4.57.1", "accelerate==1.11.0",
                             "sentencepiece==0.2.1", "safetensors==0.6.2", "pillow>=11,<13",
                             "protobuf>=5,<7", "huggingface_hub>=0.34,<1", "imageio>=2.37,<3",
                             "imageio-ffmpeg>=0.6,<1", "ftfy>=6.3,<7",
                             "beautifulsoup4>=4.14,<5", "open-clip-torch>=2.32,<3",
                             "qwen-vl-utils>=0.0.14,<1", "opencv-python-headless>=4.11,<5",
                             "python-dotenv>=1.1,<2", "pyyaml>=6,<7")
             .env({"HF_HOME": "/models/huggingface"})
             .add_local_python_source("src"))

whisperx_image = (modal.Image.debian_slim(python_version="3.11")
                  .apt_install("ffmpeg")
                  .uv_pip_install("torch==2.8.0", "torchvision==0.23.0",
                                  "whisperx==3.8.6", "pydantic>=2.11,<3",
                                  "numpy>=2.1,<3", "soundfile>=0.13,<1",
                                  "python-dotenv>=1.1,<2", "pyyaml>=6,<7")
                  .env({"HF_HOME": "/models/huggingface"})
                  .add_local_python_source("src"))

vision_qa_image = gpu_image


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{2,63}", value):
        raise ValueError(f"invalid identifier: {value!r}")
    return value


def safe_asset(value: str) -> str:
    path = PurePosixPath(value)
    if path.name != value or not re.fullmatch(r"[a-z0-9_]{3,64}", value):
        raise ValueError(f"invalid asset id: {value!r}")
    return value
