from __future__ import annotations

import hashlib
import json
from pathlib import Path

import modal

from .common import (
    IMAGE_GPU,
    IMAGE_MAX_CONTAINERS,
    SETTINGS,
    app,
    gpu_image,
    huggingface_secret,
    model_volume,
    production_volume,
    safe_asset,
    safe_id,
)


@app.cls(image=gpu_image, gpu=IMAGE_GPU,
         volumes={"/models": model_volume, "/production": production_volume},
         secrets=[huggingface_secret],
         timeout=1800, scaledown_window=60, max_containers=IMAGE_MAX_CONTAINERS)
class FluxWorker:
    @modal.enter()
    def load(self) -> None:
        import torch
        from diffusers import FluxPipeline
        self.torch = torch
        self.model = SETTINGS["image_generation"].get(
            "model", "black-forest-labs/FLUX.1-schnell"
        )
        self.pipe = FluxPipeline.from_pretrained(
            self.model, torch_dtype=torch.bfloat16, cache_dir="/models/huggingface"
        ).to("cuda")
        model_volume.commit()

    @modal.method()
    def generate(self, prompt: str, project_id: str, asset_id: str, seed: int = 42,
                 output_kind: str = "images", dependency_hash: str = "",
                 reference_paths: list[str] | None = None,
                 negative_prompt: str | None = None,
                 model: str | None = None) -> dict[str, object]:
        project_id, asset_id = safe_id(project_id), safe_asset(asset_id)
        if output_kind not in {"images", "references", "thumbnail"}:
            raise ValueError("invalid output kind")
        production_volume.reload()
        path = Path("/production") / project_id / output_kind / f"{asset_id}.png"
        metadata_path = path.with_suffix(".metadata.json")
        metadata = {}
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
        if (path.is_file() and path.stat().st_size > 0
                and metadata.get("dependency_hash") == dependency_hash):
            return {"path": str(path), "model": self.model,
                    "seed": seed, "cached": True, "dependency_hash": dependency_hash,
                    "prompt_word_count": metadata.get("prompt_word_count"),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        path.parent.mkdir(parents=True, exist_ok=True)
        generator = self.torch.Generator(device="cuda").manual_seed(seed)
        image_settings = SETTINGS["image_generation"]
        image = self.pipe(prompt=prompt, height=int(image_settings["height"]),
                          width=int(image_settings["width"]),
                          num_inference_steps=int(image_settings["inference_steps"]),
                          guidance_scale=0.0, max_sequence_length=256, generator=generator).images[0]
        temporary = path.with_suffix(".tmp.png")
        image.save(temporary)
        temporary.replace(path)
        prompt_path = path.with_suffix(".prompt.txt")
        prompt_path.write_text(prompt, encoding="utf-8")
        metadata_path.write_text(json.dumps({
            "dependency_hash": dependency_hash,
            "model": self.model,
            "seed": seed,
            "prompt_word_count": len(prompt.split()),
            "max_sequence_length": 256,
            "prompt_length_warning": len(prompt.split()) > 220,
        }, indent=2), encoding="utf-8")
        production_volume.commit()
        return {"path": str(path), "model": self.model,
                "seed": seed, "cached": False, "dependency_hash": dependency_hash,
                "prompt_word_count": len(prompt.split()),
                "prompt_length_warning": len(prompt.split()) > 220,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@app.cls(image=gpu_image, gpu=IMAGE_GPU,
         volumes={"/models": model_volume, "/production": production_volume},
         secrets=[huggingface_secret], timeout=1800, scaledown_window=60,
         max_containers=IMAGE_MAX_CONTAINERS)
class FluxKontextWorker:
    """Reference-conditioned FLUX generation using the official Kontext pipeline."""

    @modal.enter()
    def load(self) -> None:
        import torch
        from diffusers import FluxKontextPipeline

        self.torch = torch
        self.model = "black-forest-labs/FLUX.1-Kontext-dev"
        self.pipe = FluxKontextPipeline.from_pretrained(
            self.model, torch_dtype=torch.bfloat16, cache_dir="/models/huggingface"
        ).to("cuda")
        model_volume.commit()

    @modal.method()
    def generate(self, prompt: str, project_id: str, asset_id: str,
                 reference_paths: list[str], seed: int = 42,
                 dependency_hash: str = "", negative_prompt: str | None = None,
                 output_kind: str = "images", model: str | None = None) -> dict[str, object]:
        from PIL import Image

        project_id, asset_id = safe_id(project_id), safe_asset(asset_id)
        if not reference_paths:
            raise ValueError("Flux Kontext requires at least one reference image")
        production_volume.reload()
        resolved = [Path("/production") / project_id / path for path in reference_paths]
        if any(not path.is_file() for path in resolved):
            raise FileNotFoundError("one or more configured reference images are missing")
        # Kontext accepts one input image. A contact sheet preserves all supplied identities.
        opened = [Image.open(path).convert("RGB") for path in resolved]
        cell_width = min(512, max(image.width for image in opened))
        resized = [image.resize((cell_width, round(image.height * cell_width / image.width)))
                   for image in opened]
        sheet = Image.new("RGB", (cell_width * len(resized), max(x.height for x in resized)), "white")
        for index, image in enumerate(resized):
            sheet.paste(image, (index * cell_width, 0))
        output = Path("/production") / project_id / "images" / f"{asset_id}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        generator = self.torch.Generator(device="cuda").manual_seed(seed)
        image = self.pipe(
            image=sheet, prompt=prompt, guidance_scale=2.5,
            num_inference_steps=28, generator=generator,
        ).images[0]
        image = image.resize((864, 1536))
        image.save(output)
        reference_hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in resolved]
        output.with_suffix(".metadata.json").write_text(json.dumps({
            "dependency_hash": dependency_hash, "model": self.model, "seed": seed,
            "reference_paths": reference_paths, "reference_hashes": reference_hashes,
        }, indent=2))
        production_volume.commit()
        return {"path": str(output), "model": self.model, "seed": seed,
                "reference_hashes": reference_hashes,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


@app.cls(image=gpu_image, gpu=IMAGE_GPU,
         volumes={"/models": model_volume, "/production": production_volume},
         secrets=[huggingface_secret], timeout=1800, scaledown_window=60,
         max_containers=IMAGE_MAX_CONTAINERS)
class SDXLIPAdapterWorker:
    """SDXL with IP-Adapter identity/style conditioning."""

    @modal.enter()
    def load(self) -> None:
        import torch
        from diffusers import AutoPipelineForText2Image

        self.torch = torch
        self.model = "stabilityai/stable-diffusion-xl-base-1.0"
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            self.model, torch_dtype=torch.float16, variant="fp16",
            cache_dir="/models/huggingface",
        ).to("cuda")
        self.pipe.load_ip_adapter(
            "h94/IP-Adapter", subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
        )
        self.pipe.set_ip_adapter_scale(0.65)
        model_volume.commit()

    @modal.method()
    def generate(self, prompt: str, project_id: str, asset_id: str,
                 reference_paths: list[str], seed: int = 42,
                 dependency_hash: str = "", negative_prompt: str = "",
                 output_kind: str = "images", model: str | None = None) -> dict[str, object]:
        from PIL import Image

        project_id, asset_id = safe_id(project_id), safe_asset(asset_id)
        production_volume.reload()
        resolved = [Path("/production") / project_id / path for path in reference_paths]
        if not resolved or any(not path.is_file() for path in resolved):
            raise FileNotFoundError("SDXL IP-Adapter reference images are missing")
        references = [Image.open(path).convert("RGB") for path in resolved]
        output = Path("/production") / project_id / "images" / f"{asset_id}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        image = self.pipe(
            prompt=prompt, negative_prompt=negative_prompt or None,
            ip_adapter_image=references[0] if len(references) == 1 else references,
            width=768, height=1344, num_inference_steps=30,
            generator=self.torch.Generator("cuda").manual_seed(seed),
        ).images[0].resize((864, 1536))
        image.save(output)
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in resolved]
        output.with_suffix(".metadata.json").write_text(json.dumps({
            "dependency_hash": dependency_hash, "model": self.model,
            "reference_hashes": hashes, "seed": seed,
        }, indent=2))
        production_volume.commit()
        return {"path": str(output), "model": self.model, "seed": seed,
                "reference_hashes": hashes,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
