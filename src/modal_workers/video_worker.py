
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import modal

from .common import (
    SETTINGS,
    VIDEO_GPU,
    VIDEO_MAX_CONTAINERS,
    app,
    gpu_image,
    huggingface_secret,
    model_volume,
    production_volume,
    safe_id,
)


@app.cls(image=gpu_image, gpu=VIDEO_GPU, secrets=[huggingface_secret],
         volumes={"/models": model_volume, "/production": production_volume},
         timeout=3600, scaledown_window=30, max_containers=VIDEO_MAX_CONTAINERS)
class WanWorker:
    """Optional Wan 2.1 image-to-video worker; disabled by default due to GPU cost."""

    @modal.enter()
    def load(self) -> None:
        import torch
        from diffusers import WanImageToVideoPipeline

        self.torch = torch
        self.model = SETTINGS["video_generation"]["model"]
        self.pipe = WanImageToVideoPipeline.from_pretrained(
            self.model,
            torch_dtype=torch.bfloat16,
            cache_dir="/models/huggingface",
        ).to("cuda")
        model_volume.commit()

    @modal.method()
    def animate(self, project_id: str, scene_number: int, prompt: str, duration: float,
                seed: int, dependency_hash: str) -> dict[str, object]:
        from diffusers.utils import export_to_video, load_image

        project_id = safe_id(project_id)
        production_volume.reload()
        root = Path("/production") / project_id
        source = root / "images" / f"scene_{scene_number:03}.png"
        output = root / "animation" / f"scene_{scene_number:03}.mp4"
        metadata = output.with_suffix(".metadata.json")
        saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
        if output.is_file() and saved.get("dependency_hash") == dependency_hash:
            return {"path": str(output),
                    "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                    "cached": True}
        # Preserve the platform's portrait composition. Stretching 9:16 artwork to landscape
        # before inference causes severe face/body/boat deformation.
        image = load_image(str(source)).resize((480, 832))
        frames = self.pipe(
            image=image,
            prompt=prompt,
            negative_prompt="morphing, anatomy distortion, text, logo, style change",
            height=832,
            width=480,
            num_frames=81,
            guidance_scale=5.0,
            generator=self.torch.Generator(device="cuda").manual_seed(seed),
        ).frames[0]
        temporary = output.with_suffix(".wan.mp4")
        export_to_video(frames, str(temporary), fps=16)
        result = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-i", str(temporary), "-vf",
             "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
             "-t", str(duration), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             str(output)], capture_output=True, text=True,
        )
        temporary.unlink(missing_ok=True)
        if result.returncode:
            raise RuntimeError(f"Wan FFmpeg normalization failed: {result.stderr}")
        metadata.write_text(json.dumps({"dependency_hash": dependency_hash,
                                        "provider": "wan2.1", "seed": seed}, indent=2))
        production_volume.commit()
        return {"path": str(output),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "cached": False}
