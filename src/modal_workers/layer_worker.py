from __future__ import annotations

import json
from pathlib import Path

import modal

from .common import (
    IMAGE_GPU,
    SETTINGS,
    app,
    gpu_image,
    huggingface_secret,
    model_volume,
    production_volume,
    safe_id,
)


@app.cls(image=gpu_image, gpu=IMAGE_GPU, secrets=[huggingface_secret],
         volumes={"/models": model_volume, "/production": production_volume},
         timeout=1800, scaledown_window=30, max_containers=1)
class DepthLayerWorker:
    """Create reusable depth bands and inpainted backing art for 2.5D parallax."""

    @modal.enter()
    def load(self) -> None:
        self.pipe = None

    def _load_model(self) -> None:
        if self.pipe is not None:
            return
        from transformers import pipeline

        model = SETTINGS.get("motion", {}).get("layered", {}).get(
            "depth_model", "depth-anything/Depth-Anything-V2-Small-hf"
        )
        self.pipe = pipeline("depth-estimation", model=model, device=0,
                             model_kwargs={"cache_dir": "/models/huggingface"})
        self.model = model
        model_volume.commit()

    @modal.method()
    def prepare(self, project_id: str, scene_number: int,
                dependency_hash: str = "") -> dict[str, object]:
        import cv2
        import numpy as np
        from PIL import Image

        self._load_model()
        project_id = safe_id(project_id)
        production_volume.reload()
        root = Path("/production") / project_id
        source = root / "images" / f"scene_{scene_number:03}.png"
        output = root / "layers" / f"scene_{scene_number:03}"
        metadata = output / "metadata.json"
        if metadata.is_file():
            saved = json.loads(metadata.read_text())
            if saved.get("dependency_hash") == dependency_hash:
                return {"path": str(output), **saved, "cached": True}
        output.mkdir(parents=True, exist_ok=True)
        image = Image.open(source).convert("RGB")
        result = self.pipe(image)
        depth = np.asarray(result["depth"].resize(image.size), dtype=np.float32)
        depth = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
        q1, q2 = np.quantile(depth, [0.40, 0.72])
        masks = {
            "background": (depth <= q1).astype(np.uint8) * 255,
            "midground": ((depth > q1) & (depth <= q2)).astype(np.uint8) * 255,
            "foreground": (depth > q2).astype(np.uint8) * 255,
        }
        rgb = np.asarray(image)
        for name, mask in masks.items():
            rgba = np.dstack([rgb, mask])
            Image.fromarray(rgba).save(output / f"{name}.png")
        foreground_holes = cv2.bitwise_or(masks["midground"], masks["foreground"])
        backing = cv2.inpaint(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), foreground_holes,
                              7, cv2.INPAINT_TELEA)
        Image.fromarray(cv2.cvtColor(backing, cv2.COLOR_BGR2RGB)).save(
            output / "background_inpainted.png"
        )
        Image.fromarray((depth * 255).astype(np.uint8)).save(output / "depth.png")
        saved = {"dependency_hash": dependency_hash, "model": self.model,
                 "depth_quantiles": [float(q1), float(q2)]}
        metadata.write_text(json.dumps(saved, indent=2))
        production_volume.commit()
        return {"path": str(output), **saved, "cached": False}
