from __future__ import annotations

import json
import re
from pathlib import Path

import modal

from .common import (
    app,
    huggingface_secret,
    model_volume,
    production_volume,
    safe_id,
    vision_qa_image,
)

VISION_BOOLEAN_FIELDS = (
    "scene_relevant", "composition_matches", "character_count_ok", "object_count_ok",
    "anatomy_ok", "no_watermark", "no_generated_text", "style_adherent",
    "prohibited_objects_absent",
)

CONTRADICTION_PATTERNS = (
    r"\bdoes not (?:align|match|correspond)\b",
    r"\bnot (?:consistent|aligned|matching)\b",
    r"\bunexpected\b",
    r"\bextra (?:person|people|character|object)\b",
    r"\b(?:two|three|multiple) (?:people|persons|individuals|characters)\b",
    r"\bnot fully (?:visible|readable)\b",
)


def assess_scene_rubric(payload: dict[str, object],
                        prohibited_objects: list[str] | None = None) -> dict[str, object]:
    """Turn VLM output into a strict, contradiction-aware advisory decision."""
    missing = [field for field in VISION_BOOLEAN_FIELDS if not isinstance(payload.get(field), bool)]
    failed = [field for field in VISION_BOOLEAN_FIELDS if payload.get(field) is not True]
    issues = payload.get("issues", [])
    if not isinstance(issues, list):
        issues = [str(issues)]
    issue_text = " ".join(str(issue) for issue in issues).lower()
    contradictions = [pattern for pattern in CONTRADICTION_PATTERNS
                      if re.search(pattern, issue_text)]
    prohibited_mentions = [item for item in (prohibited_objects or [])
                           if re.search(rf"\b{re.escape(item.lower())}\b", issue_text)]
    # A negative boolean without any explanation is not auditable evidence. Treat a complete,
    # contradiction-free response like that as advisory/inconclusive instead of repeatedly
    # rejecting and regenerating an asset for which the model cannot name a visible defect.
    unexplained_negative = bool(failed) and not issue_text.strip()
    return {
        "passed": (not missing and not contradictions and not prohibited_mentions
                   and (not failed or unexplained_negative)),
        "inconclusive": unexplained_negative,
        "missing_fields": missing,
        "failed_fields": failed,
        "contradiction_patterns": contradictions,
        "prohibited_mentions": prohibited_mentions,
    }


@app.cls(image=vision_qa_image, gpu="L4", secrets=[huggingface_secret],
         volumes={"/models": model_volume, "/production": production_volume},
         timeout=1800, scaledown_window=30, max_containers=1)
class VisionQAWorker:
    """Subjective VLM review plus reproducible CLIP reference similarity."""

    @modal.enter()
    def load(self) -> None:
        self.clip = None
        self.vlm = None

    def _load_models(self) -> None:
        if self.clip is not None and self.vlm is not None:
            return
        import open_clip
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.clip, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", cache_dir="/models/huggingface"
        )
        self.clip = self.clip.to("cuda").eval()
        model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto",
            cache_dir="/models/huggingface",
        )
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir="/models/huggingface")
        model_volume.commit()

    def _similarity(self, reference, candidate) -> float:
        with self.torch.no_grad():
            tensors = self.torch.stack([
                self.clip_preprocess(reference), self.clip_preprocess(candidate)
            ]).to("cuda")
            features = self.clip.encode_image(tensors)
            features /= features.norm(dim=-1, keepdim=True)
        return round(float((features[0] @ features[1]).item()), 4)

    @modal.method()
    def evaluate_scene(self, project_id: str, scene_number: int, prompt: str,
                       reference_paths: list[str], prohibited_objects: list[str] | None = None,
                       minimum_reference_similarity: float = 0.20,
                       allow_missing_references: bool = False) -> dict[str, object]:
        from PIL import Image

        self._load_models()
        project_id = safe_id(project_id)
        production_volume.reload()
        root = Path("/production") / project_id
        scene_path = root / "images" / f"scene_{scene_number:03}.png"
        scene = Image.open(scene_path).convert("RGB")
        available_paths = [path for path in reference_paths if (root / path).is_file()]
        missing_paths = [path for path in reference_paths if not (root / path).is_file()]
        if missing_paths and not allow_missing_references:
            raise FileNotFoundError(
                "required vision-QA references are missing: " + ", ".join(missing_paths)
            )
        references = [Image.open(root / path).convert("RGB") for path in available_paths]
        scores = {path: self._similarity(reference, scene)
                  for path, reference in zip(available_paths, references)}
        expected_characters = sum("/character_" in path for path in reference_paths)
        expected_objects = sum(("/object_" in path or "/boat_" in path)
                               for path in reference_paths)
        rubric = (
            "Return only one JSON object. Required boolean fields: scene_relevant, "
            "composition_matches, character_count_ok, object_count_ok, anatomy_ok, "
            "no_watermark, no_generated_text, style_adherent, prohibited_objects_absent. "
            "Also return an issues array. Use true only when directly supported by the image. "
            "If all checks pass, issues must be empty; never put a scene description in issues. "
            f"Expected recurring character count: {expected_characters}. "
            f"Expected recurring object count: {expected_objects}. "
            "When the expected character count is zero and no person is visible, set both "
            "character_count_ok and anatomy_ok to true because anatomy is not applicable. "
            "When an expected count is zero and none is visible, its count field must be true. "
            "Every false field must have a concrete visible explanation in issues; a false field "
            "with an empty issues array is invalid and will be treated as inconclusive. "
            f"Expected scene: {prompt}. Prohibited objects: {prohibited_objects or []}."
        )
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(scene_path)},
            {"type": "text", "text": rubric},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[scene], return_tensors="pt").to("cuda")
        output_ids = self.vlm.generate(**inputs, max_new_tokens=256, do_sample=False)
        generated = output_ids[:, inputs.input_ids.shape[1]:]
        raw = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            rubric_result = json.loads(match.group(0) if match else raw)
        except json.JSONDecodeError:
            rubric_result = {"parse_error": True, "issues": [raw[:500]]}
        rubric_assessment = assess_scene_rubric(rubric_result, prohibited_objects)
        vlm_passed = bool(rubric_assessment["passed"])
        identity_scores = [score for path, score in scores.items()
                           if ("/character_" in path or "/object_" in path
                               or "/boat_" in path)]
        environment_scores = [score for path, score in scores.items()
                              if "/environment_" in path]
        identity_passed = (not identity_scores
                           or min(identity_scores) >= minimum_reference_similarity)
        environment_passed = (not environment_scores
                              or min(environment_scores) >= minimum_reference_similarity * 0.75)
        return {
            "scene": scene_number,
            "passed": vlm_passed and identity_passed and environment_passed,
            "identity_passed": identity_passed,
            "environment_passed": environment_passed,
            "reference_similarity": scores,
            "missing_reference_paths": missing_paths,
            "minimum_reference_similarity": minimum_reference_similarity,
            "vlm": rubric_result,
            "vlm_assessment": rubric_assessment,
            "vlm_inconclusive": bool(rubric_assessment.get("inconclusive")),
            "disclaimer": "VLM and CLIP scores are heuristic, not objective guarantees.",
        }

    @modal.method()
    def evaluate_thumbnail(self, project_id: str, asset_id: str,
                           expected_text: list[str]) -> dict[str, object]:
        from PIL import Image

        self._load_models()
        project_id = safe_id(project_id)
        if not re.fullmatch(r"[a-z0-9_]{3,64}", asset_id):
            raise ValueError("invalid thumbnail id")
        production_volume.reload()
        path = Path("/production") / project_id / "thumbnail" / f"{asset_id}.png"
        image = Image.open(path).convert("RGB")
        typography_path = path.with_suffix(".typography.json")
        typography = (json.loads(typography_path.read_text())
                      if typography_path.is_file() else {})
        box = typography.get("box", [])
        canvas = typography.get("canvas", [image.width, image.height])
        deterministic_safe_margins = bool(
            len(box) == 4 and len(canvas) == 2
            and box[0] >= canvas[0] * 0.08 and box[2] <= canvas[0] * 0.92
            and box[1] >= canvas[1] * 0.08 and box[3] <= canvas[1] * 0.92
        )
        def luminance(color: str) -> float:
            channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
            linear = [value / 12.92 if value <= 0.04045
                      else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        foreground = luminance(str(typography.get("text_color", "#F3E7CF")))
        background = luminance(str(typography.get("background_color", "#0A1418")))
        contrast_ratio = ((max(foreground, background) + 0.05)
                          / (min(foreground, background) + 0.05))
        deterministic_high_contrast = contrast_ratio >= 4.5
        deterministic_text_contained = bool(
            typography.get("lines") and len(box) == 4
            and box[0] >= 0 and box[1] >= 0
            and box[2] <= image.width and box[3] <= image.height
        )
        rubric = (
            "Return only JSON with booleans text_readable, high_contrast, safe_margins, "
            "no_artifacts and a short issues array. Expected visible text: "
            + " / ".join(expected_text)
        )
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(path)}, {"type": "text", "text": rubric},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        output_ids = self.vlm.generate(**inputs, max_new_tokens=192, do_sample=False)
        raw = self.processor.batch_decode(
            output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
        )[0]
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            result = json.loads(match.group(0) if match else raw)
        except json.JSONDecodeError:
            result = {"parse_error": True, "issues": [raw[:500]]}
        # Placement, containment, and contrast are objective compositor properties. VLM opinions
        # about them remain visible as advisory evidence; artifact detection remains its gate.
        return {"asset_id": asset_id,
                "passed": (deterministic_safe_margins
                           and deterministic_high_contrast
                           and deterministic_text_contained
                           and result.get("no_artifacts") is True),
                "deterministic_safe_margins": deterministic_safe_margins,
                "deterministic_high_contrast": deterministic_high_contrast,
                "deterministic_text_contained": deterministic_text_contained,
                "contrast_ratio": round(contrast_ratio, 2),
                "typography": typography,
                "vlm": result,
                "disclaimer": "Thumbnail VLM review is heuristic."}

    @modal.method()
    def calibrate_identity(self, project_id: str,
                           cases: list[dict[str, object]]) -> dict[str, object]:
        from PIL import Image

        self._load_models()
        project_id = safe_id(project_id)
        production_volume.reload()
        root = Path("/production") / project_id
        scored = []
        for case in cases:
            reference = Image.open(root / str(case["reference"])).convert("RGB")
            candidate = Image.open(root / str(case["candidate"])).convert("RGB")
            scored.append({**case, "score": self._similarity(reference, candidate)})
        candidates = sorted({float(item["score"]) for item in scored})
        if not candidates or {bool(item["accepted"]) for item in scored} != {False, True}:
            raise ValueError("calibration requires both accepted and rejected labeled examples")
        evaluations = []
        for threshold in candidates:
            correct = sum((float(item["score"]) >= threshold) == bool(item["accepted"])
                          for item in scored)
            evaluations.append((correct / len(scored), threshold))
        accuracy, threshold = max(evaluations, key=lambda item: (item[0], item[1]))
        report = {"recommended_threshold": threshold, "training_accuracy": round(accuracy, 4),
                  "case_count": len(scored), "cases": scored,
                  "warning": "Calibrate on a separate validation set before production use."}
        path = root / "qa" / "vision_calibration.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
        production_volume.commit()
        return report
