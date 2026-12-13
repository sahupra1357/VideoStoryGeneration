from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from PIL import Image

from .common import app, cpu_image, production_volume, safe_id


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300)
def hash_project_assets(project_id: str, relative_paths: list[str]) -> dict[str, str]:
    project_id = safe_id(project_id)
    production_volume.reload()
    root = Path("/production") / project_id
    result = {}
    for relative in relative_paths:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(str(path))
        result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300)
def verify_remote_artifact(path: str, expected_sha256: str) -> bool:
    production_volume.reload()
    candidate = Path(path)
    if not candidate.is_relative_to(Path("/production")) or not candidate.is_file():
        return False
    return hashlib.sha256(candidate.read_bytes()).hexdigest() == expected_sha256


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300,
              max_containers=4)
def validate_image(project_id: str, relative_path: str, expected_width: int = 864,
                   expected_height: int = 1536) -> dict:
    project_id = safe_id(project_id)
    if relative_path.startswith("/") or ".." in Path(relative_path).parts:
        raise ValueError("unsafe image path")
    production_volume.reload()
    path = Path("/production") / project_id / relative_path
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        result = {"path": relative_path, "decoded": True, "width": image.width,
                  "height": image.height,
                  "dimensions_valid": image.size == (expected_width, expected_height)}
    if not result["dimensions_valid"]:
        raise ValueError(f"unexpected image dimensions: {result}")
    return result


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300)
def probe_output(project_id: str) -> dict:
    project_id = safe_id(project_id)
    production_volume.reload()
    path = Path("/production") / project_id / "output" / "final_video.mp4"
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=600,
              max_containers=1)
def finalize_reports(project_id: str, manifest_json: str, metrics_json: str,
                     provenance_json: str = "{}") -> dict:
    project_id = safe_id(project_id)
    production_volume.reload()
    root = Path("/production") / project_id
    manifest = json.loads(manifest_json)
    metrics = json.loads(metrics_json)
    failures: list[str] = []
    image_results = []
    for scene in manifest["scenes"]:
        path = root / scene["image_filename"]
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                valid_size = image.size == (864, 1536)
                image_results.append({"path": str(path.relative_to(root)), "decoded": True,
                                      "width": image.width, "height": image.height,
                                      "dimensions_valid": valid_size})
                if not valid_size:
                    failures.append(f"unexpected image dimensions: {path}")
        except Exception as exc:
            failures.append(f"image validation failed for {path}: {exc}")
    final_path = root / "output" / "final_video.mp4"
    probe = _probe(final_path)
    video = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    audio = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    duration = float(probe.get("format", {}).get("duration", 0))
    target = float(manifest["target_duration_seconds"])
    caption_ranges_valid = all(
        0 <= float(item["start_seconds"]) < float(item["end_seconds"]) <= target + 0.1
        for item in manifest["captions"]
    )
    caption_scene_sync = all(
        float(caption["start_seconds"]) >= float(manifest["scenes"][min(index, len(manifest["scenes"]) - 1)]["start_seconds"]) - 0.1
        and float(caption["end_seconds"]) <= float(manifest["scenes"][min(index, len(manifest["scenes"]) - 1)]["end_seconds"]) + 0.1
        for index, caption in enumerate(manifest["captions"])
    )
    required = [root / "audio" / "narration.wav", root / "audio" / "background_music.wav",
                root / "audio" / "sound_effects" / "environment.wav",
                root / "captions" / "artistic.ass", root / "captions" / "subtitles.srt",
                *[root / "animation" / f"scene_{index:03}.mp4"
                  for index in range(1, len(manifest["scenes"]) + 1)],
                *[root / "thumbnail" / name for name in (
                    "thumbnail_primary.png", "thumbnail_alternative_01.png",
                    "thumbnail_alternative_02.png")]]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    loudness = _measure_loudness(final_path)
    decode_result = subprocess.run(["ffmpeg", "-v", "error", "-i", str(final_path),
                                    "-f", "null", "-"], capture_output=True, text=True)
    scene_durations_valid = True
    motion_results = []
    for index, scene in enumerate(manifest["scenes"], start=1):
        clip_path = root / "animation" / f"scene_{index:03}.mp4"
        clip_probe = _probe(clip_path)
        clip_duration = float(clip_probe.get("format", {}).get("duration", 0))
        if abs(clip_duration - float(scene["duration_seconds"])) > 0.08:
            scene_durations_valid = False
        motion_results.append(_motion_quality(clip_path))
    checks = {
        "all_scene_images_valid": len(image_results) == len(manifest["scenes"]) and not failures,
        "missing_assets": not missing,
        "resolution": (video.get("width"), video.get("height")) == (1080, 1920),
        "frame_rate": video.get("r_frame_rate") == "30/1",
        "video_codec": video.get("codec_name") == "h264",
        "pixel_format": video.get("pix_fmt") == "yuv420p",
        "audio_codec": audio.get("codec_name") == "aac",
        "duration_matches_resolved_timeline": abs(duration - target) <= 0.15,
        "caption_ranges_valid": caption_ranges_valid,
        "caption_scene_sync": caption_scene_sync,
        "full_video_decode": decode_result.returncode == 0,
        "scene_durations_valid": scene_durations_valid,
        "motion_quality_valid": all(item["passed"] for item in motion_results),
        "audio_not_clipping": float(loudness.get("input_tp", "99")) <= -1.5,
    }
    qa = {"project_id": project_id, "passed": all(checks.values()), "checks": checks,
          "failures": failures, "missing_assets": missing, "images": image_results,
          "loudness": loudness, "probe": probe,
          "motion": motion_results,
          "subjective_vision_qa": ({"completed": True,
                                     "evaluator_version": metrics.get("vision_evaluator_version"),
                                     "scenes": metrics["visual_qa"],
                                     "disclaimer": "Heuristic scores are not objective guarantees."}
                                    if metrics.get("visual_qa") else
                                    {"completed": False,
                                     "reason": "Optional VLM not configured; no subjective score fabricated."})}
    metrics["production_storage_bytes"] = sum(
        path.stat().st_size for path in root.rglob("*") if path.is_file()
    )
    cost = _cost_report(metrics)
    manifest["asset_status"] = {
        key: "completed" if qa["passed"] else "failed"
        for key in manifest.get("asset_status", {})
    }
    (root / "resolved_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (root / "qa_report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
    (root / "cost_report.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    (root / "provenance_report.json").write_text(
        json.dumps(json.loads(provenance_json), indent=2), encoding="utf-8"
    )
    production_volume.commit()
    return {"qa_passed": qa["passed"], "qa_report": str(root / "qa_report.json"),
            "cost_report": str(root / "cost_report.json"), "checks": checks}


def _probe(path: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def _measure_loudness(path: Path) -> dict:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af",
         "loudnorm=I=-14:TP=-1:LRA=11:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    matches = re.findall(r"\{[^{}]*\}", result.stderr, re.DOTALL)
    if not matches:
        return {"measurement_error": result.stderr[-1000:]}
    return json.loads(matches[-1])


def _motion_quality(path: Path) -> dict[str, object]:
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(str(path))
    differences: list[float] = []
    black_frames = 0
    previous = None
    sampled = 0
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % 10 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            black_frames += int(float(gray.mean()) < 2.0)
            if previous is not None:
                differences.append(float(np.mean(cv2.absdiff(gray, previous))))
            previous = gray
            sampled += 1
        frame_index += 1
    capture.release()
    freeze_ratio = (sum(value < 0.02 for value in differences) / len(differences)
                    if differences else 1.0)
    flash_ratio = (sum(value > 80 for value in differences) / len(differences)
                   if differences else 0.0)
    passed = sampled >= 2 and black_frames == 0 and freeze_ratio < 0.98 and flash_ratio < 0.15
    return {"path": path.name, "passed": passed, "sampled_frames": sampled,
            "black_frames": black_frames, "freeze_ratio": round(freeze_ratio, 4),
            "flash_ratio": round(flash_ratio, 4),
            "mean_frame_difference": round(sum(differences) / len(differences), 4)
            if differences else 0.0}


def _cost_report(metrics: dict) -> dict:
    rates = {"gpu:A100-80GB": 0.000694, "gpu:L4": 0.000222, "cpu": 0.0000131}
    memory_gib = {"gpu:A100-80GB": 80.0, "gpu:L4": 24.0, "cpu": 8.0, "external": 0.0}
    memory_rate = 0.00000222
    totals: dict[str, float] = {}
    calls = metrics.get("cumulative_calls") or metrics.get("calls", [])
    for call in calls:
        resource = call.get("resource", "cpu")
        totals[resource] = totals.get(resource, 0.0) + float(call.get("duration_seconds", 0))
    estimated = sum(seconds * rates.get(resource, 0.0) for resource, seconds in totals.items())
    estimated_memory = sum(seconds * memory_gib.get(resource, 0.0) * memory_rate
                           for resource, seconds in totals.items())
    return {"currency": "USD", "resource_seconds_observed": totals,
            "generation_requests": len(calls),
            "failed_or_blocked_requests": sum(
                call.get("status") in {"failed", "blocked"} or call.get("failed") is True
                for call in calls
            ),
            "retry_count_current_invocation": metrics.get("retry_count", 0),
            "accounting_scope": ("project_lifetime" if metrics.get("cumulative_calls")
                                 else "current_invocation"),
            "estimated_compute_cost_usd": round(estimated, 6),
            "estimated_memory_cost_usd": round(estimated_memory, 6),
            "production_storage_bytes": metrics.get("production_storage_bytes", 0),
            "persistent_storage_cost_usd": None,
            "actual_billed_cost_usd": None,
            "external_api_cost_usd": metrics.get("external_api_cost_usd", 0.0),
            "disclaimer": "Observed wall time and public rates estimate cost; consult Modal billing for actual charges."}
