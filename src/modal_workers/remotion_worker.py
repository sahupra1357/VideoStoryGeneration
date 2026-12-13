from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import modal

from .common import app, production_volume, safe_id

remotion_image = (modal.Image.debian_slim(python_version="3.11")
                  .apt_install(
                      "ffmpeg", "nodejs", "npm", "fonts-dejavu-core", "curl",
                      "ca-certificates", "fontconfig",
                      "libnss3", "libdbus-1-3", "libatk1.0-0", "libgbm-dev",
                      "libasound2", "libxrandr2", "libxkbcommon-dev", "libxfixes3",
                      "libxcomposite1", "libxdamage1", "libatk-bridge2.0-0",
                      "libpango-1.0-0", "libcairo2", "libcups2",
                  )
                  .run_commands(
                      "mkdir -p /usr/local/share/fonts/caveat && "
                      "curl -fsSL "
                      "https://raw.githubusercontent.com/googlefonts/caveat/"
                      "59745e818ef7973e11e70cb1358d0e902b56c5fc/"
                      "fonts/ttf/Caveat-Bold.ttf "
                      "-o /usr/local/share/fonts/caveat/Caveat-Bold.ttf && fc-cache -f"
                  )
                  .uv_pip_install("python-dotenv>=1.1,<2", "pyyaml>=6,<7")
                  .add_local_dir("remotion", "/remotion", copy=True)
                  .run_commands(
                      "cd /remotion && npm install --no-audit --no-fund",
                      "cd /remotion && npx remotion browser ensure",
                  )
                  .add_local_python_source("src"))


def run_remotion(command: list[str]) -> None:
    """Run Remotion while preserving actionable renderer diagnostics."""
    result = subprocess.run(
        command, cwd="/remotion", capture_output=True, text=True, check=False,
    )
    if result.returncode:
        diagnostics = "\n".join(part.strip() for part in (result.stdout, result.stderr)
                                if part.strip())
        raise RuntimeError(
            f"Remotion exited with status {result.returncode}:\n{diagnostics[-12_000:]}"
        )


@app.function(image=remotion_image, volumes={"/production": production_volume},
              timeout=1800, max_containers=1)
def render_remotion(project_id: str, manifest_json: str) -> str:
    project_id = safe_id(project_id)
    manifest = json.loads(manifest_json)
    fps = int(manifest.get("fps", 30))
    project = Path("/production") / project_id
    public = Path("/remotion/public")
    public.mkdir(exist_ok=True)
    link = public / "project"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(project, target_is_directory=True)
    scenes = []
    cursor = 0
    for index, scene in enumerate(manifest["scenes"], start=1):
        frames = max(1, round(float(scene["duration_seconds"]) * fps))
        scenes.append({"file": f"scene_{index:03}.mp4", "startFrame": cursor,
                       "durationFrames": frames,
                       "transition": str(scene.get("transition", "cut"))})
        cursor += frames
    captions = [{
        "text": item["text"], "startFrame": round(float(item["start_seconds"]) * fps),
        "durationFrames": max(1, round((float(item["end_seconds"])
                                        - float(item["start_seconds"])) * fps)),
    } for item in manifest.get("captions", [])]
    props = {"fps": fps, "durationFrames": cursor, "scenes": scenes, "captions": captions}
    raw_output = project / "output" / "remotion_raw.mp4"
    output = project / "output" / "final_video.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    run_remotion([
        "npx", "remotion", "render", "src/index.tsx", "VideoStudio", str(raw_output),
        "--props", json.dumps(props), "--codec", "h264", "--pixel-format", "yuv420p",
    ])
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-i", str(raw_output),
        "-c:v", "copy", "-af", "loudnorm=I=-17:TP=-3:LRA=11,alimiter=limit=0.70",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
        str(output),
    ], check=True)
    raw_output.unlink(missing_ok=True)
    production_volume.commit()
    return str(output)


@app.function(image=remotion_image, timeout=600, max_containers=1)
def smoke_test_remotion() -> dict[str, object]:
    output = Path(tempfile.mkdtemp(prefix="remotion-smoke-")) / "output.mp4"
    run_remotion([
        "npx", "remotion", "render", "src/index.tsx", "Smoke", str(output),
        "--codec", "h264", "--pixel-format", "yuv420p",
    ])
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate", "-show_entries", "format=duration",
        "-of", "json", str(output),
    ], check=True, capture_output=True, text=True)
    return {"ok": output.is_file() and output.stat().st_size > 0,
            "probe": json.loads(probe.stdout)}
