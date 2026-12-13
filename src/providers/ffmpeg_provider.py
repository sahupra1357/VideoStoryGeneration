from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .base_provider import MotionProvider, ProviderResult, RendererProvider


def run_checked(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"Command failed with exit code {result.returncode}: {result.stderr.strip()}"
        )


class FFmpegMotionProvider(MotionProvider):
    def animate(self, image: Path, output: Path, *, duration: float, fps: int, **kwargs: Any) -> ProviderResult:
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = max(1, round(duration * fps))
        fade = min(0.3, duration / 3)
        filtergraph = (
            "scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840,"
            f"zoompan=z='1+0.04*on/{max(frames - 1, 1)}':"
            "x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
            f"d={frames}:s=1080x1920:fps={fps},"
            f"fade=t=out:st={max(duration-fade, 0):.3f}:d={fade:.3f}"
        )
        run_checked(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(image),
                     "-vf", filtergraph, "-frames:v", str(frames), "-an", "-c:v", "libx264",
                     "-preset", "veryfast", "-pix_fmt", "yuv420p", str(output)])
        return ProviderResult(output, {"duration": duration, "frames": frames, "fixture": kwargs.get("fixture", False)})


class FFmpegRenderer(RendererProvider):
    def render(self, clips: list[Path], narration: Path, output: Path, **kwargs: Any) -> ProviderResult:
        output.parent.mkdir(parents=True, exist_ok=True)
        concat = output.parent / "clips.concat.txt"
        concat.write_text("".join(f"file '{clip.resolve()}'\n" for clip in clips), encoding="utf-8")
        artistic = kwargs.get("artistic_ass")
        overlays = kwargs.get("caption_overlays", [])
        music = kwargs.get("music")
        sfx = kwargs.get("sfx")
        command = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                   "-i", str(concat), "-i", str(narration)]
        filter_parts = []
        if music and sfx:
            command.extend(["-i", str(music), "-i", str(sfx)])
            filter_parts.append(
                "[1:a]volume=1[n];[2:a]volume=0.063[m];[3:a]volume=0.04[s];"
                "[n][m][s]amix=inputs=3:duration=first:normalize=0,"
                "loudnorm=I=-14:TP=-1:LRA=11[a]"
            )
            audio_map = "[a]"
        else:
            audio_map = "1:a:0"
        filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"],
                                 capture_output=True, text=True).stdout
        if artistic and " ass " in filters:
            escaped = str(artistic).replace("'", r"\'")
            filter_parts.append(f"[0:v]ass=filename='{escaped}'[vout]")
            video_map = "[vout]"
        elif overlays:
            input_index = 4 if music and sfx else 2
            previous = "0:v"
            for index, item in enumerate(overlays):
                command.extend(["-loop", "1", "-i", str(item["path"])])
                output_label = f"v{index}"
                filter_parts.append(
                    f"[{previous}][{input_index + index}:v]overlay=x=(W-w)/2:y=360:"
                    f"enable='between(t,{item['start']},{item['end']})'[{output_label}]"
                )
                previous = output_label
            video_map = f"[{previous}]"
        else:
            video_map = "0:v:0"
        if filter_parts:
            command.extend(["-filter_complex", ";".join(filter_parts)])
        command.extend(["-map", video_map, "-map", audio_map])
        if artistic or overlays:
            command.extend(["-c:v", "libx264", "-preset", "veryfast"])
        else:
            command.extend(["-c:v", "copy"])
        command.extend(["-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest",
                        "-movflags", "+faststart", str(output)])
        run_checked(command)
        return ProviderResult(output, probe_media(output))


def probe_media(path: Path) -> dict[str, Any]:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams",
                             "-of", "json", str(path)], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)
