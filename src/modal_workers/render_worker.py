from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from .common import app, cpu_image, production_volume, safe_id


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300,
              max_containers=1)
def initialize_project(project_id: str, manifest_json: str, resolved: bool = False) -> str:
    project_id = safe_id(project_id)
    root = Path("/production") / project_id
    manifest = json.loads(manifest_json)
    for name in ("script", "references", "images", "audio/sound_effects", "animation",
                 "captions", "thumbnail", "publishing", "output"):
        (root / name).mkdir(parents=True, exist_ok=True)
    manifest_name = "resolved_manifest.json" if resolved else "production_manifest.json"
    (root / manifest_name).write_text(manifest_json, encoding="utf-8")
    (root / "script" / "narration_clean.txt").write_text(manifest["narration"]["clean"] + "\n")
    (root / "script" / "narration_expressive.txt").write_text(manifest["narration"]["expressive"] + "\n")
    (root / "script" / "voice_direction.json").write_text(json.dumps(manifest["voice_settings"], indent=2))
    srt: list[str] = []
    for index, scene in enumerate(manifest["scenes"], start=1):
        srt.extend([str(index), f"{_srt(scene['start_seconds'])} --> {_srt(scene['end_seconds'])}",
                    scene["narration_text"], ""])
    (root / "captions" / "subtitles.srt").write_text("\n".join(srt))
    (root / "captions" / "captions.json").write_text(json.dumps(manifest["captions"], indent=2))
    (root / "captions" / "artistic.ass").write_text(_artistic_ass(manifest["captions"]))
    pub = manifest["publishing_metadata"]
    (root / "publishing" / "facebook_caption.txt").write_text(pub["facebook"] + "\n")
    (root / "publishing" / "facebook_short.txt").write_text(
        pub.get("facebook_short", "") + "\n"
    )
    (root / "publishing" / "instagram_caption.txt").write_text(pub["instagram"] + "\n")
    (root / "publishing" / "youtube_title.txt").write_text(pub["youtube_title"] + "\n")
    (root / "publishing" / "youtube_description.txt").write_text(
        pub["youtube_description"] + "\n"
    )
    (root / "publishing" / "pinned_comment.txt").write_text(
        pub.get("pinned_comment", "") + "\n"
    )
    (root / "publishing" / "tiktok_caption.txt").write_text(
        pub.get("tiktok", pub.get("instagram", "")) + "\n"
    )
    (root / "publishing" / "youtube_metadata.txt").write_text(
        pub["youtube_title"] + "\n\n" + pub["youtube_description"] + "\n\nPinned: "
        + pub.get("pinned_comment", "") + "\n")
    (root / "publishing" / "hashtags.json").write_text(json.dumps(manifest["hashtags"], indent=2))
    production_volume.commit()
    return str(root)


def _srt(seconds: float) -> str:
    millis = round(seconds * 1000)
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def _ass_time(seconds: float) -> str:
    centis = round(seconds * 100)
    hours, rem = divmod(centis, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02}:{secs:02}.{cs:02}"


def _ass_color(hex_color: str) -> str:
    value = hex_color.lstrip("#")
    red, green, blue = value[0:2], value[2:4], value[4:6]
    return f"&H00{blue}{green}{red}"


def _artistic_ass(captions: list[dict]) -> str:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Artistic,Caveat,92,&H00FFFFFF,&H00FFFFFF,&H00172831,&H78000000,-1,0,0,0,100,100,1,0,3,4,1,8,90,90,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for caption in captions:
        text = caption["text"].replace("\n", r"\N").replace("/", r"\N")
        font_size = min(int(caption["font_size"]), 86)
        text = text.replace("STILL BEING WRITTEN", r"STILL BEING\NWRITTEN")
        text = text.replace("RETURN TO YOURSELF", r"RETURN TO\NYOURSELF")
        text = text.replace("YOU ARE THE OCEAN", r"YOU ARE\NTHE OCEAN")
        override = (r"{\fad(200,180)\an8\pos(540,300)\bord4\shad1"
                    f"\\fs{font_size}\\frz0"
                    f"\\c{_ass_color(caption['color'])}" + "}")
        events.append(
            f"Dialogue: 0,{_ass_time(caption['start_seconds'])},"
            f"{_ass_time(caption['end_seconds'])},Artistic,,0,0,0,,{override}{text}"
        )
    return header + "\n".join(events) + "\n"


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=900,
              max_containers=4)
def animate_scene(project_id: str, scene_number: int, duration: float, fps: int = 30,
                  dependency_hash: str = "", motion: str = "", transition: str = "cut") -> dict[str, object]:
    project_id = safe_id(project_id)
    if not 1 <= scene_number <= 999 or duration <= 0:
        raise ValueError("invalid scene animation parameters")
    production_volume.reload()
    root = Path("/production") / project_id
    source = root / "images" / f"scene_{scene_number:03}.png"
    output = root / "animation" / f"scene_{scene_number:03}.mp4"
    metadata = output.with_suffix(".metadata.json")
    cached = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if (output.is_file() and output.stat().st_size > 0
            and cached.get("dependency_hash") == dependency_hash):
        return {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "cached": True}
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"committed scene image is unavailable: {source}")
    frames = max(1, round(duration * fps))
    denominator = max(frames - 1, 1)
    motion_lower = motion.lower()
    if "horizontal" in motion_lower:
        x_expr = f"(iw-iw/zoom)*on/{denominator}"
        y_expr = "ih/2-ih/zoom/2"
    elif "vertical" in motion_lower or "upward" in motion_lower:
        x_expr = "iw/2-iw/zoom/2"
        y_expr = f"(ih-ih/zoom)*on/{denominator}"
    elif "diagonal" in motion_lower:
        x_expr = f"(iw-iw/zoom)*on/{denominator}"
        y_expr = f"(ih-ih/zoom)*on/{denominator}"
    else:
        x_expr = "iw/2-iw/zoom/2"
        y_expr = "ih/2-ih/zoom/2"
    zoom_amount = 0.07 if "seven" in motion_lower or "7%" in motion_lower else 0.04
    if "pullback" in motion_lower or "1.08" in motion_lower:
        zoom_expr = f"1.08-0.08*on/{denominator}"
    else:
        zoom_expr = f"1+{zoom_amount}*on/{denominator}"
    if "rain" in motion_lower or "storm" in motion_lower:
        atmosphere = "noise=alls=7:allf=t,drawgrid=w=137:h=83:t=1:c=white@0.035,"
    elif "cloud" in motion_lower or "mist" in motion_lower:
        atmosphere = "gblur=sigma=0.6,noise=alls=3:allf=t,"
    elif "wave" in motion_lower or "water" in motion_lower:
        atmosphere = "noise=alls=4:allf=t,unsharp=5:5:0.25:5:5:0.0,"
    else:
        atmosphere = "noise=alls=3:allf=t,"
    warmth = "colorbalance=rs=.025:gs=.015:bs=-.015," if scene_number >= 9 else ""
    transition_lower = transition.lower()
    fade_in = "fade=t=in:st=0:d=0.25," if "fade" in transition_lower else ""
    fade_out = (f"fade=t=out:st={max(duration - 0.3, 0):.3f}:d=0.3,"
                if "fade" in transition_lower or scene_number == 12 else "")
    vf = ("scale=2160:3840:force_original_aspect_ratio=increase,crop=2160:3840,"
          f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
          f"d={frames}:s=1080x1920:fps={fps},{atmosphere}{warmth}{fade_in}{fade_out}format=yuv420p")
    _run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(source),
                 "-vf", vf, "-frames:v", str(frames), "-an", "-c:v", "libx264",
                 "-preset", "medium", "-pix_fmt", "yuv420p", str(output)])
    metadata.write_text(json.dumps({"dependency_hash": dependency_hash, "duration": duration,
                                    "fps": fps, "motion": motion,
                                    "transition": transition}, indent=2))
    production_volume.commit()
    return {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "cached": False}


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=1200,
              max_containers=2)
def animate_layered_scene(project_id: str, scene_number: int, duration: float,
                          fps: int = 30, dependency_hash: str = "",
                          motion: str = "", transition: str = "cut") -> dict[str, object]:
    """Render depth-separated layers with distinct camera speeds (genuine 2.5D parallax)."""
    project_id = safe_id(project_id)
    production_volume.reload()
    root = Path("/production") / project_id
    layers = root / "layers" / f"scene_{scene_number:03}"
    output = root / "animation" / f"scene_{scene_number:03}.mp4"
    metadata = output.with_suffix(".metadata.json")
    saved = json.loads(metadata.read_text()) if metadata.is_file() else {}
    if output.is_file() and saved.get("dependency_hash") == dependency_hash:
        return {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "cached": True}
    required = [layers / name for name in (
        "background_inpainted.png", "midground.png", "foreground.png"
    )]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError(f"layer preparation incomplete for scene {scene_number}")
    frames = max(1, round(duration * fps))
    fade = (f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(duration - .3, 0):.3f}:d=.3,"
            if "fade" in transition.lower() else "")
    filters = (
        f"[0:v]scale=1140:2027,crop=1080:1920:x='60*t/{duration}':y=53[bg];"
        "[1:v]format=rgba,scale=1120:1991[mid];"
        "[2:v]format=rgba,scale=1100:1956[front];"
        f"[bg][mid]overlay=x='-20*t/{duration}':y=-35:shortest=1[tmp];"
        f"[tmp][front]overlay=x='-20*t/{duration}':y=-18:shortest=1,"
        f"fps={fps},noise=alls=3:allf=t,{fade}format=yuv420p[out]"
    )
    command = ["ffmpeg", "-v", "error", "-y"]
    for path in required:
        command.extend(["-loop", "1", "-i", str(path)])
    command.extend(["-filter_complex", filters, "-map", "[out]", "-frames:v", str(frames),
                    "-an", "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
                    str(output)])
    _run_ffmpeg(command)
    metadata.write_text(json.dumps({"dependency_hash": dependency_hash, "duration": duration,
                                    "fps": fps, "motion": motion, "transition": transition,
                                    "parallax": "depth-layered"}, indent=2))
    production_volume.commit()
    return {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "cached": False}


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=900,
              max_containers=1)
def create_original_audio_bed(project_id: str, duration: float,
                              music_json: str = "{}", sfx_json: str = "[]") -> str:
    project_id = safe_id(project_id)
    root = Path("/production") / project_id / "audio"
    root.mkdir(parents=True, exist_ok=True)
    output = root / "background_music.wav"
    sfx_dir = root / "sound_effects"
    sfx_dir.mkdir(parents=True, exist_ok=True)
    ambience = sfx_dir / "environment.wav"
    music = json.loads(music_json)
    cues = json.loads(sfx_json)
    tempo = max(40, min(180, int(music.get("tempo_bpm", 62))))
    music_gain = 10 ** (float(music.get("starting_level_dbfs", -24)) / 20)
    root_frequency = 110 * (tempo / 60) ** 0.05
    # Original procedural pad derives tempo and level from the manifest.
    filters = (
        f"sine=frequency={root_frequency * 4 / 3:.3f}:sample_rate=48000:duration={duration}[p1];"
        f"sine=frequency={root_frequency * 2:.3f}:sample_rate=48000:duration={duration}[p2];"
        f"anoisesrc=color=brown:sample_rate=48000:duration={duration}[n];"
        f"[p1]volume={music_gain:.6f},lowpass=f=700[a];"
        f"[p2]volume={music_gain * .48:.6f},lowpass=f=900[b];"
        f"[n]volume={music_gain * .32:.6f},lowpass=f=500[c];[a][b][c]amix=inputs=3:normalize=0,"
        "afade=t=in:st=0:d=3,afade=t=out:st=" + str(max(0, duration - 4)) + ":d=4[out]"
    )
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-filter_complex", filters,
                    "-map", "[out]", "-c:a", "pcm_s16le", str(output)], check=True)
    cue_filters: list[str] = []
    labels: list[str] = []
    for index, cue in enumerate(cues):
        name = str(cue.get("name", "ambience")).lower()
        start = max(0.0, float(cue.get("start", 0)))
        end = min(duration, float(cue.get("end", duration)))
        cue_duration = max(0.05, end - start)
        gain = 10 ** (float(cue.get("level_dbfs", -30)) / 20)
        fade = min(cue_duration, float(cue.get("fade_out_seconds", 0)))
        if "thunder" in name or "impact" in name:
            source = f"sine=frequency=52:sample_rate=48000:duration={cue_duration}"
            shaping = "lowpass=f=240"
        elif "rain" in name or "wind" in name:
            source = f"anoisesrc=color=white:sample_rate=48000:duration={cue_duration}"
            shaping = "highpass=f=1800,lowpass=f=8500"
        else:
            source = f"anoisesrc=color=brown:sample_rate=48000:duration={cue_duration}"
            shaping = "lowpass=f=520"
        fade_filter = (f",afade=t=out:st={cue_duration - fade:.3f}:d={fade:.3f}"
                       if fade > 0 else "")
        label = f"cue{index}"
        cue_filters.append(
            f"{source},{shaping},volume={gain:.6f}{fade_filter},"
            f"adelay={round(start * 1000)}|{round(start * 1000)}[{label}]"
        )
        labels.append(f"[{label}]")
    if not cue_filters:
        cue_filters = [f"anullsrc=r=48000:cl=mono:d={duration}[cue0]"]
        labels = ["[cue0]"]
    sfx_filters = ";".join(cue_filters) + ";" + "".join(labels) + (
        f"amix=inputs={len(labels)}:normalize=0:duration=longest,atrim=duration={duration}[out]"
    )
    _run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-filter_complex", sfx_filters,
                 "-map", "[out]", "-c:a", "pcm_s16le", str(ambience)])
    production_volume.commit()
    return str(output)


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300)
def overlay_thumbnail_text(project_id: str, asset_id: str, lines: list[str]) -> str:
    import hashlib

    from PIL import Image, ImageDraw, ImageFont

    from .common import safe_asset
    project_id, asset_id = safe_id(project_id), safe_asset(asset_id)
    production_volume.reload()
    path = Path("/production") / project_id / "thumbnail" / f"{asset_id}.png"
    typography_meta = path.with_suffix(".typography.json")
    text_hash = hashlib.sha256(("safe-typography-v3:" + json.dumps(lines)).encode()).hexdigest()
    if typography_meta.is_file():
        existing = json.loads(typography_meta.read_text())
        if existing.get("text_hash") == text_hash and path.is_file():
            return str(path)
    image = Image.open(path).convert("RGB").resize((1080, 1920))
    draw = ImageDraw.Draw(image)
    words = " ".join(str(line) for line in lines).split()
    wrapped: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > 12 and current:
            wrapped.append(current)
            current = word
        else:
            current = candidate
    if current:
        wrapped.append(current)
    text = "\n".join(wrapped)
    font_candidates = sorted(Path("/usr/share/fonts").rglob("*Caveat*Bold*.ttf"))
    font_path = (str(font_candidates[0]) if font_candidates
                 else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    font_size = 150
    while font_size >= 70:
        font = ImageFont.truetype(font_path, font_size)
        bounds = draw.multiline_textbbox((0, 0), text, font=font, stroke_width=4,
                                         spacing=16, align="center")
        if bounds[2] - bounds[0] <= 800:
            break
        font_size -= 5
    bounds = draw.multiline_textbbox((0, 0), text, font=font, stroke_width=4,
                                     spacing=16, align="center")
    box_width = bounds[2] - bounds[0] + 80
    box_height = bounds[3] - bounds[1] + 60
    left, top = (1080 - box_width) // 2, 360
    box = (left, top, left + box_width, top + box_height)
    draw.rounded_rectangle(box, radius=24,
                           fill=(10, 20, 24))
    draw.multiline_text((540, top + 30), text, font=font, fill="#F3E7CF",
                        stroke_width=4, stroke_fill="#172831", spacing=16,
                        align="center", anchor="ma")
    image.save(path)
    typography_meta.write_text(json.dumps({
        "text_hash": text_hash,
        "lines": lines,
        "canvas": [1080, 1920],
        "box": list(box),
        "text_color": "#F3E7CF",
        "background_color": "#0A1418",
        "font": Path(font_path).name,
        "safe_margin_pixels": {"horizontal": min(left, 1080 - box[2]),
                               "vertical": min(top, 1920 - box[3])},
    }, indent=2))
    production_volume.commit()
    return str(path)


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=300,
              max_containers=1)
def invalidate_scene(project_id: str, scene_number: int) -> list[str]:
    project_id = safe_id(project_id)
    if not 1 <= scene_number <= 999:
        raise ValueError("scene number must be between 1 and 999")
    production_volume.reload()
    root = Path("/production") / project_id
    removed = []
    bases = [root / "images" / f"scene_{scene_number:03}",
             root / "animation" / f"scene_{scene_number:03}"]
    for base in bases:
        for suffix in (".png", ".mp4", ".metadata.json", ".prompt.txt"):
            path = base.with_suffix(suffix)
            if path.is_file():
                path.unlink()
                removed.append(str(path))
    final = root / "output" / "final_video.mp4"
    if final.is_file():
        final.unlink()
        removed.append(str(final))
    production_volume.commit()
    return removed


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=1800,
              max_containers=1)
def render_project(project_id: str) -> str:
    project_id = safe_id(project_id)
    production_volume.reload()
    root = Path("/production") / project_id
    clips = sorted((root / "animation").glob("scene_*.mp4"))
    if not clips:
        raise FileNotFoundError("no scene clips")
    concat = root / "output" / "clips.concat.txt"
    concat.parent.mkdir(parents=True, exist_ok=True)
    concat.write_text("".join(f"file '{p}'\n" for p in clips))
    output = root / "output" / "final_video.mp4"
    music = root / "audio" / "background_music.wav"
    ambience = root / "audio" / "sound_effects" / "environment.wav"
    artistic = root / "captions" / "artistic.ass"
    escaped_artistic = str(artistic).replace("'", r"\'")
    vf = f"ass=filename='{escaped_artistic}'"
    _run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
                 "-i", str(concat), "-i", str(root / "audio" / "narration.wav"),
                 "-i", str(music), "-i", str(ambience), "-filter_complex",
                 "[1:a]volume=1.0[n];[2:a]volume=0.063[m];[3:a]volume=0.04[s];"
                 "[n][m][s]amix=inputs=3:duration=first:normalize=0,"
                 "loudnorm=I=-17:TP=-3:LRA=11,alimiter=limit=0.70,volume=0.80[a]",
                 "-vf", vf, "-map", "0:v:0", "-map", "[a]", "-c:v", "libx264",
                 "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                 "-ar", "48000",
                 "-shortest", "-movflags", "+faststart", str(output)])
    production_volume.commit()
    return str(output)


def _run_ffmpeg(command: list[str]) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed with exit code {result.returncode}: {result.stderr.strip()}"
        )
