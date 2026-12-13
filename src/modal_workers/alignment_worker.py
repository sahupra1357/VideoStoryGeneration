from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

import modal

from .common import (
    SETTINGS,
    app,
    cpu_image,
    gpu_image,
    huggingface_secret,
    model_volume,
    production_volume,
    safe_id,
    whisperx_image,
)


def transcript_similarity(known_text: str, transcript: str) -> float:
    def normalize(value: str) -> list[str]:
        return re.sub(r"[^a-z0-9]+", " ", value.lower()).split()

    return round(SequenceMatcher(None, normalize(known_text), normalize(transcript)).ratio(), 4)


def reconcile_known_text(known_text: str, recognized_words: list[dict[str, object]],
                         audio_duration: float | None = None) -> dict[str, object]:
    """Project authoritative narration words onto acoustic WhisperX word boundaries."""
    known = re.findall(r"[\w']+", known_text, flags=re.UNICODE)
    recognized = [re.sub(r"[^\w']+", "", str(item["word"]).lower())
                  for item in recognized_words]
    matcher = SequenceMatcher(None, [word.lower() for word in known], recognized)
    output: list[dict[str, object] | None] = [None] * len(known)
    mismatches: list[dict[str, object]] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            for known_index, recognized_index in zip(range(a1, a2), range(b1, b2)):
                source = recognized_words[recognized_index]
                output[known_index] = {"word": known[known_index],
                                       "start": float(source["start"]),
                                       "end": float(source["end"]),
                                       "score": float(source.get("score", 1.0))}
            continue
        mismatches.append({"operation": tag, "known": known[a1:a2],
                           "recognized": recognized[b1:b2]})
        if tag in {"replace", "delete"} and a2 > a1:
            left = (float(recognized_words[b1]["start"]) if b1 < len(recognized_words)
                    else (float(output[a1 - 1]["end"]) if a1 and output[a1 - 1] else 0.0))
            right = (float(recognized_words[b2 - 1]["end"]) if b2 > b1
                     else (float(recognized_words[b1]["start"]) if b1 < len(recognized_words)
                           else float(audio_duration or left + 0.2 * (a2 - a1))))
            right = max(right, left + 0.04 * (a2 - a1))
            step = (right - left) / (a2 - a1)
            for offset, known_index in enumerate(range(a1, a2)):
                output[known_index] = {"word": known[known_index],
                                       "start": left + offset * step,
                                       "end": left + (offset + 1) * step,
                                       "score": 0.0, "interpolated": True}
    resolved = [item for item in output if item is not None]
    if len(resolved) != len(known):
        raise RuntimeError("known-text reconciliation left words without timestamps")
    for index in range(1, len(resolved)):
        resolved[index]["start"] = max(float(resolved[index]["start"]),
                                        float(resolved[index - 1]["end"]))
        resolved[index]["end"] = max(float(resolved[index]["end"]),
                                      float(resolved[index]["start"]) + 0.001)
    return {"words": resolved, "mismatches": mismatches,
            "known_word_count": len(known), "recognized_word_count": len(recognized),
            "interpolated_word_count": sum(bool(item.get("interpolated")) for item in resolved)}


def json_native(value: object) -> object:
    """Remove NumPy/Torch scalar types before Modal serializes a worker result."""
    def convert(item: object) -> object:
        if hasattr(item, "item"):
            return item.item()  # type: ignore[union-attr]
        if hasattr(item, "tolist"):
            return item.tolist()  # type: ignore[union-attr]
        raise TypeError(f"unsupported alignment result type: {type(item).__name__}")

    return json.loads(json.dumps(value, default=convert))


@app.function(image=cpu_image, volumes={"/production": production_volume}, timeout=900)
def proportional_alignment(text: str, duration: float, project_id: str) -> dict[str, object]:
    """Deterministic fallback; production Whisper alignment may replace these word timings."""
    safe_id(project_id)
    words = text.split()
    if not words or duration <= 0:
        raise ValueError("text and positive duration are required")
    step = duration / len(words)
    return {"method": "proportional-fallback", "words": [
        {"word": word, "start": index * step, "end": (index + 1) * step}
        for index, word in enumerate(words)]}


@app.cls(image=gpu_image, gpu="L4", secrets=[huggingface_secret],
         volumes={"/models": model_volume, "/production": production_volume},
         timeout=1200, scaledown_window=30, max_containers=1)
class WhisperAlignmentWorker:
    """Whisper word timestamps used to align known narration to generated audio."""

    @modal.enter()
    def load(self) -> None:
        import torch
        from transformers import pipeline

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=f"openai/whisper-{SETTINGS.get('alignment', {}).get('whisper_model', 'small')}",
            torch_dtype=torch.float16,
            device=0,
            model_kwargs={"cache_dir": "/models/huggingface"},
        )
        model_volume.commit()

    @modal.method()
    def align(self, project_id: str, known_text: str) -> dict[str, object]:
        project_id = safe_id(project_id)
        production_volume.reload()
        audio = f"/production/{project_id}/audio/narration.wav"
        result = self.pipe(audio, return_timestamps="word",
                           generate_kwargs={"language": "english", "task": "transcribe"})
        words = []
        for chunk in result.get("chunks", []):
            start, end = chunk.get("timestamp", (None, None))
            if start is not None and end is not None:
                words.append({"word": chunk.get("text", "").strip(),
                              "start": float(start), "end": float(end)})
        if not words:
            raise RuntimeError("Whisper produced no word timestamps")
        return {"method": "whisper-word-timestamps", "known_text": known_text,
                "transcript": result.get("text", "").strip(), "words": words}


@app.cls(image=whisperx_image, gpu="L4", secrets=[huggingface_secret],
         volumes={"/models": model_volume, "/production": production_volume},
         timeout=1800, scaledown_window=30, max_containers=1)
class WhisperXAlignmentWorker:
    """WhisperX transcription plus phoneme alignment and known-text mismatch reporting."""

    @modal.enter()
    def load(self) -> None:
        self.model = None

    def _load_model(self) -> None:
        if self.model is not None:
            return
        import whisperx

        self.device = "cuda"
        self.model = whisperx.load_model(
            SETTINGS.get("alignment", {}).get("whisper_model", "small"),
            self.device, compute_type="float16",
            download_root="/models/huggingface/whisperx",
        )
        model_volume.commit()

    @modal.method()
    def align(self, project_id: str, known_text: str,
              minimum_similarity: float = 0.72) -> dict[str, object]:
        import whisperx

        self._load_model()
        project_id = safe_id(project_id)
        production_volume.reload()
        audio_path = f"/production/{project_id}/audio/narration.wav"
        audio = whisperx.load_audio(audio_path)
        result = self.model.transcribe(audio, batch_size=8, language="en")
        align_model, metadata = whisperx.load_align_model(
            language_code=result["language"], device=self.device,
            model_dir="/models/huggingface/whisperx-align",
        )
        aligned = whisperx.align(
            result["segments"], align_model, metadata, audio, self.device,
            return_char_alignments=True,
        )
        transcript = " ".join(segment.get("text", "") for segment in result["segments"]).strip()
        similarity = transcript_similarity(known_text, transcript)
        acoustic_words = [
            {"word": item.get("word", "").strip(),
             "start": float(item["start"]), "end": float(item["end"]),
             "score": round(float(item.get("score", 0.0)), 4)}
            for segment in aligned.get("segments", [])
            for item in segment.get("words", [])
            if item.get("start") is not None and item.get("end") is not None
        ]
        if not acoustic_words:
            raise RuntimeError("WhisperX produced no aligned words")
        if similarity < minimum_similarity:
            raise RuntimeError(
                f"WhisperX transcript mismatch: similarity={similarity:.3f}, "
                f"minimum={minimum_similarity:.3f}"
            )
        duration = len(audio) / 16_000
        reconciled = reconcile_known_text(known_text, acoustic_words, duration)
        characters = [character for segment in aligned.get("segments", [])
                      for character in segment.get("chars", [])
                      if character.get("start") is not None and character.get("end") is not None]
        payload = {
            "method": "whisperx-known-text-alignment",
            "known_text": known_text,
            "transcript": transcript,
            "transcript_similarity": similarity,
            "mean_word_confidence": round(
                sum(float(word["score"]) for word in acoustic_words) / len(acoustic_words), 4
            ),
            "words": reconciled["words"],
            "characters": characters,
            "reconciliation": {key: value for key, value in reconciled.items() if key != "words"},
            "segments": aligned.get("segments", []),
        }
        return json_native(payload)  # type: ignore[return-value]
